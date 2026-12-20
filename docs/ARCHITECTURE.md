# 3dengine — Arquitetura do Harness Local de Geração 3D (Low-VRAM)

Máquina de referência (pacote **Padrão**): Ryzen 5 5500 (6C/12T) · 16 GB RAM · RTX 4060 8 GB (Ada, FP8) ·
NVMe · Windows 11. "Esta máquina", no resto do documento, é ela.

> Status: Fase 0 e boa parte da V1 entregues (seção 4.1). Instalação, configuração inicial e
> pacotes de modelos para outras placas na seção 4.2. Números de VRAM e tempo são **medidos** na
> máquina de referência; para outras placas, decida por `bench/results.csv` medido nelas.

---

## 0. Correções importantes ao spec original

Antes do resto, cinco pontos onde a realidade do Windows + 16 GB muda o design:

1. **Desligue o "CUDA Sysmem Fallback" do driver.** No Windows, quando a VRAM acaba, o driver
   NVIDIA *não dá OOM*: ele derrama silenciosamente para a "memória compartilhada da GPU", que é a
   sua RAM de 16 GB. O job fica de 5 a 20x mais lento e passa a disputar RAM com o resto do sistema,
   exatamente o cenário que queremos evitar. Painel de Controle NVIDIA → Gerenciar configurações 3D →
   Configurações de programa → adicione o `python.exe` de **cada venv de worker** → *CUDA - Sysmem
   Fallback Policy* = **Prefer No Sysmem Fallback**. Assim o OOM de VRAM falha rápido e o worker
   reporta `oom_vram` (exit code 4), em vez de travar a máquina.
2. **Pausar o loop do WebGL libera ciclos de GPU, mas não libera VRAM.** As texturas e os buffers
   continuam alocados. A estratégia correta é:
   - R3F com `frameloop="demand"` **sempre** (só renderiza quando há interação);
   - durante um job: tirar um snapshot PNG do canvas, **desmontar o `<Canvas>`** (`renderer.dispose()`
     + `forceContextLoss()`) e mostrar a imagem; ao terminar, remontar.
   O viewport custa uns 100–400 MB de VRAM, e isso faz diferença com 8 GB.
3. **FP8 na prática é armazenamento, não compute.** A Ada tem tensor cores FP8 de verdade, mas quase
   todos os pipelines 3D usam FP8 *weight-only*: os pesos ficam em e4m3 e são convertidos para bf16
   camada a camada. Isso já corta VRAM e RAM pela metade, que é o que importa aqui. Matmul FP8 de
   verdade (`torch._scaled_mm`/torchao) é otimização da V2, não premissa.
4. **mmap reduz o pico de RAM só quando o arquivo já está no formato final.** Se o loader converte
   dtype ao carregar, o mmap vira cópia. Por isso existe o worker `prepare_weights`: ele quantiza
   **uma vez**, grava `storage/models/<modelo>/<variante>/*.safetensors` + `manifest.json` (sha256,
   dtype, versão do código), e todo worker carrega com `device="meta"` → `load_file(..., device="cpu")`
   via mmap → `.to("cuda")` por bloco. Bônus: páginas mmap são *file-backed*, então **não contam como
   private bytes** e não pressionam o pagefile. O watchdog mede justamente private bytes.
5. **Vários modelos de 3D SOTA são Linux-first** (TRELLIS.2 depende de kernels como spconv,
   flash-attn, nvdiffrast e extensões CUDA próprias). Por isso o executor de worker é abstrato:
   - `native` (padrão): venv Windows isolado e controlado por Job Object, com todos os limites.
   - `wsl` (fallback por modelo): `wsl.exe -d <distro> -- python ...`. **Os limites de RAM do Job
     Object não valem dentro da VM do WSL2.** Limite via `.wslconfig` (`memory=10GB`,
     `autoMemoryReclaim=dropCache`) e rode `wsl --terminate` ao fim do lote. Só use se o benchmark
     provar que o modelo vale o custo.

### 0.1 Medido nesta máquina (Fase 0, `gpu_probe`, 2026-11-27)

| Métrica | Valor | Consequência de design |
|---|---|---|
| Sysmem fallback | **LIGADO** (alocou 7,9 GB com 7,05 GB livres) | Desligar no painel NVIDIA (item 1). Até lá, o `gpu_probe` acusa `sysmem_fallback_on: true`. |
| **VRAM no WDDM conta como commit do host** | +1 MB de *private bytes* por MB de VRAM; a RAM física não muda | Private bytes **não serve** como métrica de RAM. O watchdog usa **USS** (RAM física privada, ~25 ms por 3 GB). O teto do Job Object = `ram_hard_limit_mb + VRAM total`. A VRAM consome o *commit limit* do sistema, então **mantenha o pagefile ≥ 16 GB**. |
| PCIe host→GPU (pinned) | **6,2 GB/s** | O Ryzen 5 5500 é PCIe 3.0 e a 4060 é x8, então fica em x8 Gen3. Fazer streaming de 8 GB de pesos custa ~1,3 s **por passada**. **Prefira modelo quantizado que caiba inteiro na VRAM a offload por bloco (mmgp)**; offload só para componentes usados 1x (text encoder, VAE). |
| bf16 / FP8 (`_scaled_mm`) | 29,1 / 63,4 TFLOPS | FP8 em compute dá ganho real de ~2,2x. Vale como otimização na V1/V2 para os DiTs. |
| VRAM ocupada pelo desktop | ~1,1 GB (navegador, Discord, overlay da NVIDIA) | Sobram ~7,1 GB úteis. Desligar a aceleração de hardware dos apps de fundo e o NVIDIA Overlay devolve VRAM. |
| `import torch` + contexto CUDA | ~1,0 GB + 0,27 GB de commit; ~1,46 GB de RAM física de pico | Custo fixo por worker; ~4 s de import a frio. |
| Disco livre | **~30 GB** em um único SSD de 466 GB | É o orçamento mais apertado: baixe pesos seletivamente (`fetch_weights.py`) e quantize por substituição, não em paralelo. |
| Toolchain | MSVC Build Tools presente; **sem CUDA Toolkit (nvcc)** | Extensões CUDA customizadas (torchmcubes, custom_rasterizer do Hunyuan, nvdiffrast) não compilam. Use alternativas puras em torch/CPU ou instale o CUDA Toolkit 12.8. |

### 0.2 Benchmark de modelos (Fase 0, 2026-11-27, ~5 GB de RAM livre no sistema)

Fixture: robô renderizado pelo Blender (`backend/bench/fixtures`). Números de cache quente;
RAM = pico de USS do worker. Comparação visual: `storage/bench/previews/comparison.png`.

| Candidato | Carga | Inferência | RAM | VRAM | Saída | Veredito |
|---|---|---|---|---|---|---|
| BiRefNet (fp16, 1024²) | 14,6 s | 0,9 s | 1,55 GB | +2,4 GB | recorte limpo, antena fina preservada | **Padrão do `bg_remove`** |
| BiRefNet lite | 14,2 s | 0,8 s | 1,42 GB | +1,5 GB | — | reserva para quando faltar VRAM |
| TripoSR (mc 256) | 15,9 s | 4,2 s | 1,32 GB | +3,1 GB | 90 k tris, irregular, inclinado | **Descartado**: qualidade bem pior, ganho de só ~3 s (worker removido do código em 2026-11-30) |
| **Hunyuan3D-2mini turbo (octree 256)** | 19–30 s | **7,2 s** | 1,69 GB | +4,8 GB | 230 k tris, watertight, formas limpas | **Modo Draft** |
| Hunyuan3D-2mini turbo (octree 380) | 27–29 s | 7,1 s | 1,93 GB | +5,2 GB | 529 k tris, um pouco mais nítido | candidato a Produção (até medir o 2.1) |

Lições de implementação (todas já aplicadas no código):
- **Loaders padrão estouram 16 GB.** O `from_single_file` do Hunyuan instancia em fp32 na CPU e lê o
  checkpoint inteiro (>11 GB de pico). O `shape_hy3d` instancia direto na GPU, converte para fp16 módulo
  a módulo e copia os pesos tensor a tensor. O mesmo vale para o TripoSR, que caiu de 3,5 GB (morto pelo
  piso) para 1,3 GB.
- **mmap é armadilha no Windows.** Páginas mapeadas tocadas saem da RAM "disponível" e disparam o piso
  de segurança, mesmo sendo descartáveis. Use `_sdk/weights.iter_safetensors` (read sequencial, que vai
  para o standby list).
- **A carga domina o tempo.** A inferência leva 7 s e a carga 20–30 s. Próxima otimização: pular a
  inicialização aleatória (`init_empty_weights(include_buffers=False)` +
  `set_module_tensor_to_device`) e processar vários assets por processo no lote noturno.
- Extensões CUDA evitadas: o `torchmcubes` virou shim com scikit-image e o `rembg` virou stub (a remoção
  de fundo é do BiRefNet).

---

## 1. Stack tecnológica

| Camada | Escolha | Por quê (foco em RAM ociosa baixa) |
|---|---|---|
| Orquestrador | **FastAPI + Uvicorn (1 processo, 1 worker)** | ~80–120 MB em idle. Async nativo para streaming de stdout e WebSockets. **Nunca importa torch**: o backend não cria contexto CUDA e usa 0 MB de VRAM. |
| Fila | **Tabela SQLite (modo WAL) + 1 consumidor asyncio** | Concorrência na GPU = 1, então Redis/Celery/RQ só gastariam RAM. A fila sobrevive a crash e reboot (o lote noturno retoma). |
| Persistência | **SQLite** (`storage/db/harness.sqlite`) via `sqlite3`/SQLModel | Zero serviço extra. Jobs, estágios, assets, tags e métricas. |
| Isolamento | **Subprocesso por estágio + Windows Job Object** (ctypes, sem pywin32) | Teto de RAM imposto pelo SO, kill atômico da árvore inteira e `KILL_ON_JOB_CLOSE` (nenhum processo neto sobrevive). |
| Telemetria | **psutil + nvidia-ml-py (NVML)** | O NVML não cria contexto CUDA. Obs.: no Windows (WDDM) o NVML **não informa VRAM por processo**, então usamos VRAM do device + "cerca de VRAM" (seção 3). |
| Ambientes de worker | **uv**, 1 venv por worker (Python 3.11/3.12 + torch cu12x) | Cada modelo pina suas próprias versões de torch/diffusers/kernels sem conflito. O cache global do uv usa hardlinks e economiza disco. |
| Inferência | PyTorch + diffusers/transformers + **mmgp** (perfil LowRAM_LowVRAM) + safetensors mmap | `mmgp` faz offload por bloco com pinned memory controlada. Atenção: pinned RAM conta como RAM travada, então calibre o perfil no benchmark. |
| Pós-processamento | **Blender 4.5 LTS headless** (`blender -b --factory-startup --python`) + PyMeshLab + xatlas + InstantMeshes (CLI) | O Blender já está instalado e cuida de bake/UV/normalização/exportação multi-formato. PyMeshLab faz decimação quádrica rápida. xatlas gera UVs determinísticas. InstantMeshes faz remesh em quads. Tudo roda em subprocesso, como qualquer worker. |
| Frontend | **Vite + React + TypeScript + React Three Fiber + drei + Zustand + TanStack Query** | Build estático servido pelo próprio FastAPI: **não há Node rodando em produção**. R3F com `frameloop="demand"`. CSS com tokens (sem framework de UI pesado). |
| Transporte | REST (comandos) + **1 WebSocket** (eventos de progresso, logs e telemetria a 1 Hz) | Os eventos também vão para `events.jsonl` por estágio, então o frontend reconecta e faz replay. |

### Orçamento de RAM (16 GB)

| Consumidor | Orçamento |
|---|---|
| Windows + drivers + serviços | ~3,5–4,5 GB |
| Navegador com a UI | ~0,5–1 GB |
| Backend | ~0,1 GB |
| **Worker ativo (limite soft do watchdog / hard do Job Object)** | **9 GB / 11 GB** (commit) |
| Piso de RAM livre do sistema (mata o worker abaixo disso) | 1,2 GB |

Pagefile: deixe **fixo no NVMe (16–24 GB)**. Ele é rede de segurança e não modo de operação. Os
limites acima existem para que o sistema nunca precise depender dele. Durante o modo Produção, feche o
Studio do Roblox/Blender GUI ("modo foco": a UI mostra um aviso se a RAM livre antes do job estiver
abaixo de 6 GB).

---

## 2. Estrutura do monorepo

```text
3dengine/
├─ docs/ARCHITECTURE.md                 # este arquivo
├─ backend/                             # orquestrador — NUNCA importa torch
│  ├─ pyproject.toml                    # ✔
│  ├─ app/
│  │  ├─ main.py                        # FastAPI; serve frontend/dist como estático
│  │  ├─ config.py                      # paths, limites, perfis de máquina
│  │  ├─ telemetry.py                   # ✔ GpuProbe (NVML) + snapshot de sistema
│  │  ├─ api/  jobs.py assets.py ws.py system.py
│  │  ├─ core/
│  │  │  ├─ queue.py                    # fila SQLite: interactive > batch, retomada pós-crash
│  │  │  ├─ pipeline.py                 # planner: grafo de estágios por tipos de I/O
│  │  │  └─ presets.py                  # presets de estilo → prompt + params de pós-proc.
│  │  ├─ workers/
│  │  │  ├─ manager.py                  # ✔ spawn → monitor → kill → cerca de VRAM
│  │  │  ├─ winjob.py                   # ✔ Job Object (teto de RAM + kill da árvore)
│  │  │  └─ registry.py                 # lê workers/*/worker.toml
│  │  └─ db/ models.py migrations/
│  ├─ bench/                            # ✔ run_bench.py, candidates.toml, fetch_weights.py, fixtures/
│  └─ tests/test_manager.py             # ✔
├─ workers/                             # cada pasta = 1 venv isolado (uv)
│  ├─ _sdk/harness.py                   # ✔ contrato: stdout JSONL, cancel, exit codes
│  ├─ dummy/main.py                     # ✔ worker sintético (RAM, crash, netos, cancel)
│  ├─ prepare_weights/                  # quantiza 1x → storage/models (FP8/INT8/GGUF)
│  ├─ envs/gpu/                         # ✔ venv compartilhado: torch 2.11 cu128, py3.12
│  ├─ gpu_probe/                        # ✔ diagnóstico: sysmem fallback, PCIe, FP8, custo CUDA
│  ├─ bg_remove/                        # ✔ BiRefNet + recorte/padding (aguarda pesos)
│  ├─ img_gen/       worker.toml main.py pyproject.toml   # FLUX.2 klein / Qwen-Image GGUF
│  ├─ bg_remove/                        # BiRefNet (rembg como fallback) + crop/padding
│  ├─ shape_hy3d/                       # ✔ Hunyuan3D-2mini turbo (Draft) — loader low-RAM
│  ├─ third_party/                      # clone do Hunyuan3D-2 (fora do controle de versão)
│  ├─ texture_hy3d/                     # Hunyuan3D-Paint turbo + bake de normal map (rasterizador torch)
│  └─ postprocess/
│     ├─ main.py                        # chama blender -b + pymeshlab/xatlas
│     └─ blender_scripts/ decimate.py uv_bake.py normalize.py export.py
├─ frontend/                            # Vite + React + TS + R3F
│  └─ src/
│     ├─ app/ (layout, rotas)
│     ├─ features/ create/ viewport/ inspector/ queue/ library/ telemetry/
│     ├─ lib/ api.ts ws.ts
│     └─ styles/tokens.css
├─ storage/                             # fora do controle de versão
│  ├─ models/<modelo>/<variante>/       # pesos pré-quantizados + manifest.json
│  ├─ hf_cache/                         # HF_HOME (workers rodam com HF_HUB_OFFLINE=1)
│  ├─ jobs/<job_id>/<NN_estágio>/       # input.json, events.jsonl, artefatos
│  ├─ library/<asset_id>/               # .glb final, thumbs, meta.json
│  └─ db/harness.sqlite
├─ setup.ps1 / start.ps1               # instalação idempotente e inicialização (seção 4.2)
```

### Contrato de um worker (`worker.toml`)

```toml
name = "shape_draft"
entry = "main.py"
python = ".venv/Scripts/python.exe"
inputs  = ["image/rgba"]          # tipos que o planner usa para encadear estágios
outputs = ["mesh/glb"]
ram_soft_limit_mb = 9000          # watchdog (USS = RAM física privada da árvore)
ram_hard_limit_mb = 11000         # Job Object: teto de commit = isto + VRAM total (WDDM)
timeout_s = 900
stall_timeout_s = 300             # sem nenhuma linha de saída por 5 min → travado
```

**Entrar em qualquer etapa** fica trivial: o planner recebe o tipo do que o usuário enviou
(`text` / `image/rgb` / `image/rgba` / `mesh/glb`) e o tipo desejado (`asset/game-ready`), e monta a
cadeia de workers cujos `inputs → outputs` conectam os dois. Para adicionar um módulo futuro
(texturas seamless, auto-rig, multi-view) basta criar uma pasta com `worker.toml`, sem mexer no
orquestrador.

---

## 3. Gerenciador de workers (implementado)

Código: [`backend/app/workers/manager.py`](../backend/app/workers/manager.py),
[`winjob.py`](../backend/app/workers/winjob.py),
[`workers/_sdk/harness.py`](../workers/_sdk/harness.py).

### Ciclo de vida de um estágio

```text
 adquire _gpu_lock (invariante: ≤1 worker vivo)
   │
   ├─ grava stage_dir/input.json, mede VRAM baseline
   ├─ spawn: <venv>/python -u main.py input.json   (CREATE_NO_WINDOW, env saneado)
   ├─ AssignProcessToJobObject  → teto de commit + KILL_ON_JOB_CLOSE
   │
   ├─ [task] stdout → parse JSONL → on_event() + events.jsonl
   ├─ [task] stderr → ring buffer (log_tail) + events.jsonl
   ├─ [task] watchdog 0,5 s:
   │      RAM física (USS) da árvore > soft limit → kill(oom_ram)
   │      RAM livre do sistema < piso            → kill(system_ram_low)
   │      sem saída há stall_timeout_s           → kill(stalled)
   │      a cada 2 s emite evento de telemetria
   ├─ wait(timeout_s)                            → kill(timeout)
   │
   ├─ CloseHandle(job)  → qualquer neto remanescente morre
   ├─ CERCA DE VRAM: espera VRAM do device voltar a baseline+256 MB
   │                (se não voltar → evento vram_leak; o próximo job espera)
   └─ StageResult(outcome, exit_code, artifacts, peak_private_mb, log_tail, …)
```

### Cinco camadas de defesa de memória

| # | Camada | Pega o quê |
|---|---|---|
| 1 | Processo efêmero por estágio | Fragmentação do alocador do PyTorch e vazamentos entre estágios: o SO recupera tudo no exit. O worker sai com `os._exit` para não travar no teardown de CUDA. |
| 2 | Job Object (hard, imposto pelo SO) | Alocação acima do teto **falha** (MemoryError → exit 3) em vez de jogar a máquina no swap. Vale também para os netos (Blender, compiladores). |
| 3 | Watchdog (soft, mede **USS**) + piso de RAM livre | Crescimento gradual, e pressão causada por *outros* programas (navegador, Studio). Não confunde VRAM nem pesos mmap com RAM. |
| 4 | Cerca de VRAM entre estágios | Garante que o próximo modelo encontra os 8 GB livres. Detecta processo zumbi segurando contexto. |
| 5 | Sysmem fallback desligado no driver | Transforma "lentidão misteriosa 20x" em OOM de VRAM explícito (exit 4), que a UI traduz em "reduza resolução / use Draft". |

### Protocolo stdout (worker → orquestrador)

Uma linha JSON por evento. O SDK redireciona o fd 1 para o stderr, então `print` de biblioteca (incluindo
código C) nunca corrompe o protocolo.

```json
{"type":"progress","pct":64.0,"label":"Decodificando voxels","step":2,"total":4,"msg":"chunk 41/64"}
{"type":"artifact","path":".../mesh.glb","kind":"mesh/glb","tris":812344}
{"type":"log","level":"warning","msg":"..."}
{"type":"result","data":{"seed":1234}}
{"type":"error","kind":"oom_vram","msg":"CUDA out of memory ..."}
```

Exit codes: `0` ok · `1` erro · `3` OOM RAM · `4` OOM VRAM · `5` cancelado.
Cancelamento: o orquestrador cria `cancel.flag` → o worker chama `ctx.check_cancel()` entre passos →
se não sair em `cancel_grace_s`, `TerminateJobObject` derruba a árvore inteira (o driver libera a VRAM
quando o processo morre).

Uso num worker real:

```python
from _sdk.harness import configure_env, run_stage
configure_env(threads=6)          # ANTES de importar torch

def main(ctx):
    import torch                  # import pesado dentro do estágio
    ctx.progress(0, label="Carregando pesos")
    ...
    for i, chunk in enumerate(chunks):
        ctx.check_cancel()
        ctx.progress(100 * i / len(chunks), label="Decodificando voxels", step=2, total=4)
    ctx.artifact(ctx.out("mesh.glb"), "mesh/glb")
    return {"seed": seed}

run_stage(main)
```

---

## 4. Pipeline, presets e UI (resumo de decisões)

- **Presets** são dados (`presets.py`/YAML): `prompt_prefix`, `negative`, `camera="3/4, fundo liso, luz
  de estúdio neutra"`, `skip_texture` (Clay), `postprocess={target_tris, flat_shading, tex_res}`.
  Low Poly → decimação agressiva + flat shading. Voxel/PS1 → textura 256–512 px + filtro nearest.
- **Presets de exportação por engine** (ganho imediato para o seu fluxo):
  *Roblox* (`.glb`, 1 unidade = 1 stud, teto de tris por MeshPart configurável),
  *Godot* (`.glb`, malha de colisão com sufixo `-col`/`-convcol`), *Impressão 3D* (`.stl`
  watertight, sem textura).
- **Variações 2D**: gerar N imagens em sequência dentro do mesmo processo (carrega 1x, gera N, sai).
  A regra "1 modelo por processo" é sobre não deixar o modelo residente, e não sobre recarregar a
  cada imagem.
- **Fila**: dois níveis de prioridade. Jobs interativos passam à frente dos estágios pendentes do lote
  noturno (preempção entre estágios, nunca no meio de um estágio). O lote roda com `timeout_s`
  generoso e para quando falha 3x seguidas com o mesmo erro.
- **UI**: layout de 3 colunas (criação 20% · viewport 60–70% · inspetor/fila 20%), rodapé de
  telemetria fino, dark mode baseado em tokens. Progresso no formato `[2/4] Decodificando voxels — 64%`
  vem direto de `label/step/total/pct` do protocolo.

### 4.1 Implementado em 2026-11-28 (Studio v2)

**Rosto fiel à imagem (`workers/texture_hy3d`)**
- O multiview do Hunyuan-Paint trabalha em 512 px. Por isso, depois do bake, a imagem de referência
  em resolução cheia é projetada na frente do modelo (`reference.py`). As etapas:
  - alinhamento por bbox + busca de IoU;
  - refinamento por fluxo óptico (DIS) guiado pela vista frontal do multiview;
  - back-projection ortográfica em 2×2 tiles (4096 efetivos);
  - mistura ponderada por quanto a superfície encara a câmera.
- As cores são as originais por padrão (`reference_colors="original"`): o delight apagava o
  sombreamento desenhado do rosto.
- Atlas UV ponderado (`uv.py`): o que a câmera frontal vê ganha +1,5× de área. A `focus_box` ganha +6×.
- `plan.py` decide a `focus_box`, nesta ordem:
  1. caixa desenhada na UI;
  2. LLM com visão lendo a instrução (ex.: "foca no rosto");
  3. heurística de cabeça (topo da silhueta) para Personagem/Criatura ou instruções com "rosto";
  4. nenhuma.
- O `bg_remove` agora devolve `bbox/source_size/size/fg_ratio`. A caixa desenhada na imagem enviada é
  convertida para o quadro recortado (`pipeline.map_box_through_frame`).

**Esqueleto automático (`workers/rig_blender`)**
- O worker chama o Blender headless (`rig.py`, Blender 4.5).
- Juntas a partir da silhueta frontal, com 1000 linhas amostradas por pontos na superfície:
  - pernas: rastreadas dos pés até o gancho, ignorando fios estreitos (cabelo);
  - braços: rastreados da mão ao ombro;
  - braços abertos (T/A-pose): rastreados de fora para dentro como um **tubo** no espaço 3D
    (`track_open_arm`): fatias em X, agrupadas por altura; só conta fatia tão funda quanto alta e pequena nas
    duas medidas, então aba de chapéu, capa e asa não são confundidas com braço. Não precisa ver as pernas.
- A pose em que o modelo veio sai em `body_pose` (`t_pose` | `a_pose` | `arms_down` | `arms_up` | `unknown`).
  Num modelo com braços abertos os clipes partem de uma **pose neutra** (braços para baixo): `AnimBuilder`
  recebe `neutral_dirs` e escreve toda rotação por cima dela (`PP` = pose que o pai já carrega); sem isso
  Walk/Run girariam o braço em torno do próprio eixo. Braço colado ao corpo ganha `warnings` no MCP.
- Limpeza dos pesos (`rig_weights.py`, `humanoid.py`): `_separate_arms`, `connected_limbs`, `_shoulder_blend`,
  `rigid_islands`. `SkinContext.write_weights` busca o vertex group **pelo nome** a cada escrita: os handles
  guardados no `__init__` ficam velhos depois do `DATA_TRANSFER` e, com eles, nenhuma limpeza chegava ao `.glb`
  (o `cut_bridges` julgava uns pesos e o arquivo levava outros). Regras que a validação em malhas reais exigiu:
  - membro feito de peças soltas (braço, antebraço e mão separados) não é vazamento nem é congelado: peça que
    cruza uma articulação (≥2 ossos com ≥25% do peso) mantém os pesos; peça rígida (chapéu, espada) segue o
    **osso que já é dono dela**, não o vértice de corpo mais próximo (que é o torso);
  - o que as limpezas mudaram é suavizado nas bordas (`seam_smooth_passes`, 4 passes, 3 anéis, só nas arestas):
    sem isso o peso entregue em bloco cria uma costura dura que estica;
  - em T/A-pose, peso de braço acima do pescoço é vazamento (aba de chapéu) e volta para `Head`;
  - braços medidos com comprimentos muito diferentes (>1,8×) indicam escudo/espada na mão enganando a medida:
    o `_shoulder_blend` é pulado em vez de colar o braço no ombro errado.
- Clipes do humanoide: `Idle` (respira, cotovelos soltos, peso que passa de um pé a outro), `Walk` (8 poses por
  ciclo: joelho dobra na passada, pé acompanha, cotovelo dobra para a frente, quadril gira contra os ombros, o
  corpo sobe e desce), `Run`, `Jump`, `Land` (absorve a queda e levanta), `Crouch`, `Sit` (coxas para a frente,
  pelve uma coxa mais baixa), gestos (`Wave`, `Point`, `Cheer`, `Nod`, `HeadShake`, `LookAround`, `Dance`),
  ações (`Attack`, `Kick`, `Hit`, `Fall`) e `RangeOfMotion` (teste). `loop` é falso em `Jump`, `Land`, `Attack`,
  `Kick`, `Hit` e `Fall` (acontecem uma vez); o resto repete.
- Armature com nomes estilo R15.
- Os pesos são calculados num proxy voxel-remesh escalado ×(20/H), onde o heat weighting funciona, e
  transferidos com `DATA_TRANSFER`.
- Animações de teste Idle/Walk/Wave/Run/Jump/Attack em trilhas NLA, exportadas num GLB com skin.
  Agachar (`crouch`) desce o Root exatamente o que as pernas perdem de altura,
  `comprimento·(1−cos α)`, então os pés ficam no chão. Medido na criatura: pés a 0,017 no agachamento,
  0,727 no ar e 0,008 na aterrissagem. Ao conferir no Blender, importe com a cena em 30 fps; o importador
  de glTF converte o tempo pela taxa da cena.
- Pipelines `rig_existing` e `<pipeline>+rig`.

**IA opcional (`workers/_sdk/ai.py`, só stdlib)**
- Provedores:
  - LLM: Anthropic (`claude-opus-5-5`), OpenAI, Gemini, ou compatível OpenAI (Ollama/LM Studio);
  - imagem: OpenAI `gpt-image-1` ou Gemini `gemini-2.5-flash-image`.
- `storage/settings.json` guarda as chaves. A API devolve as chaves mascaradas (`••••1234`).
- Texto→3D: o worker `ai_image` reescreve a ideia num prompt de vista frontal, fundo branco e **T-pose**
  para personagens (`pose`: `tpose` | `apose`; imagem enviada + `pose` = redesenho pago da mesma personagem), e gera a imagem. Em seguida vêm `bg_remove → shape → postprocess → textura`.
  Pipelines `text_to_3d[_tex]`.
- Chat de edição (`backend/app/chat.py`, `POST /api/jobs/{id}/chat`):
  - o LLM escolhe uma ação: retexture, edit_image, variation, reprocess, quality, rig ou none;
  - sem chave, palavras-chave em pt-BR escolhem a ação;
  - cada ação vira um job derivado;
  - o histórico fica por thread em `storage/chats/`.
- Jobs derivados (`POST /api/jobs/{id}/actions/{action}`) reaproveitam saídas com
  `source_job` + `seed_from`:
  - `post` = malha decimada;
  - `shape` = malha densa;
  - `final` = modelo final.
- A história é coletada recursivamente: repintar um modelo com rig, que veio de uma textura, ainda
  encontra o bg/shape/post originais.

**Exportação (`GET /api/jobs/{id}/export/{fmt}`)**
- O GLB é servido direto.
- glTF(zip), OBJ(zip), FBX, STL, PLY e USDZ são convertidos pelo Blender (`workers/export_blender/export.py`):
  - as texturas embutidas são escritas em disco antes, para o OBJ/FBX/USD levarem as cores;
  - o resultado fica em cache em `jobs/<id>/export/`.

**UI**
- Cabeçalho com painéis recolhíveis (`[` e `]`) e Ajustes.
- Painel Criar:
  - modos Imagem / Texto / Malha;
  - presets opcionais (Personagem, Criatura, Objeto, Low poly, Roblox, Impressão 3D);
  - instruções em texto livre;
  - "Marcar área importante" (arrastar sobre a imagem);
  - opções com nomes simples.
- Painel direito com abas:
  - **Modelo**: exportar com menu de formatos; Repintar / Esqueleto / Outra versão / Mais leve /
    Mais detalhe; mapas de textura;
  - **Conversar**;
  - **Criações**.
- Viewport:
  - fundo escuro/cinza/claro;
  - player das animações e "Ossos" (SkeletonHelper);
  - progresso grande no centro enquanto o modelo é criado.

**Fidelidade de cor e encaixe (`workers/texture_hy3d/reference.py`):**
- `match_chroma`: o Hunyuan3D-Paint inventa costas e lados com a paleta dele (um desenho P&B volta
  marrom-oliva). A crominância (Cb/Cr, BT.601) de toda a textura multiview é deslocada e escalada para
  a média/dispersão da referência na frente projetada. A luminância fica intacta, e o fator nunca
  passa de 1.0 (não satura). Fica registrado em `metrics.reference.chroma`.
- `refine_flow` só roda quando o encaixe afim deixa a silhueta com IoU < 0.93, e o warp só é mantido
  se melhorar o IoU em ≥ 0.02. Motivo: o guia é a vista frontal do multiview; em arte chapada ele às
  vezes põe o rosto nas costas, e o flow então achatava olhos e boca da referência.

**Testes da IA sem chave:** `test_chat_and_texture_plan_with_llm` sobe um servidor
OpenAI-compatível falso dentro do processo e cobre o chat via IA (com a imagem anexada), a edição de
imagem e `plan_texture`. A validação de ponta a ponta na GPU (texto→3D, edição por chat e plano por
IA) foi feita com o mesmo tipo de servidor falso, apontado em Ajustes como "Compatível com OpenAI".

**Miniaturas:** `POST /api/jobs/{id}/thumb` (PNG/JPEG/WebP ≤ 2 MB, re-encodado a 256 px em
`jobs/<id>/thumb.jpg`) grava `result.thumb_url` e publica o job. O visualizador envia o centro do canvas
1,5 s depois do enquadramento, só na vista Textura, parado e sem ossos, uma vez por job.

**Exportar para Roblox** (`fmt=roblox`): `.glb` com 1 unidade = 1 stud. A altura vem de `height_m`/0.28,
ou é 5,5 studs para os presets personagem/criatura/roblox, ou os metros do modelo × 1/0.28. Malhas com
mais de 19 900 triângulos são dizimadas (modificador antes da armature, grupos de vértices mantidos) e as
texturas são limitadas a 1024 px; esqueleto e animações NLA seguem no arquivo.

**Passada de foco** (`reference.project_focus`): dentro da caixa de foco já mapeada na vista
(`uv_stats.focus_box_view`), uma segunda projeção aceita superfícies até 88° (confiança de cos 0.035 a
0.2) e só substitui texels que a passada normal deixou para o multiview. Fios de cabelo quase de perfil
na frente do rosto deixam de aparecer como rachaduras escuras. Na criatura, o SSIM do rosto contra a
referência alinhada foi de 0.687 para 0.715. Fica registrado em `metrics.reference.focus_pass_texels`.

**Exportar para Godot** (`fmt=godot`): `.glb` em metros. Malhas sem armature recebem o sufixo
`-convcol`, e o Godot cria `StaticBody3D` + `CollisionShape3D` na importação. Verificado com o
Godot 4.6.1 em modo headless: malha estática com colisão; malha com rig com `Skeleton3D` e Idle/Walk/Wave.

**Interface:** soltar arquivo em qualquer lugar da janela (abre o painel Criar), tempo estimado na fila
(`frontend/src/lib/eta.ts`: mediana das durações por pipeline, misturando tempo decorrido e progresso)
e lista de atalhos (`?`).

**Nota de fidelidade** (`reference.fidelity`, em `metrics.reference.fidelity`): o texturizador
renderiza a frente do modelo a 512 px e compara com a referência alinhada. Mede o IoU da silhueta e o
SSIM em cinza dentro da caixa de foco ("rosto") ou na frente inteira, e calcula
`score = 100·(0.6·SSIM + 0.4·IoU)`. O painel Modelo mostra a nota e uma frase em linguagem simples.
Criatura com foco no rosto: 78. Cogumelo: 95.

**Lote:** soltar ou escolher várias imagens cria um job por imagem, com as mesmas opções (a área de
foco vale só para a primeira) e prioridade de lote a partir da segunda. A estimativa de tempo agrupa
pipelines da mesma família (`rgba_to_3d*` ≈ `image_to_3d*`, `+rig` ≈ base + 30 s).

**FBX para jogos** (`fmt=fbx_lod`): cópias `<nome>_LOD0/1/2` (100/40/15% dos triângulos, decimate)
e uma casca convexa `UCX_<nome>` feita de subconjuntos de vértices até ≤ 250 vértices (Unreal e Unity
reconhecem os nomes). Malhas com esqueleto saem só com LOD0. Reimportado no Blender: 5000 / 1998 / 748
triângulos e casca de 164. Ao importar GLBs com rig, o objeto "Icosphere" (forma dos ossos no glTF) é
apagado em todos os formatos. O cache de exportação é refeito quando `export.py` é mais novo que ele.

**Lados e costas pela IA de imagem** (`ai_back`, `workers/texture_hy3d/backview.py`): com um gerador de imagem
configurado, o texturizador pede **uma folha turnaround com 4 vistas ortográficas** (`front`, `right`, `back`,
`left` — mesma 1 chamada paga de antes, reusando `texture_faces/turnaround.py`), recorta `right`/`back`/`left`
em uma única carga do BiRefNet e enquadra como a frente. Antes de projetar, `pick_side_order` verifica se a IA
trocou ou espelhou `right`/`left` contra as silhuetas da malha (azim `±90`). Cada vista passa pelo ajuste fino
(`flow`) e `gather`, e as três vistas da IA são misturadas por **média ponderada por `w²`** (união probabilística
de alfa) para evitar costuras verticais em cilindros e cantos. A foto enviada sempre vence na frente, e o ajuste
de cor/croma do multiview (`match_chroma`) roda **antes** das vistas da IA para não desbotar lados e costas. Se a
folha não dividir em 4 painéis limpos (ou o provedor rejeitar `1536x1024`), cai automaticamente para o pedido
simples só das costas (`generate_back`). Os resultados vão para `metrics.reference.back` e
`metrics.reference.sides`. Além disso, o bake local (`bake.bake_multiview`) equilibra os pesos das 6 câmeras
(`(1.0, 0.75, 0.85, 0.75, 0.5, 0.35)`, `bake_exp=2`), reduz a erosão de borda de `17×17` para `5×5` px em 2048 px
(`angle_thres=80°`) e registra também `metrics.uv_seen`.

**Coleta por texel** (`reference.gather` + `fill_gaps`): o `back_project` do Hunyuan espalha pixels
da vista no atlas e descarta os pixels perto de toda quina de profundidade. No rosto, essas quinas são
as bordas das órbitas e da boca, justamente onde o xatlas corta as costuras UV. Os texels ali ficavam
com a cor mais clara do multiview e apareciam como linhas finas atravessando o olho. A coleta faz o
caminho inverso: cada texel recebe seu ponto 3D (`uv_feature_map`), passa por um teste de profundidade
contra o mapa de profundidade da câmera e lê a cor direto da vista alinhada. Ela só preenche os texels
que a projeção normal deixou vazios (`metrics.reference.gap_texels`), e as costas usam o mesmo
mecanismo. Na criatura foram 81 mil texels. A linha clara no olho direito sumiu e o brilho do olho do
desenho apareceu; o SSIM do rosto foi de 0.715 para 0.720 e a nota de 78 para 79. O cogumelo ficou em 95.
Também foi adicionada a margem "extend" (`bake.extend_charts`): a área fora das ilhas UV copia a borda
da própria ilha em vez da média do pull-push, o que evita costuras nos mipmaps dos motores de jogo.

**Estilo do projeto** (`settings.defaults.project_style`, até 300 caracteres): o worker `ai_image` o coloca
antes do estilo do preset em toda criação por texto. Edições de imagem não usam o estilo, porque mantêm o
estilo da imagem existente. Testado com o Gemini de verdade: o prompt reescrito trouxe "low poly" e
"bold thick outlines".

**Teste de imagem nos Ajustes** (`settings.model_check`): além de validar a chave, o teste confere se o
modelo escolhido aparece na lista da API e sugere os nomes mais parecidos (`difflib`). Um nome errado
antes só falhava no meio da geração.

**IA real (Gemini, 2026-11-28):**
- O chat na criatura escolheu repintar, marcou o rosto em [0.40, 0.01, 0.63, 0.25] e manteve as cores
  originais, com força 0.95. Nota 80, detalhe do rosto 0.828.
- `gemini-nano-banana-2.1` desenhou as costas no mesmo estilo de nanquim do desenho.
- Costas por IA na criatura (86a6688cf9a9): encaixe 0,73, 11,5% da textura. As costas deixaram de ser
  uma mancha escura lisa e ganharam coluna, costelas e o traço de nanquim; a frente não mudou.
- Texto→3D ("um baú de tesouro de madeira com detalhes dourados", 89fd3c7f01c9): 110 s no total
  (imagem 18 s, recorte 13 s, forma 22 s, ajuste 9 s, textura 49 s), nota de fidelidade 89.

**Nome de modelo quase certo** (`ai._close_model_retry`): quando a API responde "modelo não encontrado" e
a chave enxerga um nome quase idêntico (similaridade ≥ 0,9, por exemplo `x-2.` → `x-2.1`), a chamada é
refeita com esse nome. O aviso vai para o log do job, e `image_model` registra o modelo que de fato rodou.
Nomes diferentes nunca são trocados.

Ideias priorizadas para as próximas rodadas: `docs/IDEIAS.md`.

### 4.2 Instalação, configuração inicial e pacotes de modelos (2026-11-30)

**Pacotes** (`backend/app/core/packs.py`): um catálogo único de pesos (`MODELS`: repositório, padrões de
arquivo, pasta, arquivos que provam a instalação, tamanho, licença) e três pacotes. Cada pacote lista
os modelos que baixa e, por worker, parâmetros fixos (`set`) e tetos/pisos (`max`/`min`):

| Pacote | Modelos | Ajustes por etapa |
|---|---|---|
| `lite` (6 GB) | BiRefNet lite, 2mini turbo, Paint | `bg_remove` lite e ≤ 1024 px; forma octree ≤ 256, `num_chunks` 8000; textura ≤ 1024 px, `render_size` 1024, sem Delight (economiza 4,4 GB de disco) |
| `standard` (8 GB) | BiRefNet, 2mini turbo, Paint, Delight | nenhum: é exatamente a configuração medida nas seções 0.1/0.2 |
| `high` (12 GB+) | BiRefNet, **Hunyuan3D-2 turbo** (1,1 B), Paint, Delight | forma com `hunyuan3d-dit-v2-0-turbo` + VAE turbo e `num_chunks` 60000. Mesma estrutura de `config.yaml` do 2mini (conferido), então o carregador low-RAM do `shape_hy3d` serve sem mudanças |

- O job grava o pacote em `params.pack` ao ser criado (`JobQueue.submit`); a fila aplica
  `packs.stage_params` ao montar os parâmetros de cada etapa. Refazer um job usa o mesmo pacote; jobs
  antigos, sem `pack`, rodam como `standard`.
- Antes da primeira etapa, a fila confere se os pesos que aquelas etapas usam estão no disco
  (`missing_for_workers`). Se faltar algum, o job falha na hora com "Faltam modelos do pacote X",
  sem abrir nenhum worker.
- `recommend(vram, ram)`: o maior pacote que a placa e a RAM comportam; GPU desconhecida → `standard`.

**Configuração inicial** (`backend/app/setup.py`, `frontend/src/features/setup/SetupWizard.tsx`):
- `GET /api/setup`: hardware (NVML + psutil), verificações (GPU, VRAM do pacote, RAM, ambiente da GPU,
  código do Hunyuan3D-2, modelos, Blender, IAs, interface compilada), pacotes com o que já está baixado
  e o estado do download. Verificações `required` decidem `ready`.
- Instalações anteriores à tela (pacote não escolhido, mas o `standard` inteiro no disco) contam como
  configuradas e não veem o assistente.
- Download: `POST /api/setup/download` roda `python -m app.fetch_models --json --pack X` como
  subprocesso. O progresso soma os `.incomplete` do `huggingface_hub`; cancelar mata o processo; arquivos
  completos com o tamanho certo são pulados, então rodar de novo continua de onde parou. A mesma CLI
  serve o terminal e o `setup.ps1 -Pack X`. Recusa se sobrarem menos de 3 GB no disco.
- A tela abre sozinha enquanto `setup_done` for falso; depois, por Ajustes → Instalação e modelos. A
  CLI tem `3de setup [--pack X] [--download]`.

**Instalação** (`setup.ps1`, idempotente): confere git/uv/Node 20+, `uv sync` do backend e do ambiente
da GPU, clona o Hunyuan3D-2 no commit testado (`git fetch --depth 1 origin <sha>`), compila a interface
e, com `-Pack`, baixa os modelos. `start.ps1`/`start.cmd` sobem o servidor e abrem o navegador quando
ele responde.

**Outras correções desta rodada:**
- `EventBus.publish` chamado de rotas síncronas (threadpool) mexia em `asyncio.Queue` fora do loop;
  agora entrega pelo loop com `call_soon_threadsafe`.
- A regex de "pedaços soltos" do chat tinha um caractere backspace literal no lugar de `\b`, e
  "soltos" sozinho nunca casava.
- Uma f-string em `_sdk/ai.py` só compilava no Python 3.12 (o servidor declara 3.11+).
- O piso de RAM livre do watchdog aceita `HARNESS_MIN_FREE_MB` (os testes usam 0, para não depender
  do que mais está aberto na máquina).
- A interface carrega o visualizador 3D (three.js) sob demanda: a página de projetos baixa 266 KB em vez
  de 1,4 MB.

### 4.3 Referência em 3/4, reflexos e low poly geométrico (2026-11-30)

**Problema medido.** Das 13 criações da biblioteca, a maioria tinha referência em 3/4 (van, rádio,
cafeteira, sacos, copos), mas a projeção nítida sempre usava a câmera frontal. O encaixe afim falhava
(IoU 0,66–0,76) e o fluxo óptico "corrigia" deformando a foto em até 300 px: lateral de inox virava
frente, farol borrado, reflexos do vidro esticados sobre a jarra. A pontuação de fidelidade não pegava
isso, porque o fluxo faz qualquer imagem caber na silhueta.

**Câmera da referência** (`reference.find_camera`). Rasteriza a silhueta da malha de 39 câmeras
(azimute −60…60 a cada 10°, elevação 0/15/30), ranqueia pelo IoU com só centro e escala, e roda o
alinhamento completo nas 3 melhores e na frente. A frente só ganha se empatar (margem 0,01). Encaixes
que precisam espelhar a imagem perdem 0,03: em geral são o lado oposto visto no espelho. Quando a
câmera do lado espelhado encaixa igual (caixas), decide a correlação de cinza com a textura do
multiview naquela câmera (`mirror_of` / `appearance`). Projeção, coleta por texel, foco, costas por IA
(azim + 180) e a nota de fidelidade usam essa câmera; o peso de UV também. O fluxo óptico só roda na
câmera frontal (o guia é a vista frontal do multiview) e é descartado se mover a imagem mais que 2,5%
da vista: em objetos de quinas retas ele entortava as fileiras de teclas.
Medido: cafeteira 0,755 → 0,915 (elev 15, azim −30), van 0,655 → 0,926 (azim 30), caixa registradora
escolhe elev 15/azim 10, coelho (personagem de frente) continua na frente com resultado igual.

**Reflexos** (`reference.highlight_mask`). Pixels quase sem cor (saturação < 0,06) que estão muito mais
claros que a saída do delight no mesmo ponto, comparados a 512 px (a escala do delight, para que letras
finas não pareçam brilho), recebem peso zero na projeção e ficam com o multiview, pintado a partir da
imagem sem luz. Se passar de 20% do objeto, é a cor dele e nada é removido. Medido: reflexos da jarra
e do topo da cafeteira marcados (2,9%); teclas e visor da caixa registradora intactos (0%). Sem o
modelo delight (pacote Leve) não há máscara. O prompt da imagem por IA também pede superfícies sem
brilho especular.

**Low poly geométrico** (`postprocess/planar.py`, liga com `flat`). Antes de decimar: crescimento de
regiões pela normal (12°), detalhe raso (até 2,5% da diagonal: teclas, gravações, relevos de texto)
achatado no plano grande em que está, e cada vértice projetado nos planos ao redor (1 plano = projeção,
2 = aresta, 3 = canto; mínimos quadrados com um leve puxão para a posição original). Depois decima e faz
uma segunda passada que endireita as arestas. Personagens e criaturas não perdem relevo (nariz e olhos
também são rasos). Modelos facetados não recebem normal map: ele é assado contra normais suaves e
sombrearia errado com faces chapadas. Medido na caixa registradora (3000 tris): 12 planos cobrindo 77%
da área, as teclas viram textura num painel plano, gaveta e visor continuam rebaixados.

### 4.4 Visual "Geométrico": pintura por face pela IA de imagem (2026-11-30)

Para objetos duros e simples (máquinas, móveis, caixas, gabinetes), o multiview por difusão deixa a
textura com cara de difusão: letras borradas, adesivos derretidos, cores sujas. O visual `geometrico`
(`paint: "faces"`, liga `flat`, 2000 tris) troca a pintura por esta:

1. **Imagem geométrica** (`ai_image`, `geometric=true`, `GEOMETRIC_PROMPT_SUFFIX`): a IA de imagem desenha
   o objeto hard-surface em 3/4, levemente de cima, com faces grandes e planas e todo detalhe impresso no
   plano, sem brilho. Se o usuário enviou uma imagem, ela vira referência dessa redação (pipelines
   `geo_to_3d[_tex]`). Variações e passes de qualidade reusam a imagem já feita
   (`image_to_3d_faces`/`rgba_to_3d_faces`).
2. **Forma e low poly planar**, como em 4.3.
3. **Pintura por face** (`workers/texture_faces`). As normais da malha são agrupadas em até 6 direções de
   vista (cones de 35°, presas aos eixos quando a até 10° deles). Cada vista é uma câmera ortográfica com
   a mesma escala para todas, então a densidade de texel é uniforme. Cada face vai para a vista que a vê
   mais de frente entre as que de fato a enxergam (raster de IDs por face, algoritmo do pintor). Por vista,
   um template em traço (silhueta cinza, vincos > 30° em linha escura) vai para a IA com a imagem do
   objeto e a primeira pintura feita, para manter a coerência. A IA pinta aquele lado reto. A saída é
   alinhada pela caixa da silhueta e refeita se o IoU < 0,82. A base nunca é pintada: recebe a cor
   predominante. As ilhas UV são os grupos conexos de faces de cada vista, empacotados em prateleiras.
   O fundo de cada pintura é sangrado para fora da silhueta para não aparecer costura preta no mip.

Custo: 1 imagem geométrica + ~6 pinturas (Gemini), ~2–3 min. Medido no gabinete de fliperama (só texto
→ modelo): 6 vistas, IoU 0,97–0,999 na 1ª tentativa, logo/arte lateral/etiquetas traseiras nítidas.
Limites: pede um gerador de imagem configurado (sem ele a API recusa com 422 e o seletor desativa o
visual); funciona melhor com formas de poucos planos. Em superfícies curvas ou personagens, use os
outros visuais. Pode haver costura leve entre lados pintados em chamadas diferentes. Retexturizar,
editar ou refazer um modelo pintado por face mantém o modo (`faces_existing`,
`reprocess_faces_existing`, `edit_to_3d_faces`).

### 4.5 Superfícies limpas no visual geométrico (2026-12-02)

**Problema.** Com a textura nítida por cima, os defeitos da malha passaram a aparecer: o "ondulado" do
modelo de forma virava calombos na frente da bomba e no vidro do fliperama, e o aro do relógio virava um
polígono de 24 lados. Duas causas: o snap só achava plano em 65% da bomba (3.387 regiões de ruído) e
exportávamos sombreamento facetado (cada triângulo com a sua normal, então 1° de calombo já aparece).

1. **Denoise com preservação de aresta** (`planar.denoise`): filtro bilateral das normais das faces
   (Zheng et al. 2011, 25 iterações, σr 0,3), depois atualização dos vértices (Sun et al. 2007). O ruído
   de poucos graus é alisado; arestas de dezenas de graus ficam. Só em objetos (personagens e criaturas
   mantêm o relevo). Bomba: plano em 65% → 84% da área, regiões 3.387 → 652.
2. **Curva continua curva** (`keep_curves`, só no visual geométrico; o low poly continua facetado de
   propósito). Uma região crescida com 12° é ou um plano com ruído ou uma fatia de curva. Na curva a
   normal gira de forma sistemática com a posição; no ruído ela varia ao acaso. `_is_curved` regride
   o desvio da normal pela posição: curva = R² > 0,6 e giro > 12°. Medido: fatias do aro do relógio
   R² ~0,9 e ~28° de giro; lados da bomba R² 0,05–0,45 e 1–11°.
3. **Sombreamento por ângulo de vinco** (`views.crease_normals`, 35°, parâmetro `crease`): cada canto
   faz a média das faces do vértice que dobram menos que o ângulo. Arestas reais ficam vivas; curvas e
   o resto de calombo ficam lisos.
4. **Mistura entre vistas em faces oblíquas** (`views.blend_views`, parâmetro `blend`). Cada lado é
   pintado numa chamada própria, então uma faixa curva vista por várias pinturas saía em listras de
   tons diferentes. Cada pixel agora mistura as cores de todas as pinturas que enxergam aquele ponto 3D,
   com peso facing⁴: face de frente fica com a própria pintura (texto não duplica), face a 45° mistura
   meio a meio.

5. **Nivelamento de costura** (`views.level_seams`, parâmetro `level`; Lempitsky & Ivanov 2007). Onde
   dois lados pintados em chamadas diferentes se encontram numa superfície contínua (< 20°), resolve
   por mínimos quadrados um deslocamento de cor suave por (vértice, lado) que faz as cores baterem na
   junta, limitado a ±40 por canal. Em dobras de 25–30° (frente e tampo do painel do fliperama) não
   nivela: lá a diferença de cor costuma ser de propósito, e nivelar tingia o painel.
6. **Template sem degrau**: o template que vai para a IA era sombreado com um cinza por triângulo, o
   que num aro curvo virava uma escada de tons que a IA copiava na pintura. Agora é sombreado por
   pixel com as mesmas normais de vinco do export.

As pinturas alinhadas ficam salvas no estágio (`paint_<vista>.png`). `reuse_dir` refaz o atlas, a
malha ou o sombreamento sem novas chamadas à IA. `transfer_from` (um .glb já pintado de uma versão
anterior) renderiza a pintura antiga pelas vistas da malha nova e monta o atlas a partir dela: limpar
a geometria de um modelo pronto sai de graça (~15 s, zero chamadas).

### 4.6 Primitivas, simetria e referências laterais (2026-12-02)

- **Ajuste de primitivas** (`planar.fit_primitives`, ligado com `keep_curves`): os retalhos curvos
  (faces curvas conexas) que são um cilindro (eixo = direção perpendicular a todas as normais; seção
  por círculo de mínimos quadrados) ou uma esfera, dentro de um erro pequeno (≤ 0,4% da diagonal e
  ≤ 4% do raio), têm os vértices projetados nela. Vértices já presos a planos ficam. Aro do relógio:
  desvio do raio 0,32% (pipeline antigo) → 0,13% (denoise + curvas) → **0,04%** (com primitivas).
- **Irregularidade medida** (média do ângulo entre faces vizinhas em superfícies lisas, sem contar
  arestas reais > 25°), pipeline antigo → novo: videocassete 0,99° → 0,46°, TV 1,38° → 0,80°, caixa
  registradora 0,96° → 0,44°, cafeteira 2,16° → 0,90°, bomba 2,93° → 1,81°.
- **Simetria** (`postprocess/symmetry.py`, parâmetro `symmetry`, desligado por padrão): acha o plano
  de espelho x = c só pelas superfícies viradas para os lados (topo e frente caem sobre si mesmos com
  qualquer c), com varredura e refino nos pares casados, e leva cada vértice ao meio do caminho até o
  gêmeo espelhado (ponto-a-plano, ao longo da normal). Partes sem gêmeo (a mangueira da bomba) ficam.
  Calibrado na biblioteca: objetos espelhados 0,98–1,0 de casamento, garrafa com alça 0,13, bico de
  perfil 0,44; na bomba acha o centro do corpo (x = −0,057, medido −0,064 pela faixa frontal) e não o
  da caixa envolvente. Depois do denoise não mudou a irregularidade (−0,14° a +0,05°), por isso é opt-in.
- **Referências laterais** (`texture_faces/turnaround.py`, ligado por `ai_back` no visual geométrico):
  uma chamada desenha a folha frente/direita/trás/esquerda; ela é cortada pelos vãos brancos e só é
  usada se vierem exatamente 4 desenhos. Cada lado reto recebe o seu painel como "imagem 2" do pedido.
  Sem ela cada chamada inventa os lados que não vê e os tons divergem entre lados. **Ainda não validada
  com chamadas reais** (créditos do Gemini esgotados em 2026-12-02); o corte e o fallback têm teste.
- **Hunyuan3D-2mv avaliado e descartado (2026-12-02)**, ver 4.7.

### 4.7 Benchmark: forma de 1 vista (2mini) × várias vistas (2mv)

Pergunta: gerar as laterais com a IA de imagem e usar o Hunyuan3D-2mv (forma a partir de frente,
esquerda, trás e direita) daria geometria melhor que o 2mini com uma imagem? Medido sem IA de imagem:
7 props CC0 do Poly Haven (TV, boombox, galão, orelhão, relógio de lareira, furadeira, extintor) como
verdade, renderizados no Blender (ortográfico, fundo transparente), forma gerada por cada variante e
comparada à malha original (normalizada pela diagonal, alinhada por ICP com escala; chamfer = distância
média entre superfícies, F@x = fração de pontos a menos de x da outra superfície). RTX 4060, turbo,
5 passos, octree 256.

| Variante | Chamfer | F@1% | F@2,5% | Tempo |
|---|---|---|---|---|
| 2mini, vista frontal pura | 4,96% | 30 | 57 | 3 s |
| **2mini, vista 3/4 de cima (o que o pipeline usa)** | **0,81%** | **82** | 95 | **3 s** |
| 2mv turbo, 4 vistas perfeitas | 0,95% | 66 | 95 | 33 s (VAE sem FlashVDM) |

Com só a frente, o 2mini não sabe a profundidade e achata o objeto (relógio, galão e orelhão viram
placas). A vista 3/4 que o prompt geométrico já pede resolve isso, e aí o 2mini empata ou ganha do 2mv,
que só foi melhor nos objetos redondos e cheios de partes (furadeira, extintor). Isso com vistas
laterais *perfeitas*, o melhor caso para o 2mv; desenhadas pela IA seriam piores. Conclusão: não vale
trocar o modelo de forma nem gastar chamadas para isso. As referências laterais continuam úteis para a
*pintura* (4.6), não para a geometria.

Nota de 2026-12-04: o ICP dessa medição partia só de 4 giros e travava em reconstruções achatadas, o que
inflou a linha frontal. Com a métrica corrigida (12 giros, 8 props), o 2mini fica em ~3,2% na frontal e ~0,86%
na 3/4: a conclusão se mantém. O seletor best-of-N por profundidade (MoGe-2) foi medido e não entrou; ver
`PESQUISA_QUALIDADE_3D.md` §2.

### 4.8 Corpos sem patas: o esqueleto `serpent` (2026-12-04)

Os três esqueletos anteriores (humano, ave, quadrúpede) supõem membros. Uma cobra caía no humano
("virilha não encontrada: usei proporções padrão") ou na ave, e os pesos por calor vazavam de uma volta
do corpo para a que encosta nela. O quarto arquétipo, em `workers/rig_blender/rig.py`, funciona assim:

- **Linha central por conjuntos de nível geodésicos** (Lazarus & Verroust 1999):
  - os dois pontos da superfície mais distantes entre si, medidos pela própria superfície (Dijkstra no
    grafo de vértices soldados), são o focinho e a ponta da cauda;
  - anéis de mesma distância fatiam o corpo, e os centroides dos anéis traçam a coluna, mesmo enrolada,
    porque a distância corre pela pele e não pelo ar entre voltas encostadas;
  - a ponta mais grossa é a cabeça;
  - o pescoço é o ponto mais fino logo atrás do bojo da cabeça.
- **Detecção no `auto`**:
  - comprimento ≥ 7× a espessura e ≥ 2,2× a altura;
  - menos de 4% da superfície fora de 2,4× o raio da fatia (patas saltam desse teste);
  - roda antes do quadrúpede, exceto com `preset` `character` ou `roblox`;
  - a IA de visão também pode responder `serpent`, mas só a nota dela é usada: as juntas são medidas.
- **Ossos**:
  - `Head` + `Body01..BodyNN`, com N entre 14 e 28, cerca de um osso a cada 25° de curvatura da cobra
    deitada (uma cobra enrolada precisa de mais);
  - duas correntes saem do meio do corpo (~43% a partir da cabeça, perto do centro de massa): a da frente
    aponta para a cabeça, a de trás para a cauda. Levantar um osso da frente ergue tudo à frente dele
    (dar o bote), e a onda do rastejar balança as duas metades em torno do meio, no lugar.
- **Pele pela posição ao longo da coluna**, não pela distância no espaço: cada vértice tem um parâmetro t
  geodésico de 0 a 1, e o peso mistura (smoothstep) os dois ossos vizinhos em t. Pedaços soltos (olhos,
  presas) pegam o t do vértice mais próximo. Não usa calor.
- **Animações**:
  - `Walk` e `Run`: marcha serpenoide (Hirose), em que o ângulo de cada junta é uma senoide que corre da
    cabeça para a cauda;
  - `Sidewinding` (onda lateral + onda vertical defasada em 90°) e `Concertina` (compressão/extensão em sanfona);
  - antes da onda, a marcha desfaz as curvas da pose em que o modelo foi gerado, mas só da parte deitada
    (um pescoço erguido fica como foi feito) e no máximo 35° por junta;
  - a raiz desliza para o centro do corpo ficar parado;
  - também: `Idle`, `Attack` (recua em S e dá o bote), `Hit`, `LookAround`, `Fall` (morre de barriga para
    cima) e `RangeOfMotion`;
  - as poses feitas à mão citam a frente do corpo como "F1..F4" e se espalham por quantos ossos houver.
- **Imagem das poses**: vista de cima, a 58° de elevação, porque a cobra se move no chão.
- **Export Unreal**: `BodyNN` vira `spine_NN`.

Correção que vale para qualquer corpo deitado: o proxy de voxels dos pesos por calor tinha o voxel
proporcional só à altura. Numa cobra de 3 m com 15 cm de altura isso dava milhões de voxels, e o Blender
ficou mais de 40 min sem terminar. Agora o voxel segue `max(altura, maior extensão / 2)`; humanos e
quadrúpedes não mudam.

Medido com `backend/bench/research/serpent/eval_rig.py`: cada clipe avaliado a cada 2 quadros.

- `estir.` = pior aresta ÷ comprimento em repouso.
- `rasgo` = arestas que passam de 1,5×.
- `vaz.` = vértices que se movem diferente dos vizinhos.

| Corpo | Antes: esqueleto escolhido | Antes: estir. / rasgo / vaz. | Agora: ossos | Agora: estir. / rasgo / vaz. |
|---|---|---|---|---|
| Cobra em S (sintética) | humano (sem detectar) | 31,7× / 3,75% / 0,55% | 16 | 1,45× / 0% / 0% |
| Cobra enrolada, voltas encostadas | ave | 21,0× / 6,44% / 1,96% | 27 | 2,2× / 1,34% / 0,28% |
| Cobra gerada (gpt-image-2 + 2mini) | humano (sem detectar) | 10,6× / 5,15% / 0,11% | 30 | 2,27× / 1,71% / 0% |

Com os mesmos ossos da coluna, só trocando a pele por calor, a cobra enrolada vai a 29× / 6,8% / 4,7%.
O que resta de rasgo na enrolada é geométrico: o lado de dentro de uma volta apertada foi modelado
comprimido e estica ao desenrolar. A recomendação é gerar a cobra esticada em S, vista de cima em 3/4.
Os três modelos antigos com rig que ainda têm a malha de entrada (um humano, dois quadrúpedes) continuam detectados como antes, com o mesmo
número de ossos.

---

### 4.9 O agente dentro da plataforma (2026-12-18)

O agente (MCP, CLI, qualquer harness) julga e corrige um modelo sem abrir o app:

- **`view_model` / `POST /api/jobs/{id}/view`**: `workers/render_blender/view.py` (Blender headless, Workbench) renderiza o `.glb` pronto de qualquer ângulo, em qualquer quadro de qualquer clip, com pose de ossos do agente e sombreado `textured | clay | weights | skeleton`. O backend valida o pedido antes de abrir o Blender (`backend/app/view_spec.py`), junta os quadros numa folha com rótulos e guarda em `jobs/<id>/view/<hash>.png` (hash = pedido + arquivo do modelo + script). A resposta traz `bones` (posição 0..1 na mesma grade do `inspect_rig`) e `clips`.
- **`inspect_rig` + `guidance`** (seção do rig): juntas em 0..1, achados automáticos e correção gratuita.
- **Skills**: `cli/SKILL.md` + `cli/skills/*/SKILL.md` (esqueleto, ateliê, animação, textura). `3de install-skill` instala todas; o MCP as serve como recursos `3dengine://skill/*` e pela ferramenta `read_skill`.
- Textura, costas e lados: o Hunyuan preenche o que nenhuma vista cobriu (≈40–45 % do atlas em personagem) com uma média das cores vizinhas, e desligar o `delight` não muda isso (medido na mesma imagem, 2026-12-18); o Pixal3D gera esses lados de verdade. Por isso personagem e criatura vão para o Pixal3D no modo auto.

## 5. Plano em fases

Cada fase tem um **gate**: só avance quando o critério estiver medido nesta máquina.

### Fase 0 — Fundação e medição (agora)
- [x] Gerenciador de workers com Job Object, watchdog, cancel, timeout e cerca de VRAM.
- [x] SDK de worker + worker sintético + testes (RAM soft/hard, cancel gracioso/forçado, kill de netos,
      timeout, serialização).
- [x] Runner do benchmark (`backend/bench/run_bench.py`): candidatos em `candidates.toml`, VRAM
      amostrada a cada 200 ms, RAM (USS) + commit, resultados em `storage/bench/results.csv`.
- [x] `gpu_probe` (diagnóstico sem pesos) e fixtures renderizados pelo Blender headless.
- [x] Calibração do teto: VRAM conta como commit no WDDM → teto = RAM + VRAM total (seção 0.1).
- [x] `fetch_weights.py` com download seletivo e `--dry-run`.
- [ ] **Usuário:** *Sysmem Fallback = Prefer No* para `workers\envs\gpu\.venv\Scripts\python.exe`.
- [x] Pesos do conjunto A baixados; workers `bg_remove`, `shape_triposr`, `shape_hy3d` medidos (seção 0.2).
- [ ] Carga mais rápida no `shape_hy3d` (sem init aleatório) e medir o Hunyuan3D-2.1 shape para o modo Produção.
- [x] Texturização sem nvcc: `workers/texture_hy3d` troca o `custom_rasterizer` por um rasterizador em
      PyTorch puro (`shims/custom_rasterizer.py`, mesmo truque de z-token, ~150 ms por vista 2048²).
      Medido no pipeline completo (robô, 20k tris, 2K), estágio de textura com 53,5 s, pico de 4,4 GB
      de VRAM no torch (5,5 GB no dispositivo, com o desktop) e 2,7 GB de RAM (USS):
      - delight (SD pix2pix, 50 passos): 9 s
      - paint turbo (6 vistas, 10 passos): 12 s
      - projeção + preenchimento pull-push: 7 s
      - normal map: 2,5 s

      Regras aprendidas:
      - VAE com slicing: o lote de 6 vistas em 512² estourava os 8 GB.
      - `cap_vram_to_free()`: com o sysmem fallback ligado, um excesso vira OOM limpo em vez de
        vazar para a RAM.
      - O text encoder do paint nunca é carregado: o modo turbo usa embeddings aprendidos.
      - O VAE `.bin` usa nomes de atenção do diffusers 0.23 (`legacy_diffusers_attention`).
      - A normal map é tangent-space (OpenGL, +Y), feita com KNN na malha densa ponderado pela
        concordância de normais, usando a `transform` que o `postprocess` agora devolve.
      - Rugosidade e metal ainda são constantes (0,8 / 0); os mapas de ORM ficam para o Hunyuan3D-2.1 paint.
- [ ] Opcional (+8 GB): Hunyuan3D-2.1 shape. Texto→imagem (FLUX.2 klein, 16 GB brutos) fica para quando
      houver disco, ou com pesos pré-quantizados de terceiros.

**Gate:** tabela de benchmark preenchida e uma escolha de modelo por estágio, baseada em números.

### MVP — Imagem → 3D Draft → .glb game-ready (sem UI rica)
- Workers `bg_remove`, `shape_draft`, `postprocess` (decimação, normalização da origem/pivô na base,
  escala em metros, correção de normais, exportação `.glb`).
- Fila SQLite + API mínima (`POST /jobs`, `GET /jobs/:id`, `WS /events`, `POST /jobs/:id/cancel`).
- Página única: upload de imagem, barra de progresso e viewer R3F com `frameloop="demand"`.

**Gate:** 20 jobs seguidos sem intervenção, RAM do backend estável (±20 MB) e VRAM voltando ao baseline
depois de cada estágio.

### V1 — Texto → 3D completo + Studio
- `img_gen` com variações (2–4) e aprovação de silhueta antes do 3D.
- Modo Produção (`shape_prod`) + `texture_pbr` (Albedo/Normal/Roughness/Metallic, 1K/2K, delighting).
- Presets de estilo e de exportação por engine (Roblox/Godot/STL).
- UI completa: Studio de 3 colunas, inspetor (shaded/wire/clay/canais PBR, métricas), fila com
  progresso por estágio, rodapé de telemetria, snapshot-swap do canvas durante jobs.
- Biblioteca com thumbnails automáticos (render headless do Blender no `postprocess`), tags e busca.
- Lote noturno com retomada pós-reboot.

**Gate:** texto → asset texturizado em Produção dentro do orçamento de 11 GB de RAM, sem sysmem fallback.

### V2 — Qualidade de produção e extensões
- Retopologia em quads (InstantMeshes/QuadriFlow), bake high→low de normal map, LODs automáticos.
- Exportação `.fbx/.obj/.stl` e comparação lado a lado Draft × Final.
- Módulos via `worker.toml`: texturas seamless PBR, re-texturização de malha enviada, multi-view
  (2–4 imagens), auto-rig.
- Ponte DCC: addon do Blender (o MCP for Blender já existe no seu ambiente), plugin Godot por HTTP e
  import para o Roblox Studio.
- Otimização: FP8 compute via torchao em estágios onde o benchmark mostrar ganho real.

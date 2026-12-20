---
name: 3dengine
description: Hub e roteador do estúdio 3D local 3dengine (Hunyuan3D-2 + TRELLIS.2-4B INT8 PBR, retopologia quad, rig e animação) via MCP `3dengine` ou CLI `3de`. Comece aqui sempre que o usuário pedir para gerar, inspecionar, corrigir, retopologizar, animar ou exportar um modelo 3D.
---

# 3dengine — Framework de Criação 3D

Estúdio 3D local na GPU do usuário (otimizado para **8 GB VRAM / 16 GB RAM**) + Blender. Tudo aparece ao vivo em `http://127.0.0.1:8000`.

> **Como navegar neste framework:** siga os links abaixo conforme a etapa do processo.
> - **Agente com arquivos:** abra os links `.md` relativos.
> - **Agente só com MCP:** chame `read_skill("<nome>")` ou leia `3dengine://skill/<nome>`.

## Mapa do processo

```mermaid
flowchart LR
    A["1. Status\nget_status"] --> B["2. Criar\ncreate_model"]
    B --> C["3. Inspecionar\nworkbench"]
    C --> D{"Defeito?"}
    D -->|"Cor / costas / PBR"| E["texture"]
    D -->|"Malha densa / tris"| F["retopo"]
    D -->|"Esqueleto / pesos"| G["rigging"]
    D -->|"Movimento / clips"| H["animation"]
    E --> C
    F --> G
    G --> H
    H --> I["4. Exportar\nexport_model"]
    D -->|"Aprovado"| I
```

## Guias especialistas (siga o link da etapa)

| Etapa / Dúvida | Arquivo (repo / instalado) | MCP |
|---|---|---|
| Cor, costas, PBR (ORM+AO), `turnaround`, `geometrico`, Pixal3D | [3dengine-texture](skills/3dengine-texture/SKILL.md) | `read_skill("3dengine-texture")` / `3dengine://skill/3dengine-texture` |
| Retopologia quad (`retopo_model`), orçamentos, QuadriFlow | [3dengine-retopo](skills/3dengine-retopo/SKILL.md) | `read_skill("3dengine-retopo")` / `3dengine://skill/3dengine-retopo` |
| Câmera livre, `clay`, `weights`, `compare_models`, QA visual | [3dengine-workbench](skills/3dengine-workbench/SKILL.md) | `read_skill("3dengine-workbench")` / `3dengine://skill/3dengine-workbench` |
| Esqueleto (R15, ave, quadrúpede, serpente), `guidance`, `regions` | [3dengine-rigging](skills/3dengine-rigging/SKILL.md) | `read_skill("3dengine-rigging")` / `3dengine://skill/3dengine-rigging` |
| Revisão de clips, loops, pose neutra antes de exportar | [3dengine-animation](skills/3dengine-animation/SKILL.md) | `read_skill("3dengine-animation")` / `3dengine://skill/3dengine-animation` |
| Auditoria de pacote, ícones 2D RGBA, retarget BVH/Mixamo | [3dengine-game-pack](skills/3dengine-game-pack/SKILL.md) | `read_skill("3dengine-game-pack")` / `3dengine://skill/3dengine-game-pack` |

## 1. Antes de tudo

Chame `get_status`. Repasse qualquer item em `warnings` (ex.: servidor rodando código antigo, pesos `pbr` faltando, atualização pendente). Confira `pbr.available` (o pipeline híbrido padrão **Hunyuan3D-2 + TRELLIS.2-4B INT8 PBR**).

## 2. Escolha a rota de criação

| O que o usuário deu | Chamada | Custo |
|---|---|---|
| **Imagem pronta** (caminho ou URL) | `create_model(image=...)` | grátis |
| Imagem + **folha turnaround 4 vistas** | `create_model(image=..., turnaround=...)` | grátis |
| Várias fotos do **mesmo** objeto | `create_model(views=[...])` ou `{"front": ..., "back": ...}` | grátis |
| Precisa **redesenhar** (outra pose, remover parte, misturar refs) | `create_model(reference_images=[...], prompt=...)` | **IA paga** |
| Só descrição em texto | `fetch_reference_image` + linha acima, ou `visual="geometrico"` / `text_only=True` | **IA paga** |
| Malha pronta (`.glb`, `.obj`, `.stl`, `.fbx`) | `create_model(image=...)` | grátis |

- **Nunca** mande a imagem do usuário em `reference_images` se ele quer o desenho como é (isso paga e altera o modelo).
- Imagem anexada sem caminho em disco: peça o caminho; não substitua por descrição em texto.
- Pergunte antes de qualquer chamada paga (`paid_ai`).

## 3. Ajuste os parâmetros

- `kind`: `character` / `creature` (seres vivos) ou `object` (props/cenário).
- `rig=True`: **só corpo inteiro de pé com braços afastados do tronco** (T-pose ideal, A-pose serve). Braço colado rasga o ombro: avise e ofereça `pose="tpose"` (**paga**).
- `visual`: `jogo` (padrão, 10k tris, 1K), `realista` (herói, 20k tris, 2K), `psx`/`pixel`/`lowpoly` (retrô), `forma` (sem cor / impressão 3D), `geometrico` (caixas/placas/texto pintados lado a lado, **paga**).
- `engine`: **deixe sem passar** (`auto`). Com PBR pronto, `auto` usa o pipeline híbrido único **Hunyuan3D-2 + TRELLIS.2-4B INT8 PBR** (malha reta, PBR 360° ORM+AO, OKLab + feathering). Detalhes e exceções: [3dengine-texture](skills/3dengine-texture/SKILL.md).
- **1 modelo = 1 objeto.** Fios, correntes e bigodes finos saem errados (faça na engine).

## 4. Sempre inspecione e roteie o defeito

`create_model` / `wait_job` já devolvem as imagens; `inspect_model` repete. Compare **frente, lado e costas** com a referência e seja franco. Para câmera livre, `clay` ou `weights`, siga [3dengine-workbench](skills/3dengine-workbench/SKILL.md).

| Defeito encontrado | Ação direta | Guia |
|---|---|---|
| QA completo antes de aprovar/exportar | `verify_asset(job_id, target="roblox")` (checa escala, PBR, malha, rig, sockets e `rules` do projeto) | [3dengine-game-pack](skills/3dengine-game-pack/SKILL.md) |
| Comparar métricas ANTES vs DEPOIS | `diff_models(job_a, job_b)` | [3dengine-workbench](skills/3dengine-workbench/SKILL.md) |
| Parte inventada ou membro deformado | `regenerate_model(job_id, count=3, rig=False)` → `compare_models` | [3dengine-workbench](skills/3dengine-workbench/SKILL.md) |
| Pedaços soltos / flutuantes | `clean_model(job_id)` (ou `box` da grade 0..1) | — |
| Cor/costas/brilho metálico ruim | `turnaround=` / `style_from=` (DNA OKLab grátis) / `retexture_model` / `engine="pixal3d"` (exceção) | [3dengine-texture](skills/3dengine-texture/SKILL.md) |
| Todas as sementes erram a mesma parte | `edit_model_image(job_id, instruction="...")` (**paga**, inglês) | — |
| Malha triangulada ruim p/ editar ou rigar | `retopo_model(job_id, target_faces=4000, symmetry=...)` | [3dengine-retopo](skills/3dengine-retopo/SKILL.md) |
| Junta errada / capa ou cabelo puxado | `inspect_rig` → `rig_model(guidance=..., regions=...)` | [3dengine-rigging](skills/3dengine-rigging/SKILL.md) |
| Clipe estranho ou criar animação nova | `view_model(preset="clip", clip="Walk")` / `compose_animation(job_id, name, keyframes)` | [3dengine-animation](skills/3dengine-animation/SKILL.md) |
| Estilo retrô / orçamento de triângulos | `stylize_model` / `reprocess_model` | — |
| Exportar pacote completo + ícones + manifest | `export_pack(project, output_dir, fmt="roblox", icons=True)` | [3dengine-game-pack](skills/3dengine-game-pack/SKILL.md) |

## 5. Custo, fila e exportação

- **Grátis:** forma, PBR 3D, `turnaround`, `retopo_model`, esqueleto, estilo, limpeza, `reprocess_model`, variações de imagem.
- **Pago:** imagem nova/editada, `pose="tpose"`, `geometrico`, `ai_back` e IA de visão opcional no rig (`ai_rig=False` pula). Informe o conteúdo de `paid_ai`.
- **Fila:** 1 job por vez na GPU (~1–3 min no híbrido PBR; 3–8 min no Pixal3D). Se `still_running: true`, chame `wait_job`. Falhou: `get_model` → `retry_job`.
- **Exportar:** `export_model(job_id, output_path, fmt="roblox"|"godot"|"fbx_lod"|"unreal"|"glb"|"stl")`.
- `delete_model`, `delete_project` e `cancel_job` só com pedido explícito.

## Sem MCP: CLI `3de`

No Windows: `3de <comando>` (PowerShell/cmd) ou `3de.cmd <comando>` (Git Bash); se não estiver no PATH, `python "<pasta-do-3dengine>/cli/3de.py" <comando>`. `--json` dá saída estruturada. Para ligar o MCP em outra IA: `3de mcp-config`.

```text
3de status | 3de up
3de create img.png -p <proj> --kind character --visual jogo [--turnaround sheet.png] [--style-from anchor_id] --wait
3de create --view front:f.png --view back:b.png -p <proj> --wait
3de look <id> | 3de verify <id> --target roblox | 3de diff <id_a> <id_b>
3de view <id> --preset clip --clip Walk --frames 8 --out vista.png
3de anim-compose <id> --name Salute --recipe receita.json
3de variation <id> --count 3 --no-rig --wait | 3de compare <id1> <id2>
3de clean <id> --wait | 3de retopo <id> --faces 4000 [--symmetry] --wait
3de rig-inspect <id> --out pasta | 3de rig <id> [--guidance j.json] [--no-ai-rig] --wait
3de stylize <id> psx --wait | 3de reprocess <id> 6000 --wait | 3de retexture <id> --wait
3de edit <id> "english instruction" --wait   # paga
3de get <id> --fmt roblox --out <pasta> | 3de export-pack -p <proj> --fmt roblox --out <pasta> --icons
```

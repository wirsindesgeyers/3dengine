---
name: 3dengine
description: Gera, inspeciona, ajusta e exporta modelos 3D (props, personagens, criaturas) com o 3dengine local do usuário via servidor MCP (`3de-mcp.cmd`) ou CLI `3de` — escolhendo o visual certo (`geometrico` para objetos hard-surface pintados por face, ou referências de imagem + `jogo`/`realista`/`psx` para orgânicos e personagens) e entregando pronto para Roblox, Godot, Unity ou impressão 3D.
---

# 3dengine (MCP e CLI `3de`)

O 3dengine é um estúdio local (FastAPI + GPU com Hunyuan3D-2 + Blender + IA de imagem opcional) que gera modelos 3D texturizados, com esqueleto R15 e 6 animações opcionais. Tudo o que o agente cria aparece ao vivo na interface web (`http://127.0.0.1:8000`).

> **Prefira o MCP `3dengine` sempre que estiver conectado** (`3de mcp-config` mostra como ligar em qualquer IA). As ferramentas MCP devolvem os renders 3D, a imagem base e o mapa do corpo com grade `0..1` diretamente na resposta (`ImageContent`), sem depender de shell nem caminhos no disco. Se não estiver no ambiente MCP, use a CLI `3de`.

## Tabela de decisão: qual `visual` usar (pare a "cara de difusão")

| O que você está criando | `visual` | Por quê |
|---|---|---|
| Caixas, fliperama, máquina de venda, baú, móvel, monitor, placa, veículo, objeto mecânico, qualquer peça com **letras, botões, adesivos, telas ou quinas retas** | **`geometrico`** | Gera uma referência de faces planas e pinta **cada lado ortogonalmente** pela IA de imagem — zero cara borrada de difusão. Exige gerador de imagem configurado. |
| Prop orgânico, criatura ou personagem estilizado para jogo | **`jogo`** | 10 mil triângulos, textura 1K equilibrada. |
| Personagem ou prop herói detalhado | **`realista`** | 20 mil triângulos, textura 2K, forma em octree 380. |
| Jogo retrô PS1 | **`psx`** | 3 mil triângulos, textura 128 px com pontilhado e acabamento fosco. |
| Low poly facetado clássico | **`lowpoly`** | 3 mil triângulos com faces planas + textura multiview. |
| Arte em pixel art | **`pixel`** | 3 mil triângulos, cores chapadas em pixel art. |
| Escultura / impressão 3D sem cor | **`forma`** | Malha densa sem textura (`stl` / `glb`). |

## Motor 3D: `engine` (`--engine`)

| `engine` | Quando |
|---|---|
| `auto` (padrão do projeto) | Pixal3D para `character`/`creature` com textura quando instalado; o resto no padrão. |
| `pixal3d` | Quando lados e costas importam: personagem, criatura, veículo, prop volumoso. 3–8 min, uma imagem, sempre com textura. |
| `hunyuan` | Objeto chapado de frente, embalagem, plástico transparente, texto/rótulo, multivista, `geometrico`, `forma`, ou pressa. |

Confira em `get_status` (`pixal3d.available`) / `3de status`. Modelos do Pixal3D não têm repintura nem "mais detalhe": gere uma variação (`engine="hunyuan"` volta ao padrão). A frente é pintada com a própria imagem; lados e costas são inventados: compare o render antes de entregar, e abaixo de ~10 mil triângulos confira cabelo e alças.

## O que o 3D local consegue (planeje os assets antes de gerar)

O modelo imagem→3D local é pequeno: ele **funde ou some com partes finas** e **derrete objetos pequenos amontoados**:
- **Um asset = um objeto isolado.** "Estação de café", "mesa posta" ou "bancada com ferramentas" viram chamadas separadas (garrafa, xícara, bandeja…), montadas depois no motor do jogo.
- **Nada fino pendurado:** fios, correntes, cabos, cordas, antenas finas ou bigodes viram espinhos ou somem — gere só a parte sólida e faça o fio no motor do jogo.
- **Coisas muito finas** (folha de papel, cédula) é melhor fazer direto no motor com plano + textura; objetos chatos (bandeja, livro) funcionam melhor em vista 3/4 de cima.
- **Personagem para animar (`rig=True`):** peça de pé, em **A-pose** (braços afastados do tronco, pernas separadas) e passe `kind="character"` (ou `"creature"`).
- **Objetos orgânicos/personagens precisam de referências:** sem `reference_images` (`--ref`), o modelo local tende a inventar formas genéricas. Para `geometrico`, só texto já funciona bem (e referências também ajudam).

---

## Fluxo recomendado pelo MCP

1. **Ambiente e projeto:**
   - `get_status()` → confirma GPU/VRAM, pacotes baixados (`setup_ready`), gerador de imagem e Blender.
   - `list_projects()` / `get_project(project)` → escolhe o projeto certo (ou `create_project` / `update_project`).
2. **Referências (para não-geométricos):**
   - Use imagens do usuário ou busque candidatas na web e chame `fetch_reference_image(url)` para baixar e **enxergar** cada uma inline antes de escolher 1–3 boas (assunto inteiro, frente/3-4, sem cortes).
3. **Criar:**
   - `create_model(prompt=..., reference_images=[...], visual=..., project=..., rig=..., wait=True)`
   - Quando o usuário mandar várias fotos/PNGs do **mesmo** objeto de vários ângulos ("fique igual a estes PNGs"): passe `views=[...]` (2 a 16 caminhos/URLs ou `{"front": ..., "right": ..., "back": ..., "left": ..., "top": ...}`), de preferência com `visual="lowpoly"` ou `"geometrico"`. Zero chamadas de IA de imagem: classifica os ângulos, compara `2mini` × `2mv` por silhueta e projeta os PNGs direto nas faces.
   - Se `wait_timeout_s` estourar em criações pesadas, a ferramenta retorna `still_running: true` sem erro: basta chamar `wait_job(job_id)` de novo.
4. **Inspecionar (obrigatório antes de entregar):**
   - `create_model(wait=True)`, `wait_job` e `inspect_model` já devolvem as imagens inline:
     1. **Render 3D em 4 vistas** (`frente | 3/4 de cima | lado direito | costas`)
     2. **Imagem base 2D** (`imagem_base_do_3d`)
     3. Se tiver esqueleto: **mapa do corpo com grade `0..1`** + **poses de teste**
5. **Corrigir com ferramentas diretas (sem chat):**
   - Bolinhas/lascas flutuando → `clean_model(job_id)` (ou `box=[x0,y0,x1,y1]` da grade)
   - Textura borrada de difusão em objeto duro → recrie com `visual="geometrico"`
   - Costas/rosto/detalhes fracos em orgânicos → `retexture_model(job_id, description=..., focus_box=[...], ai_back=True)`
   - Modelo geométrico (`visual="geometrico"`) → `sheet_paint=True` e `candidates=3` (best-of-N da forma contra falhas) já são o padrão; passe `--candidates 3..4` em peças difíceis de qualquer visual ou `sheet_paint=False` só se precisar forçar pintura lado a lado
   - Falha de forma/geometria → `regenerate_model(job_id, mode="variation", candidates=3)` (escolhe a melhor de N sementes por consenso + silhueta + detectores)
   - Falta ou sobra parte na silhueta → `edit_model_image(job_id, instruction="english instruction")`
   - Braço puxando capa/cabelo/ombro nas poses → `rig_model(job_id, regions=[{"box":[x0,y0,x1,y1],"follow":"not_arms"}], arm_lift="low")`
   - Criatura não-humana (galinha/ave ou quadrúpede) ou acessório complexo → `rig_model(job_id, rig_type="auto"|"bird"|"quadruped", ai_rig=True)` (detecta automaticamente galinhas/aves com asas e boné/acessórios quando há Visão configurada; gera clipe `Fly` para aves)
   - Corpo sem patas (cobra, minhoca, enguia) → `rig_model(job_id, rig_type="serpent")` (o `auto` também detecta). Gere a cobra **esticada em S, vista de cima em 3/4**, não enrolada: voltas encostadas viram uma malha só e esticá-las no rastejar estica a pele
   - Estilo retrô sem refazer malha/esqueleto → `stylize_model(job_id, preset="psx"|"pixel"|"lowres")`
   - Orçamento de triângulos, faces planas ou bordas → `reprocess_model(job_id, target_tris=..., flat=..., silhouette_refine=...)` (`silhouette_refine=True` é o padrão em modelos de imagem: ajusta o contorno da malha no plano da câmera sem deformar profundidade)
   - Falha transitória → `get_model(job_id)` para ler o estágio e `retry_job(job_id)`
6. **Exportar:**
   - `export_model(job_id, output_path, fmt="roblox"|"godot"|"fbx_lod"|"unreal"|"glb"|"stl"|...)`

---

## Fluxo equivalente pela CLI (`3de`)

Como chamar no Windows: `3de <comando>` (PowerShell/cmd), `3de.cmd <comando>` (Git Bash) ou `python <pasta>/cli/3de.py <comando>`. Use `--json` para saída estruturada.

1. `3de status` (ou `3de up` se o servidor estiver parado).
2. `3de projects` / `3de project-new "Nome" --target roblox [--visual geometrico] [--rig]` / `3de project-update <proj> --visual ...`.
   - Motor 3D: `--engine auto|hunyuan|pixal3d` em `create`, `project-new` e `project-update`.
3. `3de fetch <url>` e confira as imagens baixadas com `Read`.
4. `3de create --ref img1.png --prompt "..." -p <proj> --visual jogo --wait`
   - Para objeto duro: `3de create --visual geometrico --prompt "..." -p <proj> --wait` (não precisa `--text-only`).
   - Para imagem já recortada / malha `.glb`: `3de create arquivo.png --direct -p <proj> --wait`.
   - Para várias vistas do mesmo objeto (ex. pasta com vários PNGs): `3de create --view img1.png --view img2.png ... --visual lowpoly -p <proj> --wait` (ou `--view front:f.png --view right:r.png ...`).
5. `3de look <id>` → salva o render em 4 vistas, a imagem base e as poses; **abra o render com `Read`** antes de entregar.
6. Ajustes diretos (preferíveis ao `3de chat`):
   - `3de clean <id> [--box x0,y0,x1,y1] --wait`
   - `3de retexture <id> [--description "..."] [--focus x0,y0,x1,y1] [--ai-back] [--sheet-paint|--no-sheet-paint] --wait`
   - `3de edit <id> "english instruction" --wait`
   - `3de rig <id> [--rig-type auto|humanoid|bird|quadruped|serpent] [--no-ai-rig] [--arm-lift low] [--region x0,y0,x1,y1:not_arms] --wait`
   - `3de stylize <id> <psx|pixel|lowres|none> [--pixels N] [--colors N] [--dither] --wait`
   - `3de reprocess <id> <tris> [--flat] [--silhouette-refine|--no-silhouette-refine] --wait`
   - `3de quality <id> --detail alto [--candidates 3] --wait` / `3de variation <id> [--candidates 3] [--engine pixal3d|hunyuan] --wait`
7. `3de get <id> --fmt roblox --out <pasta>`

## Regras de segurança e fila

- A GPU processa **um job por vez** (2 a 10 min por criação completa); evite disparar vários criações pesadas em paralelo sem necessidade.
- `delete_model` / `delete_project` / `cancel_job` (`3de delete --yes`, `3de cancel`) só com pedido explícito do usuário.
- Referências da web guiam forma e material: para assets originais, combine referências e descreva no prompt o que muda.

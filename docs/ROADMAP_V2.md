# Roadmap v2 — Branch `v2-studio`

Branch de desenvolvimento de longo prazo criada a partir de `main` (`4619dbf`, PR #8) em **2026-12-20**.
Objetivo: evoluir o 3dengine por baixo dos panos ao longo das próximas 1–3 semanas (sem abrir PR ainda) para que a próxima atualização entregue um salto claro em **qualidade 3D/PBR**, **rig colaborativo com o harness**, **animação**, **interface (UI)**, **MCP** e **capacidades para jogos**.

> **Regras da branch (`v2-studio`):**
> - Commits frequentes, pequenos e testados (`uvx ruff check` + `pytest`).
> - Backend nunca importa `torch`; API ↔ MCP ↔ CLI ↔ docs ↔ `test_mcp_contract.py` sempre sincronizados.
> - Manter orçamento de hardware alvo: **RTX 4060 8 GB VRAM / 16 GB RAM**.
> - Atualizar o **Registro de entregas** ao final deste arquivo a cada marco concluído.

---

## Pilar 1 — Qualidade 3D, PBR e eficiência (8 GB VRAM)

| ID | Entrega | Impacto | Esforço | Status |
|---|---|---|---|---|
| Q1 | **Estimativa rápida pré-`dual_grid` em `workers/texture_pbr/main.py`** — evitar o 1º `dual_grid(1024)` descartado quando a malha já vai descer para `896`/`768` | Menos segundos em props densos, menor pico de RAM/VRAM | P | ✅ |
| Q2 | **Controle opcional de `metallic` para orgânicos** (`metallic_max` em `texture_pbr/finish.py`, API, MCP e CLI) — evita criaturas escuras/úmidas saírem com `metallic_mean ~0.80` | Realismo imediato em monstros/criaturas sem apagar metal real em armaduras/robôs | P | ✅ |
| Q3 | **Close de rosto dedicado** — opção `face_closeup` em `texture_pbr/finish.py` reforçando o terço superior/cabeça | Olhos e expressão bem mais nítidos sem subir todo o atlas | M | ✅ |
| Q4 | **Simetria opcional (eixo X)** — opção `symmetry_x` em `texture_pbr/finish.py` com blend suave L↔R | Elimina assimetrias acidentais de difusão | M | ✅ |
| Q5 | **Retoque localizado de textura (`patch_box`)** — máscara `[x0, y0, x1, y1]` em `texture_pbr/finish.py` para reprojetar só uma região | Iteração cirúrgica em segundos | G | ✅ |
| Q6 | **Pivô, escala e orientação canônicos por categoria** — checagem automática de `dimensions_m` (`0.05..30 m`) e `body_map.z0` no `pack_audit.py` | Menos ajustes manuais ao importar em Roblox/Godot/Unity/Unreal | P | ✅ |

---

## Pilar 2 — Rig colaborativo (3dengine + harness do usuário, zero API paga)

A grande vantagem de o usuário rodar um harness com visão (Antigravity, Claude Code, Codex, Cursor) é que o **próprio agente** pode atuar como a camada de visão e validação — sem exigir chaves pagas extras.

| ID | Entrega | Impacto | Esforço | Status |
|---|---|---|---|---|
| R1 | **`inspect_rig` multivista (`frente + lateral + costas`) com grade `0..1`** — `side_map.png` salvo pelo Blender + folha 3 painéis em `rig_report.py` (funciona também em rigs antigos) | Agente passa a corrigir `u`, `v` **e `uy`** com precisão real, de graça | M | ✅ |
| R2 | **Loop assistido de rig (`rig_audit` / protocolo nas skills)** — exemplo prático de `guidance` multivista (`u`, `v`, `uy`) usando os 3 painéis em `3dengine-rigging` | Muito menos rigs tortos na 1ª entrega | M | ✅ |
| R3 | **Novos arquétipos de esqueleto** — `floating`, `winged_humanoid` e `arachnid` validados no Blender 4.5 LTS | Abre o sistema para inimigos e criaturas não-padrão | G | ✅ |
| R4 | **Sockets / pontos de encaixe automáticos** (`HandR_Grip`, `HandL_Grip`, `Head_Hat`, `Back_Mount`) exportados como empties/attachments | Equipar espada, escudo, chapéu e mochila direto na engine | M | ✅ |
| R5 | **Inspetor interativo de juntas no viewer web** (`JointInspector.tsx`) — lista juntas `(u, v, uy)` e copia JSON `guidance` pronto com 1 clique | Controle fino sem custo de API | M | ✅ |

---

## Pilar 3 — Animação de nível estúdio

| ID | Entrega | Impacto | Esforço | Status |
|---|---|---|---|---|
| A1 | **Novos clips procedurais de jogo** — `Die`, `StrafeLeft`, `StrafeRight`, `Carry`, `Swim`, `Interact`, `Block` (humanoide) | Pacote completo pronto para jogo sem depender de assets externos | M | ✅ |
| A2 | **Importação e retargeting de BVH / Mixamo FBX** (`workers/rig_blender/retarget.py`, `POST /api/jobs/{id}/retarget`, MCP `import_animation`, CLI `3de anim-import`) | Usar milhares de animações prontas do Mixamo/mocap no seu personagem gerado | G | ✅ |
| A3 | **Seleção e exportação granular de clips** (`?clips=`, `export_model(clips=[...])`, `3de get --clips`) | Arquivos mais leves e controle exato para Unity/Godot/Roblox/Unreal | M | ✅ |
| A4 | **Ajuste de energia da animação** (`anim_intensity` `0.4..1.8` em `AnimBuilder`, `rig_blender/main.py` e `rig.py`) | Personalizar energia do movimento ("pesado" vs "energético") | P | ✅ |
| A5 | **Qualidade de movimento e contato de pés** — checagem automática de foot-sliding e penetração no chão em `Idle`/`Walk`/`Run` (`foot_contact` + `rig_findings`) | Elimina "patinação" e pés afundando antes mesmo de exportar | M | ✅ |

---

## Pilar 4 — Interface (UI/UX) de próxima geração

| ID | Entrega | Impacto | Esforço | Status |
|---|---|---|---|---|
| U1 | **Comparador lado a lado sincronizado** — dois modelos no mesmo contexto WebGL (1 GPU context, câmera espelhada em todos os modos PBR/clay/wire) | Decisão visual instantânea na web UI | M | ✅ |
| U2 | **Timeline de animação no viewport** — play/pause, scrubber, velocidades `0.25×`–`2×`, reiniciar (`R`), loop (`L`), frame/tempo em segundos | Revisar animações como num viewer profissional | M | ✅ |
| U3 | **Inspetor de canais PBR e wireframe** — dropdown `PBR` (`Albedo | AO | Roughness | Metallic`) via `CanvasTexture` + `Textura | Clay | Wire | Normais` | Diagnóstico visual imediato (ex.: pegar `metallic` alto ou UV esticado) | M | ✅ |
| U4 | **Organização da biblioteca** — favoritos (`★`), busca e filtros (`Todos | ★ | Rig | Quad | PBR`) no `Rail.tsx` | Essencial quando o projeto cresce para 50–200 assets | P | ✅ |
| U5 | **Painel de modelo mais rico** — exibe `Metálico médio`, `Rugosidade`, `AO médio`, `Quads` e `Sockets` em `Details.tsx` | Sensação de estúdio rápido e previsível | P | ✅ |

---

## Pilar 5 — MCP, automação e expansão do workspace para jogos

| ID | Entrega | Impacto | Esforço | Status |
|---|---|---|---|---|
| M1 | **Ferramentas MCP de animação e sockets** (`compose_animation`, `import_animation`, `export_model(clips=...)`) | Agente controla não só o mesh/rig, mas todo o pacote animado | M | ✅ |
| M2 | **Criação de kits/lotes consistentes** (`POST /api/projects/{pid}/batch`, MCP `create_batch`, CLI `3de batch`) com orçamento, estilo e paleta compartilhados | Montar um pacote coeso de 10–30 props para um jogo inteiro | M | ✅ |
| M3 | **Orçamentador / auditor de performance de cena** (`pack_audit.py`, `GET /api/projects/{pid}/audit`, MCP `audit_pack`, CLI `3de audit`) | Qualidade técnica garantida antes de subir para Roblox/Godot/Unity | P | ✅ |
| M4 | **Ícones 2D transparentes RGBA** (`GET /api/jobs/{id}/icon`, MCP `render_icon`, CLI `3de icon`) reutilizando `view.py` | Conecta o 3dengine direto à UI e inventário do jogo | M | ✅ |
| M5 | **Expansão do framework de skills** — nova `3dengine-game-pack` (auditoria, ícones RGBA, retarget BVH/Mixamo, export por clips) | Qualquer IA conduz projetos inteiros com consistência | P | ✅ |

---

## Ordem sugerida de execução (ondas)

1. **Onda 1 — Base de alto impacto e custo zero (P/M):** `Q1` (pré-estimativa `dual_grid`), `Q2` (`metallic` opcional orgânico), `R1` (`inspect_rig` multivista `frente+lado+costas`), `U3` (inspetor de canais PBR/wireframe no viewport) e `U2` (timeline de animação).
2. **Onda 2 — Estúdio de animação & jogo:** `A1` (novos clips), `A3` (seleção/export granular de clips), `A5` (checagem de foot-slide/chão), `R4` (sockets de encaixe), `U1` (comparador lado a lado).
3. **Onda 3 — Poder de produção (grandes entregas):** `A2` (retarget Mixamo/BVH), `R3` (novos arquétipos), `M2` + `M3` + `M4` (kits consistentes, auditor de cena, ícones transparentes de inventário).
4. **Onda 4 — Refino fino:** `Q3` (close de rosto), `Q4` (simetria), `Q5` (inpaint UV localizado), `R5` (gizmos de junta no viewer).

---

## Registro de entregas (`v2-studio`)

| Data | Commit | Itens | Resumo |
|---|---|---|---|
| 2026-12-20 | `d937403` | Setup | Branch `v2-studio` criada a partir de `main` (`4619dbf`, PR #8) e roadmap inicial registrado. |
| 2026-12-20 | `f450953` | Onda 1 (`Q1`, `Q2`, `R1`, `U2`, `U3`) | Pré-estimativa `dual_grid` por área (calibrada em 10 props), `metallic_max` opcional (API/MCP/CLI/worker), `inspect_rig` 3 vistas (`FRONT | SIDE | BACK` + `side_map.png`), inspetor de canais PBR no viewport (`Albedo/AO/Roughness/Metallic`) e timeline com `1.5×`/`2×`, `R`, `L` e segundos. |
| 2026-12-20 | `4e6c843` | Onda 2 (`A1`, `A3`, `A5`, `R4`, `U1`) | 7 novos clips humanoides (`Die`, `StrafeLeft`, `StrafeRight`, `Carry`, `Swim`, `Block`, `Interact`), sockets automáticos (`HandR_Grip`, `HandL_Grip`, `Head_Hat`, `Back_Mount`), checagem de foot-slide/chão (`foot_contact` + `rig_findings`), export granular `?clips=` (Blender/API/MCP/CLI) e comparador lado a lado em 1 único contexto WebGL. |
| 2026-12-20 | `75520b2` | Onda 3 (`M3`, `M4`, `A2`, `M5`) | Auditor técnico de projeto (`audit_pack`), ícones 2D RGBA transparentes (`render_icon` reutilizando `view.py`), retargeting automático de `.bvh`/Mixamo `.fbx` para R15 (`import_animation` / `retarget.py`) e nova skill `3dengine-game-pack` (MCP agora com 30 ferramentas e 7 skills linkadas). |
| 2026-12-20 | `9a30a1c` | Onda 4 (`U4`, `U5`, `M2`, `Q6`, `R2`) | Favoritos (`★`), busca e filtros (`Todos/★/Rig/Quad/PBR`) no `Rail.tsx`, detalhes expandidos (`Metálico`, `Rugosidade`, `Sockets`), geração em lote consistente (`create_batch` / `3de batch`, MCP agora com 31 ferramentas), checagem canônica de escala/base no `pack_audit` e exemplo guiado multivista em `3dengine-rigging`. |
| 2026-12-20 | `37c9c94` | Validação real (`ANTES vs AGORA`) | Testado em GPU (RTX 4060 8 GB) + Blender 4.5 LTS: `Q1` pulou `1024→768` (`enc_s` `12.45→6.46s`, `-48%`); `Q2` reduziu `metallic_mean` `0.799→0.251` (`-68.6%`); `R1` 3 vistas (`2312×768`); `A1` `19→26` clips (corrigidos braços em `Strafe/Carry/Block/Interact` após inspeção visual!); `R4` `4` sockets; `A5` `foot_contact ok=True`; `A3` 3 clips `-17.3%`; `M4` ícone RGBA `81.5%` transparente em `2.3s`; `M3` corrigido para não alertar jobs `pixal3d` como legado (`112→96` alertas). |
| 2026-12-20 | `c421f7c` | Fechamento v2 (`back_map` + `A4` + `R3/floating` + `Q3/Q4/Q5` + `R5`) | `back_map.png` real (`yaw=180°`) validado visualmente no mago `7dc42a84d300`; `anim_intensity` (`0.4..1.8`); novo arquétipo `floating` (sincronizado em backend/MCP/CLI/UI/skills); opções `face_closeup`, `symmetry_x` e `patch_box` em `texture_pbr/finish.py`; `JointInspector.tsx` com cópia 1-clique do JSON `guidance`. |
| 2026-12-20 | `f6b1161` | Fechamento completo (`winged_humanoid`, `arachnid` + exposição ponta a ponta) | `face_closeup`, `symmetry_x`, `patch_box` e `anim_intensity` expostos em API/pipeline/MCP/CLI/docs/contrato; `winged_humanoid` (20 ossos, 27 clips, 4 sockets) e `arachnid` (19 ossos, 8 patas, 7 clips) + `floating` (4 ossos, 7 clips) validados no Blender 4.5 LTS; corrigidos `ctx.cy` e retorno `bool` de `voxel_heat_weights`. |
| 2026-12-20 | `d504d4c` | 6 ferramentas agênticas (`verify_asset`, `diff_models`, `compose_animation`, `export_pack`, `style_from`, `project_rules`) | 35 ferramentas MCP sincronizadas com API/CLI/docs/skills/contrato. Testado ponta a ponta em GPU (RTX 4060) + Blender 4.5 LTS: `style_from` OKLab (42,5 s, 5.542 MB VRAM; baú→rádio `0.352→0.462` vs âncora `0.502`), `compose_animation` (3,6 s + tira 6 frames 2,3 s; corrigidos braço esquerdo em T-pose, chaves no frame inicial e continuidade de quatérnios), `verify_asset`, `diff_models`, `export_pack` (manifest + ícone RGBA + audit) e `rules` persistentes. |
| 2026-12-20 | *(este commit)* | Studio UI v2 (fechamento) | Frontend conectado a todo o backend v2: QA `verify_asset` + correções 1-clique (`Details.tsx`), Diff HUD no comparador (`Viewport.tsx`), modal `Pacote` com `audit_pack` + `export_pack` + editor de `rules` (`PackModal.tsx`, `ProjectDialog.tsx`, `Workspace.tsx`), importação `.bvh`/Mixamo `.fbx` (`AnimBar.tsx`), export por clips + ícones RGBA (`Details.tsx`), controles `metallic_max`/`symmetry_x`/`face_closeup`/`style_from`/`anim_intensity` + arquétipos `floating`/`winged_humanoid`/`arachnid` (`Composer.tsx`), presets de luz, escala `1,75 m` e gizmos de sockets 3D (`Viewport.tsx`). `tsc --noEmit` + `vite build` verdes (`458 ms`). |

---
name: 3dengine-game-pack
description: Auditoria técnica de pacotes de jogos (`audit_pack`), ícones 2D transparentes para inventário/UI (`render_icon`), importação/retarget de animações BVH/Mixamo (`import_animation`) e exportação seletiva de clips. Use ao preparar um conjunto de assets para Roblox, Godot, Unity ou Unreal.
---

# Pacote de Jogo, Auditoria & Ícones

**Navegação:** ← Hub: [3dengine](../../SKILL.md) | ← Animações: [3dengine-animation](../3dengine-animation/SKILL.md) | 🔍 Câmera: [3dengine-workbench](../3dengine-workbench/SKILL.md)
*(MCP: `3dengine://skill/3dengine` · `3dengine-animation` · `3dengine-workbench`)*

## 1. Fluxo de entrega de pacote

1. **Defina regras persistentes do projeto (opcional):**
   - MCP: `update_project(project="...", rules=["manter metálico <= 0.25 em orgânicos", "exportar Idle,Walk,Run,Die"])` (até 20 regras salvas em `project.settings["rules"]`).
2. **Valide cada asset individualmente ou compare ANTES vs DEPOIS:**
   - MCP: `verify_asset(job_id, target="roblox")` → `pass | warn | fail`, `score`, `project_rules` e `suggested_calls`.
   - MCP: `diff_models(job_a, job_b)` → deltas de triângulos, VRAM, quads, AO/metallic/roughness, ossos, sockets, `foot_slide_h` e clips.
   - CLI: `3de verify <id> --target roblox` · `3de diff <id_a> <id_b>`
3. **Audite o projeto inteiro** antes de exportar:
   - MCP: `audit_pack(project="...", target="roblox"|"godot"|"unity"|"unreal")`
   - CLI: `3de audit -p <projeto> --target roblox`
   - Confira `score` / `grade` (`A–D`), `total_tris`, `estimated_tex_vram_mb`, `pbr_ready_pct`, `retopo_count`, `sockets_total`, `foot_contact_issues` e cada item de `warnings`.
4. **Corrija os alertas** seguindo o link certo:
   - `tris` acima do orçamento → `reprocess_model` ou [3dengine-retopo](../3dengine-retopo/SKILL.md)
   - `high metallic_mean` ou paleta desalinhada → `metallic_max=0.25` ou `style_from=<anchor_id>` (transferência OKLab grátis, [3dengine-texture](../3dengine-texture/SKILL.md))
   - `foot_contact` ou `rig_quality` ruim → [3dengine-rigging](../3dengine-rigging/SKILL.md)
5. **Adicione animações externas ou autorais (grátis):**
   - Retarget BVH/Mixamo: `import_animation(job_id, file_path=".../Walking.fbx", clip_name="WalkCustom")` (`3de anim-import`)
   - Coreografia por keyframes: `compose_animation(job_id, name="Salute", keyframes=[...])` (`3de anim-compose`) — compila Bezier em `NLA_TRACK` e devolve tira de 6 frames + `foot_contact`.
6. **Exporte um asset ou o pacote inteiro (com manifest + ícones RGBA):**
   - Asset único: `export_model(job_id, out, fmt="roblox", clips=["Idle", "Walk", "Run", "Die"])` (`3de get <id> --fmt roblox --clips Idle,Walk,Run,Die --out pasta/`)
   - Pacote completo: `export_pack(project="...", output_dir="pack/", fmt="roblox", clips=[...], icons=True)` (`3de export-pack -p <proj> --fmt roblox --out pack/ --icons`)
7. **Gere ícones 2D transparentes avulsos para inventário/UI:**
   - MCP: `render_icon(job_id, size=256, yaw=35, elev=18, output_path="icons/item.png")`
   - CLI: `3de icon <id> --size 256 --out icons/item.png`

## Próximos passos (siga o link)

| Se... | Vá para |
|---|---|
| Precisa melhorar textura ou `metallic_mean` de um item do pacote | [3dengine-texture](../3dengine-texture/SKILL.md) |
| Precisa reduzir/organizar malhas em quads | [3dengine-retopo](../3dengine-retopo/SKILL.md) |
| Precisa corrigir juntas, sockets ou contato de pés | [3dengine-rigging](../3dengine-rigging/SKILL.md) |
| Voltar ao hub principal | [3dengine](../../SKILL.md) |

---
name: 3dengine-game-pack
description: Auditoria técnica de pacotes de jogos (`audit_pack`), ícones 2D transparentes para inventário/UI (`render_icon`), importação/retarget de animações BVH/Mixamo (`import_animation`) e exportação seletiva de clips. Use ao preparar um conjunto de assets para Roblox, Godot, Unity ou Unreal.
---

# Pacote de Jogo, Auditoria & Ícones

**Navegação:** ← Hub: [3dengine](../../SKILL.md) | ← Animações: [3dengine-animation](../3dengine-animation/SKILL.md) | 🔍 Câmera: [3dengine-workbench](../3dengine-workbench/SKILL.md)
*(MCP: `3dengine://skill/3dengine` · `3dengine-animation` · `3dengine-workbench`)*

## 1. Fluxo de entrega de pacote

1. **Audite o projeto** antes de exportar:
   - MCP: `audit_pack(project="...", target="roblox"|"godot"|"unity"|"unreal")`
   - CLI: `3de audit -p <projeto> --target roblox`
   - Confira `score` / `grade` (`A–D`), `total_tris`, `estimated_tex_vram_mb`, `pbr_ready_pct`, `retopo_count`, `sockets_total`, `foot_contact_issues` e cada item de `warnings`.
2. **Corrija os alertas** seguindo o link certo:
   - `tris` acima do orçamento → `reprocess_model` ou [3dengine-retopo](../3dengine-retopo/SKILL.md)
   - `high metallic_mean` em criatura/personagem orgânico → `metallic_max=0.25` ([3dengine-texture](../3dengine-texture/SKILL.md))
   - `foot_contact` ou `rig_quality` ruim → [3dengine-rigging](../3dengine-rigging/SKILL.md)
3. **Adicione animações externas (opcional, grátis):**
   - MCP: `import_animation(job_id, file_path=".../Walking.fbx", clip_name="WalkCustom")`
   - CLI: `3de anim-import <id> Walking.fbx --name WalkCustom`
   - Aceita `.bvh` e Mixamo `.fbx`, mapeia ossos para R15 automaticamente e preserva os clips e sockets (`HandR_Grip`, `HandL_Grip`, `Head_Hat`, `Back_Mount`).
4. **Exporte só os clips que o jogo usa:**
   - MCP: `export_model(job_id, out, fmt="roblox", clips=["Idle", "Walk", "Run", "Die"])`
   - CLI: `3de get <id> --fmt roblox --clips Idle,Walk,Run,Die --out pasta/`
5. **Gere ícones 2D transparentes para inventário/UI:**
   - MCP: `render_icon(job_id, size=256, yaw=35, elev=18, output_path="icons/item.png")`
   - CLI: `3de icon <id> --size 256 --out icons/item.png`

## Próximos passos (siga o link)

| Se... | Vá para |
|---|---|
| Precisa melhorar textura ou `metallic_mean` de um item do pacote | [3dengine-texture](../3dengine-texture/SKILL.md) |
| Precisa reduzir/organizar malhas em quads | [3dengine-retopo](../3dengine-retopo/SKILL.md) |
| Precisa corrigir juntas, sockets ou contato de pés | [3dengine-rigging](../3dengine-rigging/SKILL.md) |
| Voltar ao hub principal | [3dengine](../../SKILL.md) |

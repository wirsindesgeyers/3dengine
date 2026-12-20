---
name: 3dengine-animation
description: Animações geradas pelo 3dengine para personagens com esqueleto — clips por arquétipo, loops vs one-shot, revisão quadro a quadro e o que fazer quando o movimento fica estranho. Use ao entregar personagem animado ou ao revisar andar, pulo e gestos.
---

# Animações do 3dengine

**Navegação:** ← Anterior: [3dengine-rigging](../3dengine-rigging/SKILL.md) | 🔍 Câmera: [3dengine-workbench](../3dengine-workbench/SKILL.md) | ← Hub: [3dengine](../../SKILL.md)
*(MCP: `3dengine://skill/3dengine-rigging` · `3dengine-workbench` · `3dengine`)*

O rig gera os clips junto com o esqueleto (salvo `animations=False`). Para conferir, **olhe**: `view_model(job_id, preset="clip", clip="Walk", frames=8, yaw=35)`.

## 1. Clips por arquétipo

- **humanoid**: `Idle, Walk, Run, StrafeLeft, StrafeRight, Carry, Swim, Jump, Land, Fall, Die, Crouch, Sit, Attack, Kick, Hit, Block, Interact, Wave, Cheer, Point, Dance, Nod, HeadShake, LookAround, RangeOfMotion`
- **bird**: `Idle, Walk, Run, Jump, Fall, Crouch, Attack, Fly, LookAround, Cheer`
- **quadruped**: `Idle, Walk, Run, Jump, Fall, Crouch, Attack, LookAround`
- **serpent**: `Idle, Sidewinding, Concertina, Attack, Hit, Fall, LookAround`
- **floating**: `Idle, Hover, Sway, Attack, Hit, Fall, LookAround`
- **winged_humanoid**: todos do `humanoid` + `Fly`
- **arachnid**: `Idle, Walk, Run, Attack, Hit, Fall, LookAround`

O resultado do rig traz `clips: [{name, group, loop, frames}]` (`group` ∈ `move | action | gesture | test`).
- **Uma vez só** (sem loop): `Jump, Land, Fall, Die, Attack, Kick, Hit, Interact`. O resto repete.
- **30 fps.** `Walk` e `Run` são ciclos fechados (último quadro retorna ao primeiro).
- `RangeOfMotion` é **só de teste** (juntas até o limite): não entregue como clip de jogo.

## 2. O que esperar no humanoide

`Idle`: respiração, troca de peso e cotovelos dobrados. `Walk`: 9 chaves por ciclo, joelho dobrando, pé compensando, contra-rotação da bacia. `Sit`: coxa 88° para frente e raiz desce/recua. `Land`: agacha e levanta os braços.

Se o modelo nasceu em T/A-pose, os clips partem de **pose neutra** (braços para baixo); a pose de repouso do arquivo continua em T.

## 3. Revisão antes de exportar

1. `Idle` e `Walk` de lado (`yaw=90`) e 3/4 (`yaw=35`): pés no chão, sem escorregar, joelhos para o lado certo.
2. `Cheer`, `Jump`, `Attack` de frente: ombro, capa e cabelo sem rasgar. Se rasgar, siga [3dengine-rigging](../3dengine-rigging/SKILL.md).
3. Peças rígidas (chapéu, escudo) acompanham o osso certo.
4. Informe ao usuário quais clips você conferiu e quais não.

## 4. Exportação seletiva e limites

Use `export_model(job_id, out, fmt="roblox"|"godot"|"fbx_lod"|"unreal"|"glb", clips=["Idle", "Walk", "Die"])` (ou `3de get <id> --clips Idle,Walk`) para levar só os clips que o jogo usa. O rig também mede contato/deslize dos pés (`foot_contact` em `inspect_rig`). Não há animação customizada por texto — para movimento próprio, exporte e anime na engine.

## Próximos passos (siga o link)

| Se... | Vá para |
|---|---|
| Ombro rasga ou capa puxa em algum clip | [3dengine-rigging](../3dengine-rigging/SKILL.md) |
| Aproximar junta específica em `clay` ou `weights` | [3dengine-workbench](../3dengine-workbench/SKILL.md) |
| Todos os clips aprovados → `export_model` | [3dengine](../../SKILL.md) |

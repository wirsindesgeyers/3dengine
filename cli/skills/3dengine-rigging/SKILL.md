---
name: 3dengine-rigging
description: Cria, julga e corrige o esqueleto (rig) de modelos 3D no 3dengine — arquétipos (humanoid R15, bird, quadruped, serpent), juntas 0..1, `rig_findings`, `guidance`, `regions`, pose T/A e teste em movimento. Use ao rigar ou quando ombro rasgar, formar tenda ou puxar capa/cabelo/escudo.
---

# Esqueleto no 3dengine

**Navegação:** ← Pré-requisito: [3dengine-retopo](../3dengine-retopo/SKILL.md) | → Próximo: [3dengine-animation](../3dengine-animation/SKILL.md) | 🔍 Câmera: [3dengine-workbench](../3dengine-workbench/SKILL.md) | ← Hub: [3dengine](../../SKILL.md)
*(MCP: `3dengine://skill/3dengine-retopo` · `3dengine-animation` · `3dengine-workbench` · `3dengine`)*

Ferramentas: `rig_model`, `inspect_rig`, `view_model` (MCP) ou `3de rig`, `3de rig-inspect`, `3de view` (CLI). Tudo é **grátis** (a IA de visão opcional em `rig_model` pode ser pulada com `ai_rig=False` ou substituída de graça por `guidance`).

## 1. Pré-requisitos

- **Só corpo inteiro, de pé, membros afastados do tronco.** T-pose é ideal; A-pose serve. Braço colado ao corpo vira uma peça só com o tronco e rasga o ombro ("tenda"). Se `body_pose.arms == "arms_down"`, avise e ofereça `create_model(pose="tpose")` (**paga**, pergunte antes).
- **Retopologia antes do rig:** se a malha triangulada tiver pinçamentos ou for para animação exigente, rode antes `retopo_model(target_faces=4000, symmetry=True)` — veja [3dengine-retopo](../3dengine-retopo/SKILL.md).
- Busto, sentado, enrolado ou cena: não faça rig (`rig=False`).

## 2. Arquétipos (`rig_type`, `auto` detecta)

| Tipo | Quando | Animações |
|---|---|---|
| `humanoid` | duas pernas, dois braços, cabeça | `Idle Walk Run StrafeLeft StrafeRight Carry Swim Jump Land Fall Die Crouch Sit Attack Kick Hit Block Interact Wave Cheer Point Dance Nod HeadShake LookAround RangeOfMotion` |
| `bird` | ave, galinha, duas patas e asas | `Idle Walk Run Jump Fall Crouch Attack Fly LookAround Cheer` |
| `quadruped` | quatro patas | `Idle Walk Run Jump Fall Crouch Attack LookAround` |
| `serpent` | sem patas: cobra, minhoca, enguia | `Idle Sidewinding Concertina Attack Hit Fall LookAround` |
| `floating` | fantasma, drone, orbe, lanterna flutuante (explícito) | `Idle Hover Sway Attack Hit Fall LookAround` |
| `winged_humanoid` | anjo, gárgula, demônio, herói alado (explícito) | Todos do `humanoid` + `Fly` |
| `arachnid` | aranha, escorpião, robô de 8 patas (explícito) | `Idle Walk Run Attack Hit Fall LookAround` |

Humanoide usa ossos **R15** (Roblox): `Root, LowerTorso, UpperTorso, Head, Left/Right + UpperArm/LowerArm/Hand, UpperLeg/LowerLeg/Foot`. Os outros arquétipos devolvem a lista real em `bones`.

## 3. Coordenadas (mesma grade `0..1` em tudo)

- `u`: `0` = **direita do modelo** (−X) … `1` = **esquerda** (+X). Na vista de frente, o lado esquerdo da imagem é a direita do personagem.
- `v`: `0` = topo … `1` = base.
- `uy` (opcional, lateral): `0` = frente … `1` = costas.

Juntas do humanoide em `guidance`: `hips, waist, neck, head_top, shoulderL/R, elbowL/R, wristL/R, handL/R, hipL/R, kneeL/R, ankleL/R, toeL/R`. Bird: `pelvis, chest, neck, head_base, head_top, tail, hipL/R, ankleL/R, wing_hL/R, wing_tL/R`. Quadruped: `pelvis, chest, neck, head_base, head_top, tail_base, tail_tip`.

## 4. O ciclo de correção

1. `rig_model(job_id)` (ou `create_model(rig=True)`). Leia `rig_findings`, `rig_quality` (`stretch_max`, `torn_pct`, `bleed_pct`, `ok`), `body_pose` e `warnings`.
2. `inspect_rig(job_id)`: **olhe** a folha ortográfica 3 vistas **reais** (`FRONT (u, v) | SIDE (uy, v) | BACK (1-u, v)`), para checar frente, profundidade e costas de uma vez só.
3. `view_model(job_id, preset="clip", clip="Cheer", frames=6)` e `Walk` (detalhes em [3dengine-workbench](../3dengine-workbench/SKILL.md)). Use `shading="clay"` e `preset="weights", bone="LeftUpperArm"` para achar puxões.
4. Corrija do mais leve ao mais pesado:

| Sintoma | Ação |
|---|---|
| Junta no lugar errado (escudo tomado por braço, pé fora do chão) | `rig_model(job_id, guidance={"joints": {"elbowL": {"u": .8, "v": .4}}})` (grátis; `guidance={}` limpa) |
| Tipo errado / criatura bizarra | `rig_model(job_id, rig_type="quadruped")` ou `guidance={"rig_type": ...}` |
| Capa, cabelo, chapéu, escudo seguindo o braço | `regions=[{"box": [x0,y0,x1,y1], "follow": "not_arms"}]` (`torso`, `not_arms`, `not_legs`, ou nome de osso) |
| Ombro ainda rasga | `arm_lift="low"` |
| Pedaços soltos viram parte do corpo | `clean_model` antes do rig |
| Braço colado ao corpo | refaça em T-pose (`pose="tpose"`, **paga**) |

5. Compare de novo com a **mesma câmera** (`inspect_rig` + `view_model`) e conte honestamente o que melhorou e o que restou.

## 5. Exemplo prático de `guidance` multivista (grátis)

Depois de olhar a folha 3 vistas de `inspect_rig(job_id)`:
- Se o cotovelo esquerdo aparece fora do braço na vista **`FRONT`** (`u=0.78, v=0.39`) e adiantado demais na vista **`SIDE`** (`uy=0.22` quando o braço real está em `uy=0.50`):
```json
{
  "joints": {
    "elbowL": { "u": 0.78, "v": 0.39, "uy": 0.50 }
  }
}
```
Envie apenas as juntas a mover em `rig_model(job_id, guidance=...)`. Depois rode `inspect_rig(job_id)` de novo e compare os 3 painéis.

## 6. O que o rig já faz sozinho

Pesos por calor de voxel + separação de braços, peças soltas rígidas, mistura do ombro e suavização de costuras. Em modelos T/A-pose, as animações partem de pose neutra (braços para baixo). A auto-tentativa mantém seu `guidance`.

## Próximos passos (siga o link)

| Se... | Vá para |
|---|---|
| Esqueleto aprovado → conferir ciclos e loops | [3dengine-animation](../3dengine-animation/SKILL.md) |
| Inspecionar pesos ou ombro em argila | [3dengine-workbench](../3dengine-workbench/SKILL.md) |
| Malha triangulada causando vínculo ruim | [3dengine-retopo](../3dengine-retopo/SKILL.md) |
| Exportar (Roblox R15 / Godot / Unity / Unreal) | [3dengine](../../SKILL.md) |

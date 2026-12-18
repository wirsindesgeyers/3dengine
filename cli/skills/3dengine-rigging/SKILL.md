---
name: 3dengine-rigging
description: Cria, julga e corrige o esqueleto (rig) de modelos 3D no 3dengine, com tudo que o agente precisa saber - arquétipos, nomes de ossos e juntas, coordenadas 0..1, `rig_findings`, `guidance`, regiões, pose e como ver o resultado em movimento. Use quando um modelo ganhar esqueleto, o ombro rasgar ou formar "tenda", a capa/cabelo/escudo for puxado por um membro, uma criatura bizarra não for reconhecida, ou o usuário pedir para arrumar o rig ou as animações.
---

# Esqueleto no 3dengine

Ferramentas: `rig_model`, `inspect_rig`, `view_model` (MCP `3dengine`) ou `3de rig`, `3de rig-inspect`, `3de view` (CLI). Tudo aqui é **grátis** (a única parte paga é a IA de visão opcional, que `rig_model` liga por padrão: passe `ai_rig=False`, ou use `guidance`, que a substitui de graça).

## 1. O que entra no rig

- Só **corpo inteiro, de pé, membros afastados do tronco**. T-pose é o melhor, A-pose serve. Braço colado ao corpo vira uma peça só com ele e o ombro rasga ao levantar (a "tenda"). Veja `body_pose` no resultado: `t_pose`, `a_pose`, `arms_down`, `arms_up`, `unknown`. `arms_down`: avise o usuário e ofereça `create_model(pose="tpose")` (**paga**: redesenha em T-pose; pergunte).
- Bust, sentado, enrolado ou cena: não faça rig (`rig=False`).

## 2. Arquétipos (`rig_type`, `auto` detecta)

| Tipo | Quando | Animações |
|---|---|---|
| `humanoid` | duas pernas, dois braços, cabeça | Idle Walk Run Jump Land Fall Crouch Sit Attack Kick Hit Wave Cheer Point Dance Nod HeadShake LookAround RangeOfMotion |
| `bird` | ave, galinha, duas patas e asas | Idle Walk Run Jump Fall Crouch Attack Fly LookAround Cheer |
| `quadruped` | quatro patas | Idle Walk Run Jump Fall Crouch Attack LookAround |
| `serpent` | sem patas: cobra, minhoca, enguia | Idle Sidewinding Concertina Attack Hit Fall LookAround |

Se a detecção errar o tipo: `rig_model(job_id, rig_type="quadruped")`. O humanoide usa os ossos **R15** (Roblox): Root, LowerTorso, UpperTorso, Head, Left/Right + UpperArm/LowerArm/Hand, UpperLeg/LowerLeg/Foot. Os outros tipos têm nomes próprios; `view_model` devolve a lista real em `bones`.

## 3. Coordenadas (a mesma grade em tudo)

Mapa do corpo normalizado `0..1` (as imagens do `inspect_rig` têm grade):
- `u`: 0 = **direita do modelo** (−X) … 1 = **esquerda** do modelo (+X). Na vista de frente, o lado esquerdo da imagem é a direita do personagem.
- `v`: 0 = topo … 1 = base.
- `uy` (opcional, vista lateral): 0 = frente … 1 = costas.

Juntas do humanoide em `guidance`: `hips, waist, neck, head_top, shoulderL/R, elbowL/R, wristL/R, handL/R, hipL/R, kneeL/R, ankleL/R, toeL/R`. Bird: `pelvis, chest, neck, head_base, head_top, tail, hipL/R, ankleL/R, wing_hL/R, wing_tL/R`. Quadruped: `pelvis, chest, neck, head_base, head_top, tail_base, tail_tip`.

## 4. O ciclo do agente

1. `rig_model(job_id)` (ou `create_model(rig=True)`). Leia `rig_findings` (cada achado traz `severity`, `what`, `fix`), `rig_quality` (`stretch_max` = maior esticada de aresta nas poses; `torn_pct`, `bleed_pct`; `ok`), `body_pose` e `warnings`.
2. `inspect_rig(job_id)`: **olhe** o esqueleto desenhado. Os achados são só o que um programa vê.
3. `view_model(job_id, preset="clip", clip="Cheer", frames=6)` e `clip="Walk"`: o defeito de rig aparece **em movimento**. Aproxime com `box` e use `shading="clay"` para ver a malha sem a textura. `preset="weights", bone="LeftUpperArm"` mostra de onde o osso puxa: vermelho no peito, na cabeça ou na capa é o puxão errado.
4. Corrija o que viu, do mais leve ao mais pesado:

| Sintoma | Ação |
|---|---|
| Junta no lugar errado (escudo tomado por braço, pé fora do chão, ombro alto demais) | `rig_model(job_id, guidance={"joints": {"elbowL": {"u": .8, "v": .4}}})`: só as juntas a mover; é gravado para os próximos rigs; `guidance={}` limpa |
| Tipo errado / criatura bizarra | `guidance={"rig_type": "quadruped"}` ou `rig_type=` |
| Capa, cabelo, chapéu, escudo seguindo o braço | `regions=[{"box": [x0,y0,x1,y1], "follow": "not_arms"}]` (`box` da grade 0..1) |
| Ombro ainda rasga | `arm_lift="low"` (levanta menos o braço nas poses) |
| Pedaços soltos viram parte do corpo | `clean_model` antes do rig |
| Braço colado ao corpo | refaça o modelo em T-pose (`pose="tpose"`, paga) |

`follow` aceita: `torso`, `not_arms`, `not_legs` ou o nome de um osso (`Head`, `UpperTorso`, `LeftUpperArm`…). `rig_model` refaz o rig com o código atual e tenta de novo sozinho com braço mais baixo se a qualidade não passar; o `guidance` não é descartado nessa nova tentativa.
5. Compare de novo (`inspect_rig` + `view_model` com a mesma câmera) e **diga ao usuário** o que mudou e o que continua ruim.

## 5. O que o rig já faz por você

Pesos por calor de voxel + limpezas (separação de braços, peças soltas rígidas, mistura do ombro, suavização das costuras). Para modelos em T/A-pose as animações partem de uma pose neutra (braços para baixo), então Idle/Walk ficam naturais mesmo que o modelo tenha nascido de braços abertos. Peças soltas (chapéu, escudo, espada) ficam rígidas no osso dominante.

Limites honestos: personagem com membros fundidos, mais de dois braços, ou criatura sem arquétipo próximo ainda pode precisar de `guidance`; `stretch_max` alto com `torn_pct` baixo costuma ser uma aresta fina esticada (olhe antes de se preocupar).

## 6. Entrega

Antes de `export_model`, confirme com `view_model` (Walk e Idle) e diga o resultado. Roblox usa R15; Godot/Unity/Unreal exportam esqueleto humanoide próprio.

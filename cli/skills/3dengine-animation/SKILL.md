---
name: 3dengine-animation
description: Animações geradas pelo 3dengine para personagens com esqueleto - quais clips existem em cada arquétipo, loop ou uma vez só, como revisar o movimento quadro a quadro e o que fazer quando uma animação fica estranha. Use ao entregar um personagem animado, escolher clips para Roblox/Godot/Unity, ou quando o usuário reclamar do andar, do pulo ou da pose.
---

# Animações do 3dengine

O rig gera os clips junto com o esqueleto (a menos que `animations=False`): não é preciso pedir. Para ver o que saiu, **olhe**: `view_model(job_id, preset="clip", clip="Walk", frames=8, yaw=35)`.

## Clips por arquétipo

- **humanoid**: `Idle, Walk, Run, Jump, Land, Fall, Crouch, Sit, Attack, Kick, Hit, Wave, Cheer, Point, Dance, Nod, HeadShake, LookAround, RangeOfMotion`
- **bird**: `Idle, Walk, Run, Jump, Fall, Crouch, Attack, Fly, LookAround, Cheer`
- **quadruped**: `Idle, Walk, Run, Jump, Fall, Crouch, Attack, LookAround`
- **serpent**: `Idle, Sidewinding, Concertina, Attack, Hit, Fall, LookAround`

O resultado do rig traz `clips: [{name, group, loop, frames}]` com `group` ∈ `move | action | gesture | test`.
- **Uma vez só** (sem loop): `Jump, Land, Fall, Attack, Kick, Hit`. O resto repete.
- Taxa: 30 quadros por segundo. `Walk` e `Run` são ciclos que fecham (o último quadro volta ao primeiro).
- `RangeOfMotion` é de teste (cada junta até o limite): serve para provar o peso, não para o jogo. Não entregue como animação de uso.

## Como o humanoide se move (o que esperar)

Idle: respiração, leve troca de peso e cotovelos dobrados. Walk: nove chaves por ciclo, joelho dobrando na passada, pé compensando, cotovelos dobrando para a frente, contra-rotação da bacia e subida e descida do centro. Sit: coxa 88° para a frente e a raiz desce e recua. Land: agacha e levanta os braços.

Se o modelo nasceu de braços abertos (T/A-pose), os clips partem de uma **pose neutra** com os braços para baixo: o repouso do arquivo continua em T, a animação é que parte de baixo.

## Revisão antes de entregar

1. `Idle` e `Walk` de lado (`yaw=90`) e de 3/4: pés tocando o chão, sem escorregar, joelhos para o lado certo.
2. `Cheer`, `Jump`, `Attack` de frente: ombro, capa e cabelo sem rasgar. Se rasgar, volte para a skill `3dengine-rigging`.
3. Peças rígidas (chapéu, escudo) acompanham o osso certo.
4. Diga ao usuário quais clips você conferiu e quais não.

## Limites

Não há seleção de clips (`clips=[...]`) nem animação personalizada por texto; para movimento próprio, exporte e anime na engine. Aves, quadrúpedes e serpentes foram conferidos menos que o humanoide: olhe com mais cuidado.

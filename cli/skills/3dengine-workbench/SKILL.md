---
name: 3dengine-workbench
description: Como o agente enxerga e testa um modelo 3D no 3dengine sem abrir o app - câmera livre, quadros de animação, pose de ossos, argila, mapa de pesos e esqueleto por dentro (`view_model`, `inspect_model`, `inspect_rig`, `compare_models`). Use antes de entregar qualquer modelo, ao investigar um defeito (textura, forma, rig) ou ao comparar versões e motores.
---

# O ateliê do agente

O agente trabalha **dentro** da plataforma: gera, olha, corrige, olha de novo. Nenhum passo exige o usuário abrir o app (ele vê tudo ao vivo na biblioteca, se quiser).

## Ferramentas de olhar (todas grátis, só leitura)

| Ferramenta | O que mostra |
|---|---|
| `inspect_model(job_id)` | 4 vistas fixas, close do rosto, imagem base, mapa do corpo e poses de teste, mais métricas |
| `view_model(job_id, ...)` | **a câmera livre**: qualquer ângulo, quadro de animação, pose de ossos, sombreados |
| `inspect_rig(job_id)` | o esqueleto sobre o modelo com grade 0..1 + achados automáticos |
| `compare_models(job_ids)` | uma linha de vistas por modelo (versões, sementes, motores) |

`view_model` (Blender, 5–20 s, com cache) — argumentos:
- `preset`: `turntable` (padrão, 4 ângulos), `turntable8`, `front_back`, `clip`, `weights`; ou `views=[...]` com até 16 câmeras.
- câmera: `yaw` (0 frente, 90 lado direito do modelo, 180 costas), `elev`, `zoom`, `box=[u0,v0,u1,v1]` (recorte 0..1 da caixa do modelo: `u` da direita para a esquerda do personagem, `v` de cima para baixo).
- tempo: `clip` + `frame` (número do quadro da animação) ou `preset="clip"` com `frames` quadros de um ciclo.
- pose: `pose={"LeftUpperArm":[0,0,80]}` (graus por osso, somados à animação).
- `shading`: `textured` (cor da textura, sem luz), `clay` (argila: forma pura), `weights` + `bone` (mapa de calor dos pesos, azul 0 → vermelho 1), `skeleton` (ossos dentro de um corpo fantasma).
- A resposta lista `bones` (nome, pai, posição 0..1) e `clips` (nome e quadros).

## Receitas

**Antes de entregar qualquer modelo.** `inspect_model`, compare **cada vista** com a imagem base (lado e costas são inventados), conte com franqueza o que está errado.

**Costas e lados ruins (cor borrada, desbotada, sem o detalhe da imagem).** `view_model(preset="front_back")` e `turntable8`. O que a imagem não mostra é inventado: o motor Hunyuan preenche o que não viu com uma média borrada das cores vistas; o Pixal3D gera esses lados de verdade. Para personagem, tente `engine="pixal3d"`; para o que precisa ficar no Hunyuan, `retexture_model(ai_back=True)` (paga) ou mande `views=` com as costas.

**Forma suspeita (inchaço, buraco, parte inventada).** `view_model(shading="clay", preset="turntable8")`: sem textura, a forma aparece como é. Parte que nunca existiu: `regenerate_model(count=3, rig=False)`.

**Rig em movimento.** `view_model(preset="clip", clip="Walk", frames=8, yaw=35)`, depois `Cheer`, `Jump`. Ombro: `box` no ombro + `shading="clay"` + `clip="Cheer", frame=14`. Origem do puxão: `preset="weights", bone="LeftUpperArm"`. Detalhes em `3dengine-rigging`.

**Testar uma junta sem refazer nada.** `pose={"RightUpperArm":[0,0,-90],"RightLowerArm":[0,60,0]}` em cima do repouso ou de um quadro de animação.

**Comparar antes e depois de um conserto.** Use a **mesma** câmera nas duas chamadas (mesmos `views`), ou `compare_models`.

## Regras

- Olhe a imagem de verdade. `rig_findings` e métricas só dizem o que um programa vê.
- Imagem demais custa contexto: `size` menor (192–256) e poucas câmeras bastam para triagem; aproxime só onde há dúvida.
- Nomes de osso e de animação vêm de `bones` e `clips`; não os invente.
- Erro 422 do `view_model` diz o que está errado (osso ou animação desconhecidos): corrija o nome e repita.
- Não há captura da interface web: o 3D que o usuário vê no app é o mesmo `.glb` que estas câmeras renderizam.

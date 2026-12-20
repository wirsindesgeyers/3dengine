---
name: 3dengine-workbench
description: Como o agente enxerga e testa um modelo 3D no 3dengine sem abrir o app — câmera livre (`view_model`), `inspect_model`, `inspect_rig`, `compare_models`, argila (`clay`), mapa de pesos e diagnóstico de ORM/PBR/retopo. Use antes de entregar qualquer modelo ou ao investigar defeitos.
---

# O ateliê do agente (`view_model` & QA)

**Navegação:** ← Hub: [3dengine](../../SKILL.md) | [texture](../3dengine-texture/SKILL.md) | [retopo](../3dengine-retopo/SKILL.md) | [rigging](../3dengine-rigging/SKILL.md) | [animation](../3dengine-animation/SKILL.md)
*(MCP: `3dengine://skill/3dengine` · `3dengine-texture` · `3dengine-retopo` · `3dengine-rigging` · `3dengine-animation`)*

O agente trabalha **dentro** da plataforma: gera, olha, corrige e olha de novo. Nenhum passo exige abrir a interface web.

## 1. Ferramentas de olhar (todas grátis, só leitura)

| Ferramenta | O que mostra |
|---|---|
| `inspect_model(job_id)` | 4 vistas fixas, close do rosto (personagem/criatura), imagem base, mapa do corpo, poses e métricas (`pbr`, `retopo`, `rig_findings`) |
| `view_model(job_id, ...)` | **Câmera livre**: qualquer ângulo, quadro de animação, pose de ossos e sombreados (Blender, 5–20 s, com cache) |
| `inspect_rig(job_id)` | Esqueleto sobre o modelo com grade `0..1` + achados automáticos |
| `compare_models(job_ids)` | Uma linha de 4 vistas por modelo (sementes, versões, motores) |

Argumentos úteis de `view_model`:
- `preset`: `turntable` (4 ângulos), `turntable8`, `front_back`, `clip`, `weights`; ou `views=[...]` (até 16 câmeras).
- Câmera: `yaw` (0 frente, 90 direita do modelo, 180 costas), `elev`, `zoom`, `box=[u0,v0,u1,v1]` (grade `0..1` igual à do `inspect_rig`).
- Tempo/pose: `clip` + `frame` (ou `preset="clip"` + `frames`), `pose={"LeftUpperArm":[0,0,80]}`.
- `shading`: `textured` (sem luz, mostra a cor real), `clay` (argila: forma pura), `weights` + `bone` (azul 0 → vermelho 1), `skeleton` (ossos dentro de corpo fantasma).
- Use `size` menor (192–256) na triagem; aproxime só onde há dúvida.

## 2. Receitas rápidas

**Checklist padrão antes de entregar.** `inspect_model(job_id)`. Confira `pbr` (`ao_mean`, `metallic_mean`, `roughness_mean`, `vram_peak_mb`), `retopo` (`quad_pct`, `non_manifold_edges`) e compare **frente, lado e costas** com a imagem base.

**Costas, brilho ou costuras.** `view_model(preset="front_back")` e `preset="turntable8"`. Com o pipeline híbrido PBR (`Hunyuan3D-2 + TRELLIS.2-4B`), costas já saem completas; se faltar um detalhe específico, use folha `turnaround=` (grátis) ou veja [3dengine-texture](../3dengine-texture/SKILL.md).

**Forma suspeita (inchaço, buraco, peça inventada).** `view_model(shading="clay", preset="turntable8")`. Se a argila confirmar defeito de semente: `regenerate_model(count=3, rig=False)` → `compare_models`.

**Topologia pós-retopo.** `view_model(shading="clay", preset="turntable")` comparando com a mesma câmera antes do `retopo_model` — confirme silhueta e `ao_mean` em [3dengine-retopo](../3dengine-retopo/SKILL.md).

**Rig em movimento.** `view_model(preset="clip", clip="Walk", frames=8, yaw=35)`, depois `Cheer` e `Jump`. Ombro: `box` + `shading="clay"` + `clip="Cheer", frame=14`. Origem do puxão: `preset="weights", bone="LeftUpperArm"`.

## 3. Regras e roteamento

- Olhe as imagens de verdade — métricas não enxergam olhos tortos ou acessórios errados.
- Nomes de osso e animação vêm de `bones` e `clips` (erro 422 indica nome inválido).
- Ao comparar antes/depois, mantenha a **mesma câmera** (`views`).

| O que você encontrou | Vá para |
|---|---|
| Textura, costas, `metallic_mean` alto ou `turnaround` | [3dengine-texture](../3dengine-texture/SKILL.md) |
| Topologia triangulada densa ou conferência pós-retopo | [3dengine-retopo](../3dengine-retopo/SKILL.md) |
| Junta deslocada, ombro rasgando, capa puxada | [3dengine-rigging](../3dengine-rigging/SKILL.md) |
| Pés escorregando, ciclo ou escolha de clips | [3dengine-animation](../3dengine-animation/SKILL.md) |
| Tudo aprovado → exportar | [3dengine](../../SKILL.md) |

---
name: 3dengine-retopo
description: Retopologia quad limpa no 3dengine via Blender QuadriFlow (ou Instant Meshes opcional) com re-assamento automático de baseColor, metallicRoughness (preservando AO no canal R do ORM) e normal. Use antes de rigar personagens que deformam mal, ao preparar assets para Blender/DCC ou para reduzir/organizar faces em quads.
---

# Retopologia Quad (`retopo_model`)

**Navegação:** ← Anterior: [3dengine-texture](../3dengine-texture/SKILL.md) | → Próximo: [3dengine-rigging](../3dengine-rigging/SKILL.md) | 🔍 Câmera: [3dengine-workbench](../3dengine-workbench/SKILL.md) | ← Hub: [3dengine](../../SKILL.md)
*(MCP: `3dengine://skill/3dengine-texture` · `3dengine-rigging` · `3dengine-workbench` · `3dengine`)*

## 1. Quando rodar (e a regra de ouro)

**Regra de ouro: rode `retopo_model` ANTES de `rig_model`.** A malha que sai do Hunyuan3D-2 é triangulada e densa; converter para quads organizados melhora a deformação nos ombros/joelhos e facilita edição no Blender/Maya/Roblox.

Use `retopo_model` quando:
- o usuário pedir malha quad limpa / editável / pronta para DCC;
- um personagem vai ganhar esqueleto e a topologia triangulada causa vincos ou pinçamentos;
- você quer um asset leve com fluxo de arestas regular e mapas PBR re-assados.

Não precisa rodar quando:
- o modelo já é `geometrico` plano (arestas retas puras podem perder dureza);
- o usuário só pediu uma visualização rápida de forma.

## 2. Orçamento de faces (`target_faces`)

| Caso | `target_faces` | `symmetry` | `preserve_sharp` |
|---|---|---|---|
| Prop simples (Roblox / mobile) | `1500`–`2500` | `true` se simétrico | `true` |
| Prop padrão / personagem de jogo | `3500`–`4500` (`4000` padrão) | `true` em personagem | `true` (`false` p/ orgânico liso) |
| Asset herói / close-up | `6000`–`8000` | conforme o objeto | `true` |

## 3. Como funciona por dentro

O worker `retopo_blender` (Blender 4.5 LTS, ~4–6 s, **grátis**):
1. Limpa vértices duplicados, normais customizadas e orienta faces (`normals_make_consistent`).
2. Roda **QuadriFlow** (`engine="auto"|"quadriflow"`) ou **Instant Meshes** (opcional, se instalado). Se a malha tiver pinçamentos não orientáveis, cai automaticamente para **`decimate_quads`**.
3. Re-assa `baseColor`, `metallicRoughness` e `normal` via Cycles **preservando o canal `R` (AO)** no **ORM** (`R=AO`, `G=Roughness`, `B=Metallic`).

## 4. Como verificar o resultado

Leia o bloco `retopo` retornado por `retopo_model` / `inspect_model`:
- `quad_pct`: ideal `95%–100%` (comum atingir `100%` no QuadriFlow).
- `non_manifold_edges`: ideal `0`.
- `ao_mean`: deve continuar próximo ao do modelo PBR original (prova que o canal `R` do ORM foi preservado).
- Compare visualmente em [3dengine-workbench](../3dengine-workbench/SKILL.md) com `shading="clay"` (silhueta e vincos) e `textured` (nitidez do re-bake).

CLI equivalente:
```text
3de retopo <job_id> --faces 4000 [--symmetry] [--texture-size 2048] --wait
```

## Próximos passos (siga o link)

| Se... | Vá para |
|---|---|
| Malha quad pronta em personagem/criatura | [3dengine-rigging](../3dengine-rigging/SKILL.md) |
| Checar silhueta ou nitidez do re-bake | [3dengine-workbench](../3dengine-workbench/SKILL.md) |
| Voltar para ajustar textura ou `turnaround` | [3dengine-texture](../3dengine-texture/SKILL.md) |
| Exportar ou voltar ao roteador | [3dengine](../../SKILL.md) |

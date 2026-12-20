---
name: 3dengine-texture
description: Pipeline de cor e PBR do 3dengine — híbrido unificado Hunyuan3D-2 + TRELLIS.2-4B INT8 PBR (ORM com AO em GPU, OKLab 3 bandas, feathering), turnaround gratuito, modo geometrico e quando usar Pixal3D manualmente. Use quando avaliar fidelidade de cor, costas, brilho metálico ou costuras.
---

# Cor, Textura e PBR 3D

**Navegação:** ← Hub: [3dengine](../../SKILL.md) | 🔍 Inspeção: [3dengine-workbench](../3dengine-workbench/SKILL.md) | → Próximo: [3dengine-retopo](../3dengine-retopo/SKILL.md)
*(MCP: `3dengine://skill/3dengine` · `3dengine-workbench` · `3dengine-retopo`)*

## 1. Como funciona o motor híbrido padrão (`auto`)

Quando `get_status().pbr.available` é `true`, `engine="auto"` (deixe sem passar) executa **Hunyuan3D-2 + TRELLIS.2-4B INT8 PBR**:

1. **Forma:** Hunyuan3D-2mini gera geometria reta, sem ruído em caixas/bordas.
2. **Volume PBR 360°:** `workers/texture_pbr` (pesos ~4,2 GB MIT, INT8 ~1,4 GB na GPU, pico 5,5–6,3 GB VRAM em ~28–43 s) gera `baseColor`, `metallic` e `roughness` em **todos os lados**.
3. **Finalização inline (`finish.py`):** projeta a foto frontal em alta nitidez com casamento de cor **OKLab em 3 bandas** + **feathering** nas costuras (`seam jump` -64% vs Pixal3D) e assa **Ambient Occlusion (AO)** em GPU (28 vistas Fibonacci, ~0,2–0,85 s) no canal **`R`** do `metallic_roughness.png` (**ORM**: `R=AO`, `G=Roughness`, `B=Metallic`).

Em GPUs de 8 GB VRAM, o teto automático é `AUTO_MAX_TOKENS_8GB = 11_500`, reduzindo a grade de voxel (`1024 → 896 → 768 → 640 → 512`) antes de estourar para memória compartilhada.

## 2. Árvore de decisão (qual caminho usar)

| Situação | O que passar | Custo |
|---|---|---|
| Foto única (personagem, criatura, prop orgânico ou geral) | `create_model(image=...)` (`engine` sem passar = `auto`) | grátis |
| Você tem (ou gerou externamente) uma folha **4 vistas** | `create_model(image=..., turnaround=sheet.png)` — projeta direita/costas/esquerda sobre o volume PBR | grátis |
| Várias fotos reais do mesmo objeto | `create_model(views={"front": f, "right": r, "back": b, "left": l})` | grátis |
| Caixa, fliperama, placa, embalagem com **texto/painéis nítidos** | `visual="geometrico"` (`reference_images` + `prompt`) | **IA paga** |
| Precisa de **geometria 3D esculpida atrás** (ex.: alça de escudo) | `engine="pixal3d"` (override manual, 3–8 min) | grátis (local) |
| Sem pesos PBR instalados (`pbr.available: false`) | Fallback automático p/ legado `texture_hy3d` ou `pixal3d` | grátis |

> **Atenção:** no motor legado `texture_hy3d` (sem PBR), lados não vistos viram média borrada quando `texture_seen < 0,58`. Avise o usuário para baixar `trellis2_shape_enc` + `trellis2_tex` (4,2 GB MIT, pacote `standard`).

## 3. Checklist de diagnóstico (leia `inspect_model.pbr`)

1. **Costas e laterais:** rode `view_model(job_id, preset="turntable8")` e compare com a frente (verifique se alças, capas e faixas continuam coerentes).
2. **Separe forma de cor:** rode `view_model(job_id, shading="clay", preset="turntable8")`. Se o defeito aparece na argila, é forma → [3dengine-workbench](../3dengine-workbench/SKILL.md).
3. **Verifique o ORM/PBR em `pbr`:**
   - `ao_mean`: normal entre ~`0.85` e `0.95` (sombreamento sutil nas cavidades).
   - `metallic_mean`: **ponto de atenção!** Criaturas orgânicas escuras/úmidas podem sair com `metallic_mean` alto (~`0.7–0.8`), deixando brilho plástico/metálico demais. Use `metallic_max=0.2`–`0.3` na criação (ex.: `create_model(..., metallic_max=0.25)` ou `3de create ... --metallic-max 0.25`) — não afeta armaduras/robôs quando omitido.
   - `vram_peak_mb` e `total_s`: confirmam execução dentro dos 8 GB sem lentidão de spillover.
4. **Sem `turnaround` e as costas perderam um detalhe específico:** ofereça `turnaround` (grátis se o usuário tiver a folha) ou `retexture_model(ai_back=True)` (**paga**, pergunte antes).

## 4. Estilos retrô

- `visual="psx"|"pixel"|"lowpoly"` na criação, ou `stylize_model(job_id, preset="psx"|"pixel"|"lowres"|"none")` depois — **sem refazer malha nem rig**.
- `reprocess_model` preserva o atlas atual (não repinta).

## Próximos passos (siga o link)

| Se... | Vá para |
|---|---|
| Textura aprovada e precisa de malha quad limpa (edição/rig) | [3dengine-retopo](../3dengine-retopo/SKILL.md) |
| Suspeita de defeito de forma ou costura sutil | [3dengine-workbench](../3dengine-workbench/SKILL.md) |
| Personagem pronto para ganhar esqueleto | [3dengine-rigging](../3dengine-rigging/SKILL.md) |
| Voltar ao roteador principal | [3dengine](../../SKILL.md) |

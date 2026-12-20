---
name: 3dengine-texture
description: Qualidade de cor e textura nos modelos do 3dengine - por que costas e lados saem borrados num motor e nítidos no outro, como escolher engine, quando usar `ai_back`, `retexture_model` e `views`. Use quando o usuário reclamar de textura borrada, suja, desbotada, de costura visível ou de lado/costas sem detalhe.
---

# Cor e textura

## Por que costas e lados variam

A imagem do usuário só mostra a frente. O resto é inventado, e cada motor inventa de um jeito:

- **Pixal3D** (padrão para personagem e criatura quando instalado): gera a forma e as cores de **todos os lados** junto; a frente é repintada com a imagem do usuário. Costas, capa, laterais e costura saem coerentes com o personagem.
- **Hunyuan (motor padrão antigo)**: gera 6 vistas condicionadas na imagem e assa na textura (`bake_multiview` com pesos equilibrados `(1.0, 0.75, 0.85, 0.75, 0.5, 0.35)`, `bake_exp=2` e erosão reduzida); o que o modelo de difusão inventa nas costas/laterais de props detalhados costuma sair chapado/desaturado, e lacunas viram média das cores vizinhas. É limite do `Hunyuan3D-Paint v2.0 turbo` (desligar o `delight` não resolve; nem aumentar para 10–12 vistas).

Decisão prática:
| Caso | Motor |
|---|---|
| Personagem, criatura, qualquer coisa com costas diferentes da frente | `engine` sem passar (auto) ou `pixal3d` |
| Objeto de formato irregular e volumoso (lenha, bico de bomba, rocha, planta) | `pixal3d` (testado: costas e lados limpos; o padrão borra) |
| Caixa, peça fina e reta, objeto chapado, embalagem, texto, transparência (fita VHS, videocassete, bomba alta) | `hunyuan` (testado: o Pixal3D saiu torto, grosso ou com ruído) |
| Hunyuan é obrigatório e lados/costas importam | `views={"front":..., "back":...}` (grátis, com as fotos) ou `retexture_model(ai_back=True)` (**paga**, 1 chamada gera folha turnaround 4 vistas: frente/direita/costas/esquerda com blend suave em 360°; pergunte antes) |

## Como diagnosticar

1. `view_model(job_id, preset="turntable8")` e compare as costas com o que a imagem sugere (cor da capa, mochila, cabelo atrás).
2. `view_model(shading="clay", preset="turntable8")` para separar problema de **forma** de problema de **cor**.
3. Em job do Hunyuan, leia `metrics.texture_seen` (fração do atlas vista por alguma câmera): abaixo de ~0,58 as costas serão em boa parte média borrada e o Pixal3D costuma ganhar (medido em lenha 0,44 e bico 0,55; com 0,6 ou mais o padrão ganhou). O resultado traz `engine_advice` quando vale tentar: rode `regenerate_model(engine="pixal3d")` e compare com `compare_models`. Pixal3D não instalado: `get_status().pixal3d.install` diz o que baixar; conte ao usuário.
4. Cor desbotada geral, mas costas boas: `retexture_model` (só motor padrão).

## Estilos

`visual` segue o desenho: `jogo` (padrão, 1K), `realista` (2K), `psx`/`pixel`/`lowpoly` só para visual retrô, `geometrico` para caixas e placas com texto (pinta lado a lado com IA, **paga**). `stylize_model(preset="psx"|"pixel"|"lowres"|"none")` aplica ou tira o estilo na textura pronta sem refazer malha nem esqueleto.

## Regras

- Texturas borradas e "sujas" de difusão desagradam: seja crítico, mostre ao usuário e proponha motor ou vistas, não pós-processamento cosmético.
- Qualquer chamada de imagem por IA é **paga**: pergunte antes.
- Reprocessar triângulos (`reprocess_model`) não refaz a cor; `regenerate_model` troca a semente (e a invenção).

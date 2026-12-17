# Pesquisa: Nano Banana 3 no pipeline do 3dengine

Pesquisado em 2026-12-09 (lançamento do modelo: 2026-12-08). Fontes no fim. Nada aqui foi
implementado: são hipóteses a validar com testes.

## O que o modelo entrega (`gemini-nano-banana-3`, API `v1beta`)

| Recurso | Como pedir | Observação |
|---|---|---|
| Alfa nativo | `response_format.background = "transparent"` (Interactions) ou `imageConfig.background` (generateContent) | com `transparent`, **toda** imagem devolvida é transparente, inclusive a camada de fundo |
| Camadas | prompt listando os elementos; devolve 3 a 6 PNGs RGBA do tamanho da tela | a camada 0 é o fundo preenchido; o fundo é regenerado inteiro |
| Segmentação de objeto | prompt + `background: transparent`; caixa vermelha numa 2ª imagem para desambiguar | preserva pelo, cabelo e vidro |
| Percepção densa | prompt com a codificação de cores; PNG sem perdas | segmentação de instâncias, profundidade métrica (m) e normais em espaço da câmera, alinhadas pixel a pixel |
| SVG em camadas | `image_config.task = "svg_layering"` | só API e Google Flow; um turno só |
| Máscara dura | imagens `base_image` + `mask` | só os pixels brancos mudam |
| Upscale | `image_config.task = "upscale"`, entrada só com imagens | 2K, 4K, 8K; 8K exige entrada 2K |
| Outros | até 14 referências, cor por hex, fonte por nome, pensamento `minimal`/`medium`/`high` | |

Custo (plano pago, por imagem): 1K US$ 0,034; 2K US$ 0,050; 4K US$ 0,113; 8K US$ 0,340.
Cada camada é cobrada como imagem. Não há plano grátis. Complexo pode passar de 300 s.

## Onde pode entrar no pipeline

1. **Normais e profundidade da imagem de entrada** (mais promissor). Hoje só medimos a silhueta
   (`front_iou`). Normais/profundidade previstas permitiriam pontuar cada semente do Pixal3D e escolher
   a melhor sem olho humano, e servir de base para relevo/mapa de normais.
2. **Recorte difícil** (pelo, cabelo, vidro, cena com vários objetos) como modo opcional; o recorte local
   continua o padrão (grátis).
3. **`ai_back` e `geometrico`**: trocar `gemini-2.5-flash-image` pelo Nano Banana 3 (alfa nativo, texto
   mais nítido, até 14 referências).
4. **Upscale da imagem de entrada** antes do 3D, para personagem pequeno ou borrado.
5. **Variações de cor** por hex (skins baratas).
6. **Camadas e SVG**: menos relevantes para 3D; camadas podem ajudar a separar capa/cabelo/objeto da mão
   (hoje feito com `regions` no rig); SVG só para placas e fliperama.

## Ressalvas

- Não há teste independente de normais e profundidade; só os exemplos do Google.
- Resenhas relatam camadas que não encaixam ao empilhar; a doc manda pedir posição e escala exatas.
- Fora da rota nativa, há relatos de xadrez falso no lugar da transparência; tratar `alpha < 16` como vazio.
- O que a imagem não mostra continua inventado: o modelo ajuda a medir e escolher, não a criar o que falta.
- `workers/_sdk/ai.py` só chama `generateContent` sem `imageConfig`; alfa, `task` e percepção densa pedem
  mudança ali.

## Fontes

- https://blog.google/innovation-and-ai/models-and-research/gemini-models/nano-banana-3/
- https://aistudio.google.com/docs/models/gemini-nano-banana-3
- https://aistudio.google.com/docs/image-generation
- https://dev.to/codingcatdev/nano-banana-3-in-practice-layer-decomposition-editable-svgs-hard-masks-and-8k-on-the-gemini-2o1k
- https://9to5google.com/2026/12/08/nano-banana-3-launch/
- https://latent.space/p/ainews-nano-banana-3-editability-is-all-you-need/
- https://renoise.ai/blog/nano-banana-3-review
- https://promptslove.com/blog/nano-banana-3-review/

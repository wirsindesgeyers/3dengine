# Pesquisa: modelos 3D melhores com modelos locais pequenos

**Data:** 2026-12-04 · **Escopo:** qualidade (e desempenho) do 3dengine como produto open source, por faixa de GPU.
**Complementa:** [PESQUISA_PIPELINE.md](PESQUISA_PIPELINE.md). Folha como textura, best-of-N por consenso,
refino por silhueta, 2mv e TripoSR já foram feitos ou descartados lá e não voltam aqui como novidade.

> **Nada neste documento foi medido nesta pesquisa.** Os únicos números "da casa" são os que já estavam
> no repositório. O resto vem de papers e repositórios de terceiros, em outras máquinas e outros conjuntos
> de teste. Cada ideia traz um experimento para confirmar ou matar antes de virar padrão.
>
> **Atualização 2026-12-04:** a ideia 2 foi implementada e medida (Fase B). **Não passou no portão** e não entrou
> no produto. Ver [Resultado medido](#resultado-medido-fase-b-2026-12-04).
> A Fase C (testes difíceis contra assets reais de jogos) também foi medida e corrigiu defeitos no produto:
> ver [Fase C](#fase-c-conjunto-difícil-contra-assets-reais-2026-12-04).

## Como ler as evidências

| Marca | Significado |
|---|---|
| 🟢 **Repo** | Medido neste repositório |
| 🔵 **Paper** | Número de paper lido na fonte |
| 🟡 **Autor/terceiro** | README de projeto, wrapper ou blog: não reproduzido por ninguém que eu tenha visto |
| ⚪ **Hipótese** | Raciocínio meu sobre o código; sem número |

---

## Resumo: o que sobreviveu

| # | Ideia | Ganho esperado | Esforço | VRAM mínima | Licença | Confiança |
|---|---|---|---|---|---|---|
| 1 | Pedir **vista 3/4** (não frontal) para objetos | Geometria muito melhor em props | horas | nada novo | ok | 🟢 alta |
| 2 | ~~Escolher a semente por **ajuste de profundidade**~~ ❌ medido: não generaliza (§2) | — | feito | 1,5 GB de pico | MIT | 🟢 medido |
| 3 | Usar a mesma profundidade para **corrigir relevo, câmera e normais** | Frente mais fiel | semana | ~0 | MIT | ⚪ média |
| 4 | **Textura PBR de verdade** em 6–8 GB (TRELLIS.2 sobre qualquer malha) | Metallic/roughness reais | 1–2 semanas | 6 GB | MIT + DINOv3 | 🟡 média-alta |
| 5 | **Segundo backend de forma** com licença aberta (TRELLIS.2 / TripoSG / Pixal3D) | Qualidade por categoria; sem restrição geográfica | 1–3 semanas | 6 GB | MIT + DINOv3 | 🟡 média |
| 6 | **Auto-crítica com freios** (métricas primeiro, VLM só em defeito grosso) | Menos resultado quebrado entregue | semana | 0 | ok | 🔵 média |
| 7 | **Imagem de referência local** e vistas novas por edição | Tira a dependência de nuvem | 1–2 semanas | 8 GB (quantizado) | Apache (klein 4B) | 🟡 média |
| 8 | **Refino geométrico** em 2º estágio (UltraShape) | Mais detalhe de superfície | 1–2 semanas | 12–16 GB | Apache declarado, derivado do Hunyuan | 🟡 média |
| 9 | **Higiene de LLM local** (VRAM, contexto, ordem do JSON) | Menos OOM e menos plano ruim | horas | — | ok | 🔵 média |
| 10 | **Desempenho:** worker quente em lote | Lotes bem mais rápidos | dias | — | ok | 🟢 média |
| 11 | Trilha **16 GB+**: UltraTex, SkinTokens, PartUV | Teto de qualidade | opcional | 7–16 GB | varia (ver §Licenças) | 🟡 baixa-média |

**Ordem que eu seguiria:** 1 → 2 → 9 → 4 → 3 → 6 → 5 → 7 → 8.

---

## 1. Pedir vista 3/4 para objetos (o ganho mais barato)

### Problema
O caminho orgânico pede **vista frontal reta** à IA de imagem:

- `workers/_sdk/ai.py`: `OBJECT_PROMPT_SUFFIX` ("straight front view facing the camera"; 3/4 só para coisas
  deitadas) e o system prompt de `image_prompt_for_3d` ("in a straight front view").
- `workers/ai_image/main.py` usa esse sufixo sempre que `geometric` está desligado.
- No modo com referências, o prompt ainda manda **não** copiar o ângulo da câmera da foto do usuário.

### Evidência 🟢
`ARCHITECTURE.md` §4.7, 7 props do Poly Haven, 2mini turbo:

| Entrada | Chamfer (↓) | F@1% (↑) | F@2,5% (↑) |
|---|---|---|---|
| frente pura | 4,96% | 30 | 57 |
| 3/4 de cima | **0,81%** | **82** | 95 |

Cerca de **6× menos erro** só trocando o ângulo. A própria conclusão lá é que "a frente pura achata o objeto".
O caminho geométrico já usa 3/4; o orgânico não.

### O que fazer
1. ~~Para `kind != character/creature` (e sem rig), trocar o sufixo por 3/4 pela frente-direita, ~20° de elevação.~~ ✅ (**Implementado** em `workers/_sdk/ai.py` via `PROP_PROMPT_SUFFIX` + `body_pose_hint`, usado por `workers/ai_image/main.py`.)
2. ~~Manter frontal em personagem com rig (a A-pose frontal é o que o rig espera) até medir.~~ ✅ (Mantido em `workers/_sdk/ai.py` / `workers/ai_image/main.py`.)
3. ~~Para **imagem enviada pelo usuário** que seja frontal pura: avisar na UI ("uma foto em 3/4 dá uma forma muito melhor") e, se houver IA de imagem, oferecer gerar a 3/4 (liga com a ideia 7).~~ ✅ (**Implementado** em `Composer.tsx` + `ChatPanel.tsx`: dica ao anexar 1 foto não-personagem/não-rig, botão toggle *"Gerar vista 3/4 por IA"* usando `guide=true`, e aviso em `Details.tsx` quando a câmera detectada é `0°, 0°`.)

### Armadilha encontrada no código ⚪
~~Em `workers/texture_hy3d/main.py` (`apply_reference`), o ajuste não rígido (`refine_flow`) só roda quando a câmera achada é `elev == 0 and azim == 0`, porque o guia vem da vista frontal do multiview.~~ ✅ **Corrigido**: `render_guide()` em `workers/texture_hy3d/reference.py` renderiza a textura baked do multiview na câmera encontrada `(azim, elev)` (frente e costas), permitindo que `fit_flow()` em `workers/texture_hy3d/main.py` rode `refine_flow` com a trava `MAX_FLOW_SHARE` também para referências em 3/4 ou inclinadas.

### Como validar
- Mesmo conjunto do `bench/research/shape_views/`, mas com a imagem **desenhada pela IA** nos dois ângulos
  (o benchmark atual usa renders perfeitos, o melhor caso).
- Somar 5 objetos orgânicos (estátua, planta em vaso, bicho de pelúcia), que o benchmark não cobre.
- Métricas: chamfer contra a verdade e nota de fidelidade da textura. **Aprovar** se o chamfer cair e a
  fidelidade frontal não piorar mais que ~0,02.

---

## 2. Escolher a semente por ajuste de profundidade

### Problema 🟢
O seletor atual (`workers/shape_hy3d/candidates.py`) é consenso por chamfer + IoU de silhueta + detectores de
falha. No experimento de sementes do repositório: semente fixa 0,811%, consenso 0,784%, **oráculo 0,731%**.
A correlação entre IoU de silhueta e qualidade foi 0,03. O seletor protege contra desastre, mas não enxerga
profundidade: uma placa achatada e um objeto cheio podem ter o mesmo contorno.

### Evidência 🔵
[Redraft, Don't Resample (arXiv 2612.01457)](https://arxiv.org/html/2612.01457) comparou formas de gastar
computação em teste, com gerador congelado e malha verdadeira. No **Hunyuan3D-2**, 100 objetos, 16 chamadas:

| Seletor | F-score @5 cm | Δ sobre a 1ª saída |
|---|---|---|
| saída única | 51,1 | — |
| consenso ("agreement", o nosso tipo) | 53,6 | +2,5 |
| **ajuste à profundidade estimada** | **57,6** | **+6,6** [4,0; 9,2] |
| oráculo (escolhe com a verdade) | 63,6 | +12,5 |

Outros achados do mesmo paper, úteis para não gastar à toa:

- No Hunyuan3D-2 a curva **ainda sobe depois da 4ª amostra** (+3,4 até a 16ª). No SAM 3D ela satura cedo.
- No SAM 3D, **busca de ruído** (variar o ruído em torno da melhor semente) empata com sementes independentes.
- No SAM 3D, **juiz VLM** entre amostras parecidas é quase moeda: acerta 51% dos pares com menos de 5 pontos
  de diferença.

**Ressalvas:** objetos de cenas internas sintéticas, com oclusão; modelo Hunyuan3D-2, não o 2mini turbo;
métrica em cm, na pose. 10 de 100 objetos pioraram mesmo com o melhor seletor sem VLM. Em arte estilizada o
estimador de profundidade pode errar mais.

### O que fazer
1. Estágio leve que roda **uma vez por job**, antes da forma, com [MoGe-2](https://github.com/microsoft/MoGe):
   mapa de pontos, normais, máscara e FOV. `moge-2-vitb-normal` tem 104M de parâmetros (`vits`: 35M); o
   ViT-L leva ~60 ms numa RTX 3090 segundo o README. Código MIT (parte DINOv2 em Apache 2.0); os pesos
   `moge-2-vitb-normal` estão marcados [MIT](https://huggingface.co/Ruicheng/moge-2-vitb-normal) (conferir a
   variante escolhida). Preferir o MoGe-2: o MoGe-3 depende de FlexGEMM/Triton.
2. Em `candidates.py`, para cada candidata: achar a câmera pela busca de silhueta que já existe, trocar para
   **perspectiva com o FOV do MoGe**, rasterizar um z-buffer a 256 px da malha decimada (3k faces, barato).
3. Alinhar com **escala travada pela silhueta** e só o deslocamento em Z livre. ⚪ Se a escala em profundidade
   ficar livre, uma placa achatada "encaixa" e o sinal que interessa some.
4. Erro = média aparada de |Δprofundidade| / extensão do objeto, mais o ângulo médio entre normais.
5. Pontuação nova: manter os detectores (debris, fino, colapsado), somar o termo de profundidade e baixar o peso
   do consenso. Ajustar os pesos no benchmark, não no olho.
6. Com 2mini turbo (~3 s por candidata no mesmo processo), testar N = 8 e 16; hoje o teto é 8.

### Como validar
`bench/research/shape_views/eval_best_of_n.py` com um novo seletor. **Aprovar** se fechar pelo menos metade da
distância entre consenso (0,784%) e oráculo (0,731%) e não criar falha nova nos 7 props. Montar também o
"benchmark de falhas" (entradas difíceis) já proposto na pesquisa anterior: é onde o seletor importa.

### Resultado medido (Fase B, 2026-12-04)

**Veredito: reprovado como padrão.** Com os pesos escolhidos nas vistas 3/4 e frontal, o seletor passa folgado
na 3/4 em que foi ajustado e **perde para o consenso nos dados que não participaram da escolha**. O produto
segue com o seletor da Fase A; nenhum arquivo do app depende do MoGe.

**O que foi construído** (tudo em `backend/bench/research/shape_views/`): `moge_geometry.py` (MoGe-2 ViT-B, uma
vez por imagem), `depth_fit.py` (z-buffer em perspectiva com o FOV do MoGe, escala travada pelo contorno, só o
deslocamento livre; busca de câmera por silhueta **e** profundidade), `bench_depth.py`, `tune_depth.py`.

**Dados:** 8 props do Poly Haven, 8 sementes, três vistas (192 malhas 2mini turbo): 3/4 e frontal
ortográficas, mais uma **câmera em perspectiva** (35°, outro lado), criada para validação. Pesos escolhidos só em
3/4 e frontal com N = 3 e 4; perspectiva e N = 8 ficaram de fora.

Chamfer médio, % da diagonal (↓):

| Conjunto | Consenso | Seletor atual | Profundidade (pesos ajustados) | Fusão de postos (sem peso) | Oráculo |
|---|---|---|---|---|---|
| 3/4, N=3 (ajuste) | 0,863 | 0,841 | **0,816** | 0,856 | 0,813 |
| 3/4, N=4 (ajuste) | 0,844 | 0,836 | **0,792** | 0,835 | 0,788 |
| frontal, N=3 (ajuste) | 2,727 | 2,713 | 2,941 | **2,697** | 2,438 |
| frontal, N=4 (ajuste) | 2,918 | 2,921 | 2,906 | **2,758** | 2,393 |
| 3/4, N=8 (fora) | 0,835 | 0,828 | **0,810** | 0,830 | 0,780 |
| frontal, N=8 (fora) | 2,668 | 2,665 | 2,868 | **2,642** | 2,113 |
| perspectiva, N=3 (fora) | 1,078 | 1,079 | 1,094 | **1,069** | 0,976 |
| perspectiva, N=4 (fora) | 1,084 | **1,062** | 1,126 | 1,064 | 0,964 |
| perspectiva, N=8 (fora) | 0,988 | 0,991 | 1,002 | **0,946** | 0,872 |

Fração do vão consenso→oráculo fechada, média por conjunto (portão: ≥ 50%):

| Seletor | Dados de ajuste | Dados de fora |
|---|---|---|
| atual | 16% | 6% |
| profundidade, pesos ajustados | 29% | **−10%** |
| fusão de postos consenso + profundidade, sem peso ajustado | 18% | 15% |

Deixando um objeto de fora na escolha dos pesos, o ganho em 3/4 com N=4 cai de 93% para 18% do vão.

**O que aprendemos** 🟢
- A profundidade **resolve a câmera**: a busca só por silhueta confunde frente com costas em objeto simétrico
  (o relógio frontal era comparado pelo verso). Com profundidade, o ângulo recuperado na vista em perspectiva
  fica perto do real.
- Como nota de qualidade ela é **fraca**: correlação de postos com o erro verdadeiro, N=8, de +0,16 (3/4),
  +0,08 (frontal) e +0,34 (perspectiva); o consenso dá +0,01, +0,24 e +0,22.
- Ela só enxerga a face visível. Nas vistas frontais a diferença entre candidatas está na espessura e nas costas.
- As candidatas do 2mini em vista limpa diferem pouco. O ganho do paper (Hunyuan3D-2, cenas com oclusão, 16
  amostras) não se repetiu aqui.
- **N = 8 ajuda um pouco com o seletor atual:** N=4 → N=8 dá 0,836 → 0,828 (3/4), 2,921 → 2,665 (frontal) e
  1,062 → 0,991 (perspectiva), por ~16 s a mais por modelo. N = 16 não foi testado.
- **A métrica do benchmark tinha um defeito.** O ICP partia só de 4 giros e travava em reconstruções giradas ou
  achatadas (boombox em perspectiva: 14,8% → 2,1%; relógio frontal: 10,6% → 6,2%). `metrics.compare` agora tenta
  12 giros e amostra com semente fixa. Números frontais antigos estão inflados.
- Seletor atual no teste de defeitos injetados: 25/25 rejeitados.

**Custo, caso alguém retome:** MoGe-2 ViT-B, 0,42 GB de download, pico de ~1,5 GB de VRAM, ~1,7 s por imagem
com a carga; busca de câmera ~0,26 s de CPU por candidata.

**Quando retomar:** com o benchmark de falhas da Fase C (oclusão, arte estilizada, orgânicos), onde as
candidatas divergem de verdade, ou com um gerador de forma maior. Para repetir: instruções no topo de
`bench_depth.py`; depois `python tune_depth.py`.

---

## 3. A mesma profundidade para corrigir relevo, câmera e normais

Três usos para o estágio de profundidade da ideia 2 (o código está no benchmark, não no produto; ver §2).
Os três são ⚪ hipótese.

**a) Refino de profundidade.** `workers/postprocess/silhouette.py` deforma **só no plano da imagem**, de
propósito. Um segundo passo moveria os vértices visíveis ao longo do raio da câmera, na direção da diferença
*suavizada* (passa-baixa) entre a profundidade da malha e a do MoGe, com o mesmo solver laplaciano. Portões:
manter watertight, não gerar triângulo degenerado, e **melhorar o chamfer nas vistas não usadas**.
Apoio indireto 🔵: no paper acima, alinhar o SAM 3D à profundidade em tempo de teste (GenIA, K=0) subiu o
F@2 cm de 34,9 para 42,9, mas esse método tem estágios próprios e piorou 24 de 100 objetos. Não é a mesma técnica.

**b) Câmera da referência.** `reference.find_camera` testa 39 câmeras em grade. O FOV e o mapa de pontos do MoGe
permitem estimar a perspectiva em vez de supor, e refinar azimute/elevação contra profundidade, não só contorno.
Menos deformação não rígida significa menos linha torta.

**c) Detalhe no normal map.** Hoje o normal vem da forma densa. Misturar as normais do MoGe nos texels vistos
pela câmera (só a faixa de alta frequência) pode recuperar painel, costura e botão que a forma alisou.
Risco: desenho com sombra pintada vira relevo falso. Ligar só em `colors=delit`, ou como opção.

**Validação:** chamfer e IoU nas 4 vistas não vistas (a) ; IoU de alinhamento e nota de fidelidade (b);
renders com luz rasante lado a lado (c).

---

## 4. Textura PBR de verdade em 6–8 GB

### Problema 🟢
`roughness` constante 0,8 e `metallic` 0 (`texture_hy3d/main.py`). O caminho PBR previsto, Hunyuan3D-Paint 2.1,
pede **21 GB** segundo o [README oficial](https://github.com/Tencent-Hunyuan/Hunyuan3D-2.1) (forma 10 GB).

### Achado 🟡
O fork comunitário [4lbi3/trellis2-consumer](https://github.com/4lbi3/trellis2-consumer) roda o texturizador do
[TRELLIS.2](https://github.com/microsoft/TRELLIS.2) (MIT) **sobre qualquer malha**, com streaming de pesos e
decoder em blocos. Medição do autor, RTX 3060 limitada a 5,0 GiB, 6 malhas de outros geradores, 200k faces,
textura 2048:

| Item | Valor |
|---|---|
| pico reservado na GPU | 3,0 – 4,1 GiB (o pipeline original chegava a 9,7) |
| tempo | 50 – 141 s |
| RAM do processo | 4,4 – 5,3 GiB |
| saída | GLB PBR (base color, metallic-roughness) + normal map |

O TRELLIS.2 oficial pede **24 GB e Linux**. O fork foi verificado numa RTX 3060 Laptop de 6 GB, em Windows
nativo e WSL2.

Há ainda uma reprojeção opcional da foto sobre a textura (Poisson, com landmarks de rosto), com portão de
confiança (IoU de silhueta < 0,88 não aplica). Vale ler como referência para `reference.py`.

### Custos e riscos
- **Instalação:** no Windows compila extensões (componentes do CUDA Toolkit 12.4, ~1 GB, e VS Build Tools
  2019/2022). Para o usuário final isso é inaceitável: publicar **wheels prontos** por CI, ou tratar como
  pacote avançado.
- **Disco:** ambiente 6–11 GB + modelos 11,5–14 GB.
- **DINOv3:** pesos com acesso controlado no Hugging Face e [licença própria da Meta](https://ai.meta.com/resources/models-and-libraries/dinov3-license),
  que permite uso comercial mas não é Apache/MIT. O usuário precisa aceitar com a própria conta; não redistribuir.
- **Cadeia de suprimentos:** projeto comunitário com patches. Fixar commit, revisar antes de embutir.
- A forma do 2mini continua sob a licença da Tencent; para um caminho livre de restrição geográfica, juntar com a ideia 5.

### Integração
Worker novo (`texture_trellis2/` com `worker.toml`), mesmo contrato do `texture_hy3d` (malha + RGBA → GLB),
opt-in como "Textura PBR (beta)". A arquitetura de um processo por estágio já favorece isso.

### Validação
5–10 modelos da biblioteca de teste, mesmas malhas, Hunyuan Paint turbo × TRELLIS.2: fidelidade frontal
(0,6 SSIM + 0,4 IoU), renders sob duas luzes, costas e laterais julgadas às cegas, tempo e pico de VRAM.

---

## 5. Segundo backend de forma, com licença aberta

### Por que
O Hunyuan3D usa a Tencent Community License, que **não vale na UE, Reino Unido e Coreia do Sul**. Num produto
open source isso exclui usuários. Além disso, nenhum modelo ganha em todas as categorias.

### Candidatos para ≤ 8 GB 🟡

| Modelo | Licença | Pico de GPU (autor do fork) | Tempo | Download | Observação |
|---|---|---|---|---|---|
| TRELLIS.2 `512` | MIT + DINOv3 | ~2,6 GiB | 1:36–1:56 (3060 Laptop) | 11,5–14 GB | forma + PBR juntos |
| TRELLIS.2 `1024` | MIT + DINOv3 | ~2,9 GiB (objeto simples) | ~4 min | idem | objetos complexos: muito mais lento |
| [TripoSG](https://huggingface.co/VAST-AI/TripoSG) | MIT (+ DINOv3 no fork) | 3,1–3,7 GiB | ~2 min | +7,95 GB | indicado pelo fork para personagens e rostos |
| [Pixal3D](https://github.com/TencentARC/Pixal3D) | MIT | não vi o número no fork; ~10–12 GB no modo low-VRAM de [outro fork](https://github.com/yuripourre/Pixal3D-ROCm) | — | +23,3 GB (12,4 ficam) | alinhado a pixel, segue a foto; multivista |

Tempos são **muito** maiores que os ~30 s do 2mini turbo. Isto é um modo de qualidade, não o padrão.

### Cuidado 🔵
No paper da ideia 2, em recortes pequenos tirados de cenas, a primeira etapa do TRELLIS.2 muitas vezes gerou
placas ou blocos (F5 25,4 contra 61,5 do SAM 3D). Não é o caso de uma foto de produto inteira, mas mostra que
"modelo maior" não é sinônimo de melhor. O fork também registra que TRELLIS.2 sofre com close de rosto.

Se o TripoSG for usado pelo código oficial, ele chama o RMBG-1.4 (não comercial): mandar a imagem **já
recortada** pelo BiRefNet.

### Validação
`bench/research/shape_views/run_shape.py` com os três, vista 3/4, mesmas métricas, mais o conjunto orgânico.
Só entra como opção o que ganhar do 2mini em **alguma categoria clara**; aí o preset escolhe por categoria.

---

## 6. Auto-crítica ("tentar até parecer") com freios

`IDEIAS.md` recomenda o loop de autocrítica. A evidência diz que ele funciona se for desenhado com cuidado e
piora as coisas se for ingênuo.

### Evidência 🔵
- [3D-DefectBench](https://arxiv.org/html/2607.10826v2) (84 configurações de juiz): a **escolha do modelo**
  domina tudo; o melhor VLM ainda perde para humanos treinados; concordância baixa em geometria (MCC ~0,21 no
  melhor) e pior em textura (~0,10). Um protocolo simples de **6 vistas RGB** empata com protocolos mais densos.
- [Redraft](https://arxiv.org/html/2612.01457): o VLM enxerga bem erro de **parte inteira** (faltou, sobrou,
  deslocou) e quase não distingue diferenças finas. O modelo aberto testado (Qwen3.8-27B) **não detectou
  nenhum erro controlado**, e o método com ele ficou abaixo da saída original.

### Desenho
1. **Métricas determinísticas primeiro:** IoU de silhueta, resíduo de profundidade (ideia 2), debris, watertight,
   nota de fidelidade. Se passam, não chama VLM.
2. **VLM como lista de defeitos binários**, não como nota nem como "qual é melhor". Geometria: superfície ruim,
   partes fundidas/incompletas, pose errada, parte faltando, geometria sobrando. Textura: ruído/borrão, textura
   no lugar errado, luz/sombra assada, não bate com o pedido.
3. Cada defeito vira **uma ação que já existe:**

| Defeito | Ação |
|---|---|
| geometria sobrando | `clean_model` |
| partes fundidas | editar a imagem separando as partes → `regenerate_model` |
| parte faltando | `edit_model_image` → `regenerate_model` |
| luz assada | retexturizar com `delit` |
| textura errada atrás | `retexture_model(ai_back=True)` |

4. Guardar sempre a melhor versão **pelas métricas**; máximo de 2 voltas; parar se não melhorar.
5. Ao reescrever o pedido após uma falha, **descrever** o problema em vez de colar o prompt que falhou: em
   modelos pequenos, mostrar a ação errada ao pé da letra aumenta a repetição ([arXiv 2608.23651](https://arxiv.org/abs/2608.23651)).
6. VLM local pequeno: só para checagens grosseiras e **desligado por padrão** como juiz, até passar no teste abaixo.
   🟢 Medido na [Fase C](#fase-c-conjunto-difícil-contra-assets-reais-2026-12-04): nem o modelo de nuvem barato passou.

### Validação (barata e reaproveitável)
Montar 30 pares "malha boa × mesma malha com defeito injetado" (parte removida, bloco extra, textura trocada).
Cada provedor/modelo precisa acertar bem acima do acaso para ser liberado. Mostrar essa nota na tela de Ajustes.

### Fronteira (anotar, não fazer agora)
O Redraft vai além: o VLM **edita a estrutura voxel** do gerador e o decoder refaz a malha (+23,6 pontos sobre
o best-of-16 usando TRELLIS.2 em recortes pequenos). Exige gerador com estrutura editável: o Hunyuan3D não tem,
o TRELLIS.2 tem. O custo de API por objeto relatado vai de ~US$ 2,50 (Claude Fable 5.2) a ~US$ 33
(gpt-6-astra), e não funcionou com o modelo aberto. Fica como possível modo premium se a ideia 5 entrar.

---

## 7. Imagem de referência local e vistas novas por edição

Hoje texto→3D, o look geométrico e as costas dependem de IA de imagem na nuvem.

| Opção | Licença | VRAM | Fonte |
|---|---|---|---|
| [FLUX.2 klein **4B**](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B): gera e edita, multi-referência, 4 passos | **Apache 2.0** | oficial ~13 GB; ~6–8 GB quantizado 🟡 (blogs; [GGUF](https://huggingface.co/unsloth/FLUX.2-klein-4B-GGUF)) | model card |
| [Qwen-Image-Edit-2511](https://huggingface.co/Qwen/Qwen-Image-Edit-2511) + [LoRA de múltiplos ângulos](https://huggingface.co/fal/Qwen-Image-Edit-2511-Multiple-Angles-LoRA) (96 poses: 8 azimutes × 4 elevações × 3 distâncias) | **Apache 2.0** (base e LoRA) | 8 GB só em quantização agressiva 🟡; 12 GB+ confortável | model cards |

**Não usar:** FLUX.2 klein 9B e dev (não comercial) e Qwen-Image-2.1 (licença de pesquisa).

### Usos, em ordem de valor
1. **Foto frontal do usuário → 3/4 → forma** (junta com a ideia 1). A textura continua projetando a foto original.
2. Laterais e costas para `texture_faces` e `ai_back` sem nuvem.
3. Texto → 3D 100% local.

### Integração
`_sdk/ai.py` já aceita `openai_compat` para imagem (`/images/generations` e `/images/edits`): documentar um
servidor local compatível é o primeiro passo, sem código novo. Depois, um worker `image_local` que roda no mesmo
esquema de um processo por vez (sem disputar VRAM).

### Validação ⚪
No benchmark: render frontal → 3/4 sintetizada → 2mini, comparado a (a) frente pura 4,96% e (b) 3/4 perfeita
0,81%. A vista inventada vai ficar no meio; **aprovar** só se ficar muito mais perto de 0,81%. Conferir
espelhamento esquerda/direita, que usuários relatam como fraqueza em edição de ângulo.

---

## 8. Refino geométrico em segundo estágio (faixa 12–16 GB)

[UltraShape 1.0](https://github.com/PKU-YuanGroup/UltraShape-1.0) ([paper](https://arxiv.org/abs/2512.21185))
recebe **malha grossa + imagem** e refina com difusão em voxels ancorados na forma grossa. Pesos marcados
[Apache 2.0](https://huggingface.co/infinith/UltraShape).

- 50 passos por padrão, **redutível a 12**. Low-VRAM: `num_latents` 8192, `chunk_size` 2048, `--low_vram` 🟡.
- Um [wrapper ComfyUI](https://github.com/jtydhr88/ComfyUI-UltraShape1) estima ~8 GB para refinar em octree 384
  (~16 GB em 512), fora o carregamento; recomenda 16 GB+. Usa skimage se não houver `cubvh`. 🟡
- Foi pensado em cima do Hunyuan3D-2.1; com malha do 2mini é ⚪ a testar.
- **Licença:** o próprio card declara o modelo como *finetune* do Hunyuan3D-2.1. A licença da Tencent
  provavelmente alcança derivados, apesar do selo Apache. Tratar como sujeito à restrição geográfica até
  prova em contrário.

**Validação:** F@1% e chamfer antes/depois nas malhas do 2mini já geradas; testar 8 GB com low-VRAM e registrar
o pico real. Se couber em 8 GB sem paginar, sobe muito de prioridade.

---

## 9. Higiene de LLM local (quando o usuário usa Ollama/LM Studio)

1. ~~**Liberar a VRAM antes da GPU 3D.**~~ ✅ **Implementado**: `unload_local_models()` em `workers/_sdk/ai.py` consulta `/api/ps` dos endpoints `openai_compat` ativos e envia `POST /api/generate` com `keep_alive: 0` para descarregar pesos da VRAM antes dos workers CUDA (`bg_remove`, `shape_hy3d`, `texture_hy3d`, `texture_faces` em `backend/app/core/queue.py`) e em `workers/texture_hy3d/main.py` logo após `plan_texture` (antes de `cap_vram_to_free()`).
2. **Contexto.** Com menos de 24 GB de VRAM o padrão é [4k tokens](https://docs.ollama.com/context-length), e `llm_text` não envia `num_ctx`. Dica para `OLLAMA_CONTEXT_LENGTH=8192` adicionada nos Ajustes locais (`SettingsModal.tsx`).
3. ~~**Ordem do JSON.**~~ ✅ **Implementado** (`PLAN_SYSTEM` e `plan_texture` em `workers/_sdk/ai.py`): `"note"` (observação curta antes da decisão) movido para **primeiro** no esquema JSON, antes de `focus_box`, `colors` e `strength`.
4. **Pensar solto, formatar depois.** Abaixo de 3B, forçar esquema rígido derrubou a acurácia de 19,7% para 11,0% ([arXiv 2605.26128](https://arxiv.org/html/2605.26128v1)) 🔵. Para modelos minúsculos, duas chamadas (pendente se testarmos modelos < 3B).
5. ~~**Repetir o prompt** em modelo sem raciocínio...~~ ✅ **Implementado** para `provider == "openai_compat"` em `plan_texture()` (`workers/_sdk/ai.py`).
6. **Modelo padrão.** `llama3.2-vision` está velho como padrão de `openai_compat`. Escolher o novo com o teste de defeitos injetados (ideia 6) e um teste de `focus_box`, não por ranking geral (o teste agora existe em `hard_set/defects.py`; nenhum modelo local foi medido).

---

## 10. Desempenho: o gargalo é carregar, não gerar

🟢 No `ARCHITECTURE.md`: carregar leva 20–30 s; inferir a forma, 3–7 s.

- **Worker quente em lote:** se o próximo job da fila usa o mesmo estágio e os mesmos pesos, reaproveitar o
  processo; encerrar quando a fila mudar de estágio ou ficar ociosa. Mantém o isolamento e a regra de um só
  processo na GPU.
- **Agrupar a fila por estágio** em lotes grandes (todas as formas, depois todas as texturas).
- **Pular a inicialização aleatória** dos módulos (`init_empty_weights`), já anotado no repositório.
- **Referência de streaming** 🟡: no fork da ideia 4, o carregamento caiu de 40 s para 6 s com leitura direta
  do disco para a GPU. O 3dengine já faz algo parecido; vale comparar a implementação.
- **Candidatas são baratas** quando o processo já está quente. É o argumento econômico da ideia 2.

---

## 11. Trilha de GPU grande (opcional)

**[UltraTex](https://github.com/yiboz2001/UltraTex)** (SIGGRAPH Asia 2026): PBR multivista em 2K a partir de malha
**com UV** + uma imagem. Já tem [template no ComfyUI](https://docs.comfy.org/tutorials/3d/ultratex): 6 vistas,
albedo em 4 passos, metallic/roughness em 8; base INT8 de 9,44 GB (13,16 GB no total). Um blog relata pico de
~6,8 GB com GGUF comunitário ([fonte](https://gachoki.com/ultratex-ai-texturing-6gb-vram/)) 🟡.
**Bloqueio:** os pesos publicados usam FLUX.2 klein 9B (ou FLUX.1-dev), ambos **não comerciais**; o LoRA do 9B
não carrega no 4B. Só como plugin opcional, com aviso claro.

**[SkinTokens / TokenRig](https://github.com/VAST-AI-Research/SkinTokens)** (sucessor do UniRig): esqueleto e
pesos numa única sequência; os autores relatam 98–133% de melhora em skinning. Exige **14 GB**, CUDA Toolkit e
flash-attn. Candidato a backend de rig para a faixa alta.

**[PartUV](https://github.com/EricWang12/PartUV)**: UV por partes, muito menos ilhas que métodos clássicos
segundo os autores. Menos costura ajuda pintura e textura pequena. Depende do checkpoint do PartField e pede
malha sem autointerseção. Testar contra o xatlas atual **medindo costura visível**, não só número de ilhas.

---

## Fase C: conjunto difícil contra assets reais (2026-12-04)

🟢 Tudo abaixo foi medido numa RTX 4060 8 GB com as configurações de produção (2mini turbo, 5 passos,
octree 256). Código e instruções: [backend/bench/research/hard_set/](../backend/bench/research/hard_set/README.md).

**Conjunto:** 39 assets reais com licença livre (animais e monstros da Quaternius, heróis e props da KayKit,
pets da Kenney, amostras da Khronos, escaneamentos da Poly Haven). Cada um vira imagem de entrada por render, e o
resultado é comparado com a malha e o esqueleto do artista. 548 malhas geradas.
**Limite do método:** a entrada é um render limpo, não uma foto nem uma imagem de IA.

Erro de forma = chamfer contra a superfície visível do original, % da diagonal (↓).

### Forma, vista 3/4

| Categoria | n | Semente fixa | Seletor | Oráculo (4 sementes) |
|---|---|---|---|---|
| quadrúpede de jogo | 8 | 0,97 | 0,96 | 0,91 |
| criatura de jogo | 6 | 0,93 | 0,92 | 0,86 |
| humanoide de jogo | 3 | 1,61 | 0,86 | 0,76 |
| blocado | 5 | 0,93 | 0,93 | 0,89 |
| prop de jogo | 4 | 0,79 | 0,84 | 0,60 |
| escaneamento orgânico | 8 | 1,59 | 1,43 | 1,35 |
| escaneamento fino | 5 | 0,73 | 0,74 | 0,71 |
| **todos** | 39 | **1,09** | **1,00** | **0,92** |

O seletor fecha 53% do vão em 3/4 e **piora** em vista frontal (−80%): quando a maioria das candidatas erra igual,
o consenso segue o erro. Mais difíceis: abacate (2,39), elefante de madeira (2,11), pato (1,75), raposa (1,70).

### Personagens: de que ângulo pedir a referência (22 assets)

| Vista | Chamfer (todas as sementes) | Recall | F@1% | Malhas ruins (> 1,5%) | Girada > 15° | Inclinada > 8° |
|---|---|---|---|---|---|---|
| frente | 1,85 | 76,7 | 43,5 | 50/88 | 11/88 | 20/88 |
| 20° | 1,12 | 90,9 | 64,2 | 14/88 | 0/88 | 2/88 |
| 35° (3/4) | 1,02 | 93,3 | 66,2 | 8/88 | 1/88 | 1/88 |

21 dos 22 personagens saem melhores em 35° que de frente, e a malha já sai de pé e virada para a frente: o rig
não precisa de entrada frontal. **Não mudou o padrão** (o pedido de imagem de personagem continua frontal): falta
medir com imagem de IA se a textura segura, o que custa créditos de API.

### Entradas degradadas (12 assets, pareado com o 3/4 limpo)

| Entrada | Erro relativo (mediana) | Sementes sem superfície | Pior caso |
|---|---|---|---|
| luz dura lateral | ×0,97 | 0/36 | pintinho ×1,6 |
| contorno com halo e furos | ×1,02 | 0/36 | pintinho ×1,35 |
| objeto parcialmente tapado | ×1,16 | 0/36 | cadeira ×1,9 |
| 112 px ampliado | ×1,27 | 0/36 | estátua de cavalo ×11 |
| arte chapada com contornos | ×1,6 | **5/36** | estátua de cavalo ×5,3 |
| cortado pela borda | ×2,0 | 0/36 | veado ×3,2 |

### Defeitos injetados (16 assets, 6 defeitos)

| Defeito | Chamfer (bom = 1,04) | Detector de malha única penalizou | VLM juiz rejeitou |
|---|---|---|---|
| parte amputada | 1,88 | 31% | 75% |
| bloco colado | 1,74 | 50% | 67% |
| achatada | 2,96 | 62% | 42% |
| detritos | 1,28 | 100% | 100% |
| derretida | 2,45 | 88% | 100% |
| ruído | 1,07 | 94% | 100% |

- O **seletor**, com duas candidatas boas ao lado, nunca ficou com a danificada (0/96).
- O **VLM juiz** (gpt-6-luna, folha de 4 vistas) rejeitou **33% das malhas boas** e quase nunca nomeou o defeito
  certo (amputada 17%, bloco 25%, achatada 8%). **Não ligar como juiz:** o que ele pega com segurança o
  detector determinístico já pega.

### Esqueleto contra o do artista

Tipo escolhido só pela geometria, nos assets em que um humano não teria dúvida:

| Onde | Antes da Fase C | Depois |
|---|---|---|
| malhas do artista (21) | ≈ 8/21 (quadrúpedes 0/12) | 18/21 (quadrúpedes 10/12) |
| malhas geradas em 3/4 (84) | 65/84 ¹ | **74/84** |
| malhas geradas em 20° (68) | 51/68 ¹ | **55/68** |
| malhas geradas de frente (68) | 55/68 ¹ | 55/68 |

¹ Já com as correções de serpente e de pares de patas; mede só o ganho da faixa de patas mais alta
(13 mudanças, todas ave → quadrúpede, nenhuma regressão).

Em clipes de andar e correr, os quadrúpedes automáticos rasgam 0–1,2% das arestas contra 0,8–2,8% do artista
(ressalva: nossas animações se mexem menos), com juntas a 4,5–9,1% da diagonal. Monstros bípedes: juntas a ~3%,
sem rasgo. Cavaleiro de capa, depois da correção de braços abertos: juntas de 15,4% → **4,0%**, rasgo 2,9% → 0,5%.

### Ponta a ponta pelo app (10 jobs, sem descrição, sem IA paga, 69–105 s cada)

| Caso | Erro de forma | Fidelidade da textura | Esqueleto: tipo, arestas rasgadas |
|---|---|---|---|
| raposa, frente | 3,01 | 86 | quadrúpede, 1,6% |
| raposa, 3/4 | 1,66 | 86 | ~~ave, 10,4%~~ → quadrúpede, 0,1% |
| veado, 3/4 | 0,61 | 54 | quadrúpede, 0,2% |
| sapo, frente | 4,63 | 91 | humanoide, 4,2% |
| sapo, 3/4 | 0,72 | 80 | humanoide, 2,0% (~~malha aberta~~ → fechada) |
| cavaleiro, frente | 1,48 | 93 | humanoide, ~~41%~~ → 12,5% |
| cavaleiro, 3/4 | 0,87 | 94 | humanoide, ~~20,5%~~ → 2,0% |
| pintinho, 3/4 | 0,95 | 91 | humanoide (deveria ser ave), 7,7% |
| cadeira, 3/4 | 0,62 | 73 | — |
| busto em arte chapada | 5,99 | 94 | saiu como placa; ~~sem aviso~~ → tenta outra semente e avisa |

**Contra o asset do artista:** saímos com 3–8 mil triângulos (artista: 0,5–17 mil), 1 material, textura 1024,
até 4 influências por vértice e 16–20 ossos (artista: 38–51; o pintinho não tem esqueleto). Todos os 10 ficam dentro dos
[limites de malha do Roblox](https://create.roblox.com/docs/art/modeling/specifications) depois das correções.
O artista entrega mais clipes em alguns pacotes (KayKit: 76).

**Textura:** a câmera da referência é encontrada também em 3/4 (±30–50°), e o brilho da vista visível fica a
0–11% do original. As **costas** são o ponto fraco: o modelo de pintura as inventa lavadas (veado 28% mais claro,
cavaleiro perde a capa). O remédio que já existe é `ai_back` (IA de imagem, paga). A nota de fidelidade não vê
forma chapada (busto: 94).

### Defeitos corrigidos no produto

| Defeito | Correção |
|---|---|
| detector de serpente engolia **todo** quadrúpede | critérios de ramificação e esbeltez; densificação de malhas low-poly |
| pescoço, tromba ou cauda confundiam frente e costas do quadrúpede | patas julgadas em pares, umas contra as outras |
| quadrúpede gerado com um par de patas um pouco alto virava ave | segunda faixa de chão mais alta |
| capa, saia ou corpo redondo: braços postos dentro do corpo, cabeça arrastada | braços abertos medidos das pontas para dentro |
| arte chapada podia derrubar o job (decoder sem superfície) | semente pulada, sementes reserva, erro legível |
| forma saía como placa, sem aviso | tenta sementes reserva; se só houver placa, avisa (`notes`) |
| malha gerada saía aberta (60 de 543, 11%) | tampa buracos pequenos: 513/543 com limite 0,1; os 30 restantes, 22 fecham com 0,5, o limite agora usado em forma gerada (malha importada segue em 0,1) |

### Continua falhando

- **Aves** (só 2 assets blocados): pintinho e pinguim quase sempre viram humanoide a partir de 20° ou de frente.
- Animal de lado (elefante de madeira) ou empinado (estátua de cavalo) não é reconhecido como quadrúpede.
- Mago de mangas largas e capa: juntas a 16%, rasgo 17%. Monstros-bola, dragão e gnomo rasgam muito.
- Com a IA de visão (gpt-6-luna, paga), em 9 casos difíceis os tipos com resposta conhecida saíram todos certos
  (8/8) e o rasgo caiu bastante em mago, gnomo, cavalo e galinha.
- Imagem cortada pela borda dobra o erro e nada avisa o usuário (aviso sugerido, não implementado).

---

## Por faixa de hardware

| VRAM | Padrão | Modos extras que fazem sentido |
|---|---|---|
| **6 GB** | 2mini turbo + ideias 1, 9, 10 | PBR TRELLIS.2 (ideia 4); forma TRELLIS.2 512 / TripoSG |
| **8 GB** | igual, até N = 8 candidatas | + imagem local quantizada (7); testar UltraShape low-VRAM |
| **12 GB** | + TRELLIS.2 1024 como "qualidade" | UltraShape octree 384; edição multiângulo; Pixal3D low-VRAM |
| **16 GB+** | pacote High | UltraShape, SkinTokens, UltraTex (não comercial) |
| **24 GB+** | — | Hunyuan3D-Paint 2.1 (21 GB); TRELLIS.2 oficial |

Os números de VRAM abaixo de "padrão" vêm de terceiros. Antes de colocar em `packs.py`, medir.

---

## Licenças (conferir antes de distribuir)

| Componente | Licença | Atenção |
|---|---|---|
| Hunyuan3D 2 / 2mini / 2.1 | Tencent Community | exclui UE, Reino Unido, Coreia do Sul |
| TRELLIS.2 | MIT | precisa de DINOv3 (licença própria, acesso controlado) |
| TripoSG, Pixal3D | MIT | conferir dependências (RMBG, DINOv3) |
| MoGe-2 | código MIT/Apache; pesos vitb-normal MIT | conferir a variante usada |
| UltraShape | pesos declarados Apache 2.0 | finetune do Hunyuan3D-2.1: assumir restrição da Tencent |
| FLUX.2 klein 4B, Qwen-Image-Edit-2511 | Apache 2.0 | — |
| FLUX.2 klein 9B, FLUX.1-dev, UltraTex sobre eles | não comercial | só opt-in |
| SkinTokens | [código MIT](https://github.com/VAST-AI-Research/SkinTokens/blob/main/LICENSE) | conferir pesos |
| SAM 3D Objects | SAM License | ler antes de qualquer uso |

---

## Em observação (promissor, cedo demais)

- **[Direct3D-V3](https://arxiv.org/abs/2611.26511)** (SIGGRAPH Asia 2026): difusão direto em voxels SDF, sem VAE,
  prevendo a câmera da imagem. Não confirmei pesos nem requisitos.
- **[FILIGREE3D](https://arxiv.org/abs/2609.34900):** geometria até 2048³ em ~1 min; o resumo não diz a VRAM.
- **[BTC3D](https://arxiv.org/abs/2609.39709):** sem treino, mistura embeddings de recortes da imagem nos passos
  finais para preservar detalhe de textura. Mostrado em modelos nativos com encoder DINO. A ideia (condicionar
  em recortes) pode ser testada no TRELLIS.2 se ele entrar.
- **[Gate3DGen](https://arxiv.org/abs/2610.31649):** purifica foto ruim (luz, borrão, oclusão) antes do gerador;
  relata −61,5% de distância de malha contra a entrada degradada no TRELLIS.2.
- **[AssetGen](https://arxiv.org/abs/2605.26137):** pipeline de forma grossa → fina com normal bake e UV rápidos.
  Serve como referência de desenho; não procurei pesos abertos.

---

## Cemitério (não gastar tempo)

| Ideia | Por que morreu |
|---|---|
| VLM como juiz entre sementes parecidas | quase acaso (51%); perde para profundidade 🔵 |
| Seletor por profundidade (MoGe-2) como padrão, neste benchmark | passa só nos dados de ajuste; fora deles fecha −10% do vão 🟢 |
| VLM aberto pequeno/médio como crítico principal | não resolveu erro controlado no teste 🔵 |
| Só aumentar sementes mantendo consenso/silhueta | ganho pequeno; silhueta com correlação 0,03 🟢 |
| Busca de ruído em vez de sementes | empata, com mais complexidade 🔵 |
| Hunyuan3D-2mv com laterais geradas | pior que 2mini em 3/4, 11× mais lento 🟢 |
| TripoSR | já descartado 🟢 |
| Cache de passos (estilo TeaCache) no 2mini turbo | só 5 passos e o custo está no carregamento ⚪ |
| Hunyuan3D-Paint 2.1 em ≤ 16 GB | 21 GB para textura 🟡 |
| TRELLIS.2 instalado pelo caminho oficial | 24 GB e Linux; usar fork enxuto, se usar |
| SAM 3D Objects como backend local | requisito oficial de 32 GB e Linux 🟡 |

---

## Plano de execução sugerido

| Fase | Entrega | Portão para seguir |
|---|---|---|
| **A** (1–2 dias) | Ideia 1 (3/4) + ideia 9 (**implementado no código**; falta medir A/B com API de imagem no `shape_views`) | A/B com imagem de IA: chamfer cai, fidelidade segura |
| **B** (≈ 1 semana) | ~~Estágio MoGe + seletor por profundidade (2)~~ ❌ medido em 2026-12-04, não entrou | fecha ≥ metade do vão consenso→oráculo: **não fechou** (−10% fora do ajuste) |
| **C** (≈ 1 semana) | Defeitos injetados (6) + conjunto orgânico e de falhas ✅ [medido](#fase-c-conjunto-difícil-contra-assets-reais-2026-12-04) | benchmark vira rede de segurança |
| **D** (1–2 semanas) | PBR TRELLIS.2 opt-in (4) | instala sem compilador; pico < 6 GB medido |
| **E** | Refino de profundidade (3), forma alternativa (5), imagem local (7) | cada um no benchmark |
| **F** | UltraShape e trilha 16 GB+ (8, 11) | pico e ganho medidos |

**Regra única:** nada vira padrão sem número no `bench/research/`. Ampliar o conjunto antes de afinar pesos:
7 props rígidos são pouco e tendem a premiar o que funciona só em caixa.

---

## Referências

**Papers**
- Redraft, Don't Resample (test-time scaling em 3D): https://arxiv.org/html/2612.01457
- 3D-DefectBench (juízes VLM): https://arxiv.org/html/2607.10826v2
- Juiz VLM sem viés para image-to-3D: https://arxiv.org/abs/2606.20364
- UltraShape 1.0: https://arxiv.org/abs/2512.21185
- UltraTex (2K multivista): https://arxiv.org/abs/2609.23169
- BTC3D: https://arxiv.org/abs/2609.39709
- Gate3DGen: https://arxiv.org/abs/2610.31649
- Direct3D-V3: https://arxiv.org/abs/2611.26511
- FILIGREE3D: https://arxiv.org/abs/2609.34900
- AssetGen: https://arxiv.org/abs/2605.26137
- SkinTokens: https://arxiv.org/abs/2602.04805
- PartUV: https://arxiv.org/abs/2511.16659
- Custo de saída estruturada em modelos pequenos: https://arxiv.org/html/2605.26128v1
- Repetição de ação falha em modelos pequenos: https://arxiv.org/abs/2608.23651
- Repetição de prompt: https://arxiv.org/abs/2512.14982

**Código e modelos**
- TRELLIS.2: https://github.com/microsoft/TRELLIS.2
- TRELLIS.2 em GPU de consumo: https://github.com/4lbi3/trellis2-consumer
- Pixal3D: https://github.com/TencentARC/Pixal3D · fork com medidas: https://github.com/yuripourre/Pixal3D-ROCm
- TripoSG: https://huggingface.co/VAST-AI/TripoSG
- Hunyuan3D-2.1: https://github.com/Tencent-Hunyuan/Hunyuan3D-2.1
- MoGe: https://github.com/microsoft/MoGe
- UltraShape: https://github.com/PKU-YuanGroup/UltraShape-1.0 · https://huggingface.co/infinith/UltraShape · https://github.com/jtydhr88/ComfyUI-UltraShape1
- UltraTex: https://github.com/yiboz2001/UltraTex · https://docs.comfy.org/tutorials/3d/ultratex
- SkinTokens: https://github.com/VAST-AI-Research/SkinTokens
- PartUV: https://github.com/EricWang12/PartUV
- FLUX.2 klein 4B: https://huggingface.co/black-forest-labs/FLUX.2-klein-4B · https://huggingface.co/unsloth/FLUX.2-klein-4B-GGUF
- LoRA multiângulo: https://huggingface.co/fal/Qwen-Image-Edit-2511-Multiple-Angles-LoRA
- Licença DINOv3: https://ai.meta.com/resources/models-and-libraries/dinov3-license
- Ollama: https://docs.ollama.com/faq · https://docs.ollama.com/context-length
- SchemaTax: https://github.com/alleyxd/SchemaTax

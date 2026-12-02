# Brainstorm — próximas melhorias do 3D Studio

Ordenado por impacto para quem não é desenvolvedor. Cada item diz o que muda para o usuário,
como faríamos aqui e o tamanho (P = horas, M = um dia, G = vários dias).

## Já entregue nesta rodada (2026-11-28)
Interface nova com barras recolhíveis, Ajustes (IA e Blender), texto→3D, IA planejando a textura
(foco no rosto), marcar área importante, presets, esqueleto automático com 6 animações, chat de
edição com contexto da imagem, exportação em 7 formatos, correspondência de cor (desenho P&B não
volta marrom nas costas/lados).
Depois, na mesma noite: miniaturas 3D nas Criações, "Desfazer"/"versão de antes" na conversa e
exportação pronta para o Roblox Studio (studs, ≤ 20 mil triângulos, textura 1024, esqueleto mantido),
Godot com colisão, FBX para jogos com LODs + colisão e costas desenhadas pela IA de imagem.

## 1. Qualidade do resultado
| Ideia | O que o usuário ganha | Como | Tam. |
|---|---|---|---|
| **Várias vistas de entrada** (frente + costas + lado) | Costas e lados fiéis ao desenho, não inventados | Hunyuan3D-2mv aceita multivista; projetar cada vista como fazemos com a frente | G |
| ~~Gerar as costas com IA de imagem~~ ✅ | Mesmo com 1 imagem, as costas seguem o estilo | Feito: opção "Desenhar as costas com IA" (precisa de gerador de imagem nos Ajustes) | M |
| **Pincel de retoque no modelo** | Corrigir uma mancha sem refazer tudo | Pintar máscara no viewer → reprojetar só aquela área (UV já é conhecido) | G |
| **Rosto em close dedicado** (parcial ✅: passada de foco para superfícies oblíquas) | Rosto ainda mais nítido em personagens pequenos | Renderizar a cabeça numa câmera própria em 1024 e projetar o recorte da imagem | M |
| **Simetria opcional** | Personagens sem "lado torto" | Espelhar textura/forma no eixo X quando o preset é personagem | M |
| **Upscale da imagem de entrada** | Imagens pequenas (512 px) viram texturas melhores | Real-ESRGAN local antes do recorte (exige baixar pesos — pedir permissão) | M |
| **PBR de verdade** (rugosidade/metal por região) | Metal brilha, pano não | Hunyuan3D-2.1 Paint PBR quando os pesos estiverem disponíveis | G |

## 2. Fluxo e interface
| Ideia | O que o usuário ganha | Como | Tam. |
|---|---|---|---|
| **Comparar lado a lado** | Escolher a melhor entre versões | Viewer dividido com câmera sincronizada entre 2 criações | M |
| ~~Galeria com miniaturas~~ ✅ | Achar criações rápido | Feito: o visualizador fotografa o modelo na 1ª exibição | P |
| **Pastas / favoritos / renomear** | Organizar projetos | Campos `tags`/`starred` no SQLite + filtro nas Criações | P |
| ~~Desfazer na conversa~~ ✅ | Voltar para a versão anterior com um clique | Feito: "Desfazer" e "versão de antes" | P |
| ~~Fila com estimativa de tempo~~ ✅ | Saber quanto falta | Média das durações por pipeline (telemetria já guarda) | P |
| ~~Arrastar e soltar em qualquer lugar~~ ✅ | Menos cliques | Drop zone na janela inteira, não só no painel | P |
| **Tour de primeira vez** (parcial ✅: configuração inicial com verificação da máquina e pacotes de modelos) | Usuário novo entende em 30 s | 4 balões apontando Criar → Ver → Conversar → Exportar | P |
| ~~Atalhos visíveis~~ ✅ | Descoberta | Tecla `?` abre a lista | P |

## 3. Animação e uso em jogos
| Ideia | O que o usuário ganha | Como | Tam. |
|---|---|---|---|
| ~~Mais animações~~ ✅ (correr, pular, golpe) | Pronto para jogo | Feito: clipes procedurais no `rig.py`; falta "morrer" e importar Mixamo/BVH | M |
| **Quadrúpedes e criaturas sem pernas** | Rig para bichos | Detectar 4 apoios na silhueta; templates de esqueleto por preset | G |
| **Ajustar ossos no viewer** | Corrigir joelho/ombro errado | Gizmos nos joints → reenviar posições ao Blender | G |
| ~~Export Roblox direto~~ ✅ | Um clique para o Studio | Feito: "Roblox Studio (.glb)" no menu Exportar | M |
| ~~Export Godot direto~~ ✅ | Cena pronta | `.glb` + sufixo `-convcol` + `.tscn` com AnimationPlayer | M |
| ~~LODs automáticos~~ ✅ | Performance em jogo | Feito: "FBX para jogos (LODs)" com 100/40/15% | P |
| ~~Colisão simplificada~~ ✅ | Física sem malha pesada | Feito: casca convexa `UCX_` (≤ 250 vértices) no FBX para jogos; `-convcol` no Godot | M |

## 4. IA
| Ideia | O que o usuário ganha | Como | Tam. |
|---|---|---|---|
| **IA local (Ollama)** | Funciona sem pagar API | Já suportado via "Compatível com OpenAI"; documentar modelos visão (llava, qwen2.5-vl) | P |
| **Crítica automática** (parcial ✅: nota de fidelidade sem IA no painel Modelo) | A IA olha o resultado e sugere o próximo passo | Render 4 vistas → LLM visão compara com a referência → sugestão no chat | M |
| **Loop "até ficar parecido"** | Menos tentativa manual | Gerar N sementes, IA escolhe a mais fiel (IoU + nota da IA) | M |
| **Lote a partir de lista** (parcial ✅: várias imagens de uma vez) | 20 props de uma vez | Colar lista de textos → um job por linha com o mesmo preset | P |
| ~~Estilo consistente~~ ✅ | Todos os assets do jogo com o mesmo visual | Feito: "Estilo do projeto" nos Ajustes, somado a toda criação por texto | P |

## 5. Robustez
- Testes de ponta a ponta com IA simulada (servidor local OpenAI-compatível) na suíte.
- Limpeza de jobs antigos com confirmação (espaço em disco).
- Retomar job após reiniciar o servidor a partir do último estágio concluído.
- Aviso quando a imagem tem várias pessoas/objetos (o 3D espera um só).

## Recomendação para a próxima rodada
1. **Crítica automática / loop "até ficar parecido"** — a IA compara 4 vistas com a referência.
2. **Várias vistas de entrada** — quem já tem frente e costas desenhadas projeta as duas.
3. **Animação "morrer" e importar Mixamo/BVH** — completam o pacote de animações.

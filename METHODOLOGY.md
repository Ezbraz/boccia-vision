# Metodologia experimental — Boccia Vision 01 (V01)

**Trabalho:** Boccia Vision: análise da contribuição de dados sintéticos para a detecção de bolas de bocha paralímpica.

**Escopo:** protocolo experimental definitivo do artigo, documentado em 13/12/2026. Esta revisão substitui o planejamento de 22/11/2026. Os números e parâmetros descrevem o V01, não o piloto nem propostas posteriores.

## 1. Questão de pesquisa e desenho experimental

Investigar como a composição dos dados de treinamento (real, sintética ou híbrida) afeta a detecção genérica de bolas de bocha paralímpica e como esse desempenho varia com o aumento de dados e entre sementes de treinamento. A comparação mantém a arquitetura YOLO26s, o número de imagens de treino, as divisões de dados, os parâmetros comuns e os conjuntos de avaliação fixos.

O artigo analisa a taxonomia **Generic**, na qual as bolas azuis, vermelhas e brancas são reunidas na classe `ball`. O suporte à taxonomia Color permanece no código quando implementado, mas não constitui resultado do artigo. Homografia, rastreamento, medição de distâncias e determinação da bola vencedora não integram o escopo experimental.

| Fator | Níveis |
| --- | --- |
| Composição | Real, sintética e híbrida balanceada |
| Aumento de dados | Desativado (`off`) e ativado (`on`) |
| Sementes de treinamento | 42, 123, 2026, 13, 18 |
| Semente da divisão | 42, fixa para todas as execuções |
| Arquitetura | YOLO26s |
| Taxonomia analisada | Generic |

Total: **3 × 2 × 5 = 30 modelos Generic**. Os quatro testes produzem 120 combinações modelo–teste. A repetição com cinco sementes mensura a variabilidade do treinamento sobre a mesma divisão; não equivale à validação cruzada nem a cinco divisões independentes.

## 2. Dados e anotação

O acervo real combina frames de vídeos de partidas e imagens capturadas localmente. O acervo sintético reúne cenas produzidas com modelos de quadra e bolas em SketchUp, Blender e Lumion, incluindo imagens de bolas isoladas. Os ambientes sintéticos variam a aparência, a câmera e a disposição das bolas, sem pressupor independência geométrica entre todas as famílias de cenas.

As caixas delimitadoras foram anotadas manualmente no Roboflow segundo um protocolo comum aos dados reais e sintéticos. Incluem-se bolas reconhecíveis, inclusive pequenas, parcialmente ocluídas, cortadas nas bordas ou fora da quadra; a caixa delimita a parte visível. Objetos indistinguíveis do fundo não são anotados. Não foi imposto um tamanho mínimo formal. A exportação não incorpora aumento de dados nem redimensionamento experimental no Roboflow. A conversão para Generic preserva as caixas e reúne as classes de cor.

As entradas históricas esperadas pelas rotinas são:

```text
data/roboflow/
├── real_v01/
│   ├── images/
│   └── real_v01_yolo26_labels.zip
└── synthetic_v01/
    ├── images/
    └── synthetic_v01_yolo26_labels.zip
```

As anotações originais e as imagens devem ser preservadas. O clone Git não contém esses acervos. A disponibilidade pública e os direitos de redistribuição não são inferidos da existência do código.

## 3. Auditoria, divisão e composição dos conjuntos

O script `scripts/audit_boccia_v01.py` inventaria imagens, anotações e grupos, registra dimensões e hashes e identifica duplicatas e candidatos a similaridade perceptual. As decisões de procedência e similaridade são insumos da preparação; a similaridade automatizada, por si só, não comprova independência semântica. O script `fix_cristina_filenames.py` registra a correção histórica de 48 nomes afetados pela codificação do rclone; não deve ser reaplicado automaticamente a um acervo já corrigido.

A preparação `scripts/prepare_experiment_v01.py` fixa a semente 42, separa grupos por procedência, seleciona as imagens dos treinamentos e materializa a estrutura `data/processed/experiment_v01_seed42/`. As decisões sobre independência e a exceção de aparência devem ser confirmadas antes da materialização (`--apply --confirm-provenance`). O manifesto de referência é [`experiments/v01/boccia_v01_split_seed42.csv`](experiments/v01/boccia_v01_split_seed42.csv).

### 3.1. Divisão do acervo

| Papel | Imagens | Instâncias anotadas |
| --- | ---: | ---: |
| Pool elegível para treinamento | 736 | 9.128 |
| Validação comum | 125 | 1.006 |
| Teste real | 123 | 711 |
| Teste da partida local | 113 | 763 |
| Teste sintético | 49 | 1.809 |
| Teste de variação de aparência | 60 | 1.166 |
| **Total** | **1.206** | **14.583** |

| Treinamento | Imagens reais | Imagens sintéticas | Total de imagens | Instâncias anotadas |
| --- | ---: | ---: | ---: | ---: |
| Real | 240 | 0 | 240 | 2.004 |
| Sintético | 0 | 240 | 240 | 4.916 |
| Híbrido | 120 | 120 | 240 | 3.466 |

O híbrido utiliza subconjuntos dos treinamentos real e sintético. As três composições não são conjuntos disjuntos: seus totais não devem ser somados como se fossem imagens únicas. O balanceamento controla o número de imagens, não o número de instâncias anotadas nem a distribuição de tamanhos, densidade ou cenários.

### 3.2. Grupos congelados

Os identificadores abaixo são os do código de preparação e do manifesto; preservá-los para rastreabilidade.

| Domínio | Grupo | Papel |
| --- | --- | --- |
| Real | `court1` | Validação |
| Real | `hk_court1_trecho` | Pool |
| Real | `sp2026_day06_pairs_teams` | Pool |
| Real | `paris2024_cristina_bc2` | Teste real |
| Real | `stephen_mcguire_bc4` | Teste real |
| Real | `local_p1_p2_same_match` | Teste da partida local |
| Sintético | `blender_onlyBalls` | Pool |
| Sintético | `lumion_court01`, `lumion_court02`, `lumion_court04`, `lumion_court05` | Pool |
| Sintético | `lumion_court06` | Validação |
| Sintético | `lumion_court07` | Teste sintético |
| Sintético | `lumion_court03` | Teste de variação de aparência |

O teste real (`test_real`) utiliza partidas externas reservadas. O teste da partida local (`test_p1p2`) reúne trechos P1 e P2 de uma mesma partida, não duas partidas independentes. O teste sintético (`test_synthetic`) utiliza o grupo reservado Court 07. O teste de variação de aparência (`test_blue`) utiliza Court 03, que compartilha geometria e layouts com outras cenas sintéticas; é uma avaliação complementar de mudança de aparência, não um teste espacial plenamente independente (OOD). O manifesto registra essa exceção.

A divisão, a validação e os testes são fixos entre as composições e sementes. Os testes não são utilizados para selecionar hiperparâmetros, épocas ou limiares individuais.

## 4. Treinamento

A rotina `scripts/train_experiment_v01.py` treina os modelos a partir de `yolo26s.pt`, registra as configurações por execução e conserva `best.pt`, `last.pt`, `results.csv` e os registros de conclusão. O ambiente histórico utiliza Python 3.12.10, Ultralytics 8.4.216, PyTorch 2.15.0+cu132 e GPU NVIDIA GeForce GTX 1660 SUPER. O script verifica as versões de Ultralytics e PyTorch.

| Parâmetro | Valor |
| --- | --- |
| Resolução (`imgsz`) | 960 |
| Batch | 2 |
| Épocas máximas | 120 |
| Patience | 20 |
| Otimizador | AdamW |
| `lr0` | 0,001 |
| `lrf` | 0,01 |
| `weight_decay` | 0,0005 |
| `warmup_epochs` | 3 |
| AMP | Desativado |
| Modo determinístico | Ativado |
| `workers` | 0 |
| `multi_scale` | 0 |
| Pré-treinamento | Ativado |
| `cos_lr` | Desativado |

As configurações completas são preservadas no código e nos registros de cada execução. O número efetivo de épocas pode variar em função da parada antecipada. As avaliações utilizam o checkpoint `best.pt` da execução original, sem retreinamento ou seleção pelo teste. Nos resumos das curvas de treinamento, a época de pico é identificada pelo maior mAP50–95 de validação registrado, tomando a primeira ocorrência em caso de empate; não se deve confundir esse resumo com uma seleção retrospectiva de pesos no teste.

### 4.1. Aumento de dados

| Parâmetro | OFF | ON |
| --- | ---: | ---: |
| `hsv_s` | 0 | 0,15 |
| `hsv_v` | 0 | 0,25 |
| `degrees` | 0 | 5 |
| `translate` | 0 | 0,05 |
| `scale` | 0 | 0,15 |
| `fliplr` | 0 | 0,50 |

Os demais parâmetros explicitamente controlados (`hsv_h`, `shear`, `perspective`, `flipud`, `bgr`, `mosaic`, `mixup`, `cutmix`, `copy_paste`) são zerados nos dois regimes. Não são utilizadas transformações Albumentations personalizadas. OFF significa desativação das transformações especificadas pelo protocolo; não significa ausência das operações necessárias de pré-processamento da rede. As transformações ON são aplicadas no treinamento, não nos testes.

## 5. Avaliação e auditorias

### 5.1. Avaliação convencional

`scripts/evaluate_experiment_cpu.py` avalia os checkpoints originais nos quatro testes, com CPU, resolução 960, batch 2, duas threads por padrão, `workers=0`, precisão de ponto flutuante padrão (`half=False`) e sem aumento de dados na inferência. A avaliação convencional utiliza a API de validação da Ultralytics e registra suas métricas originais, sem substituir os resultados do treinamento.

O mAP50 resume a precisão média para IoU 0,50; o mAP50–95 agrega a precisão média nos limiares de IoU de 0,50 a 0,95, em incrementos de 0,05. O mAP decorre da curva precisão–recall, não da escolha posterior de um único limiar individual de confiança. A confiança mínima de coleta, o limite de detecções e as demais opções de pós-processamento podem influenciar a avaliação; não se afirma invariância a esses parâmetros.

### 5.2. Determinação do limiar de validação

`scripts/audit_confidence_experiment_v01.py` determina, para cada modelo, um limiar individual a partir da curva F1 do conjunto de validação. Parte-se da confiança mínima 0,001; utiliza-se a curva média F1, suavizada pela função `smooth` da Ultralytics (fator 0,1). Seleciona-se o primeiro máximo da curva suavizada e aplica-se o piso de 0,001. O pico suavizado orienta a escolha do limiar, não substitui o F1 recalculado das contagens nesse limiar.

Os limiares fixos investigados são 0,001; 0,10; 0,25; 0,50 e 0,75, além do limiar individual. Os valores da validação são preservados e usados sem ajuste nos quatro testes. O termo editorial **com limiar de validação** corresponde aos identificadores históricos `operational`, `optimal` e `F1_op` quando utilizados nesse sentido. Os nomes internos e os artefatos originais não são renomeados retroativamente.

### 5.3. Auditoria independente

`scripts/audit_confidence_independent_v01.py` realiza uma inferência por combinação modelo–teste e recalcula métricas e registros detalhados a partir das mesmas predições pós-processadas. Configuração: CPU, duas threads por padrão, resolução 960, batch 2, confiança mínima 0,001, IoU de supressão 0,70 quando aplicável e `max_det=300`. O IoU de supressão não é o IoU de associação com a anotação.

No pareamento Generic (`ultralytics_8_4_216_confidence_greedy_v1`), conservam-se as predições com confiança estritamente superior ao limiar. Processam-se as candidatas em ordem decrescente de confiança, com ordenação estável em empates. Cada predição é associada à anotação ainda disponível de maior IoU, se esse IoU for estritamente superior a 0,50. Cada anotação e cada predição podem integrar no máximo um par. O script também confere as contagens contra a implementação nativa prevista. Predições não associadas são falsos positivos; anotações não associadas são falsos negativos.

As métricas em um limiar são:

- Precisão = TP / (TP + FP).
- Recall = TP / (TP + FN).
- F1-score = 2TP / (2TP + FP + FN).

Denominadores nulos são tratados conforme as rotinas implementadas. O F1 calculado no teste com limiar de validação não corresponde necessariamente ao máximo F1 possível naquele teste. Não se escolhe o limiar usando os rótulos do teste.

A matriz completa possui 120 combinações modelo–teste. Para cinco limiares fixos e um individual, há 720 combinações previstas modelo–teste–limiar (preservando o significado de eventuais coincidências numéricas entre limiares). Os resultados são registrados por modelo, teste, limiar e imagem.

### 5.4. Comparação complementar de validação em CPU

`scripts/audit_validation_cpu_comparison_v01.py` reavalia a validação dos checkpoints Generic para comparar os registros originais com os resultados em CPU. Essa auditoria não é um novo treinamento nem substitui retroativamente os resultados originais. Seus resultados históricos estão preservados em [`experiments/v01/audits/validation_cpu_comparison_v01.zip`](experiments/v01/audits/validation_cpu_comparison_v01.zip). A recuperação das predições usa `recover_predictions_v01.py` e `recover_predictions_batch_v01.py`, conferindo a procedência e a concordância com a auditoria de referência.

## 6. Análises e interpretação

Os scripts `generate_dataset_analysis_v01.py`, `generate_analysis_v01.py` e `generate_extended_analysis_v01.py` produzem caracterização dos conjuntos, comparações entre composições, análise de aumento de dados, generalização, objetos pequenos, localização espacial e exemplos qualitativos. A análise de tamanho utiliza a medida definida pelas rotinas no espaço de referência de 960 px, com faixas até 8, de 8 a 16, de 16 a 32 e acima de 32 px na auditoria independente (limites superiores inclusivos, exceto a última faixa aberta). Não se deve misturar essas faixas com os intervalos de outras representações sem verificar suas convenções.

As comparações agregadas apresentam a média e o desvio-padrão entre cinco sementes. A análise do efeito do aumento de dados utiliza diferenças ON − OFF pareadas pela mesma composição, semente e teste, expressas em pontos percentuais quando as métricas são apresentadas em porcentagem. Análises de localização consideram as detecções corretamente pareadas, com comparação de pares comuns quando aplicável, usando IoU e erro de centro no espaço da imagem. Os erros em pixels não representam distâncias físicas na quadra.

As fichas individuais (`generate_model_cards.py`) preservam o vínculo com os identificadores computacionais e com as matrizes originais transcritas. Os exportadores e a rotina histórica de correção da Figura 02 atuam sobre representações derivadas; não alteram os pesos nem os resultados medidos.

A interpretação é condicionada à amostra de partidas, ambientes, câmera, densidade de bolas e distribuição de tamanhos disponível. O balanceamento por imagem não controla a quantidade de bolas anotadas; a variabilidade entre sementes não mensura a variabilidade de novas amostras independentes. A comparação é experimental e descritiva: não implica superioridade universal de uma composição nem demonstra significância estatística sem um teste específico. Em particular, `test_blue` não demonstra generalização espacial independente.

## 7. Rastreabilidade e reprodução

| Artefato | Localização |
| --- | --- |
| Manifesto congelado | `experiments/v01/boccia_v01_split_seed42.csv` |
| Matrizes originais transcritas | `experiments/v01/generic_original_confusion_matrices.csv` |
| Auditoria complementar histórica | `experiments/v01/audits/validation_cpu_comparison_v01.zip` |
| Dados processados locais | `data/processed/experiment_v01_seed42/` |
| Treinamentos originais locais | `runs/experiment_v01/` |
| Avaliações e análises locais | Subdiretórios específicos de `runs/` |

Os identificadores dos modelos seguem `generic_{real|synthetic|hybrid}_aug_{off|on}_seed{semente}`. A divisão congelada, os hashes, os pesos iniciais e finais, o ambiente, as configurações e as saídas originais devem ser preservados. O script `audit_v01_integrity.py` confere a integridade dos artefatos locais e do manifesto. O catálogo [`scripts/README.md`](scripts/README.md) documenta entradas, saídas, opções e ordem de execução; nele também são registradas as diferenças de nomes entre diretórios históricos e padrões atuais.

O arquivo `requirements.txt` é uma lista básica de dependências, não um lockfile do ambiente histórico. A reprodução integral depende do acesso autorizado aos dados e pesos, dos registros intermediários e de ambiente compatível. A aprovação dos testes automatizados não demonstra, isoladamente, a reprodução integral dos resultados científicos. Não recriar resultados ausentes por aproximação, sobrescrever evidências históricas, atualizar dependências indiscriminadamente ou alterar o manifesto para contornar falhas de integridade.

**Base desta revisão:** implementação dos scripts V01 e manifesto experimental versionados no commit `47ca389e8f41e2718dfc61a9b6122b8043a2983f`, complementados pelo protocolo do artigo e pelos registros históricos do projeto. O commit identifica a revisão documental do código consultado; não deve ser interpretado como o commit original de treinamento de todos os modelos.

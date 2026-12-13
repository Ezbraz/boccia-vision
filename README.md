# Boccia Vision

**Experimento Boccia Vision 01 (V01)** — Trabalho de Conclusão de Curso em Ciência da Computação, Universidade Federal da Paraíba (UFPB).

> Análise da contribuição de dados sintéticos para a detecção de bolas de bocha paralímpica.

## Sobre o projeto

O Boccia Vision investiga a contribuição de imagens sintéticas para o treinamento de detectores de bolas de bocha paralímpica. O experimento compara modelos YOLO26s treinados com dados reais, sintéticos e híbridos, considerando a presença ou ausência de aumento de dados e a variabilidade entre sementes de treinamento.

A análise principal do artigo utiliza a taxonomia **Generic**, na qual todas as bolas são representadas por uma única classe. O código conserva suporte à taxonomia Color nas rotinas que a implementam, mas seus resultados não integram a análise principal. Homografia, rastreamento e cálculo de distâncias não fazem parte do escopo experimental deste repositório.

## Desenho experimental

| Composição de treinamento | Imagens | Instâncias anotadas |
| --- | ---: | ---: |
| Real | 240 | 2.004 |
| Sintética | 240 | 4.916 |
| Híbrida (120 reais + 120 sintéticas) | 240 | 3.466 |

Cada composição é avaliada em duas condições: sem aumento de dados e com aumento de dados. As cinco sementes de treinamento são `42`, `123`, `2026`, `13` e `18`, totalizando **30 modelos Generic** (3 × 2 × 5). A semente da divisão dos dados é fixa (`42`), independentemente da semente de treinamento.

O manifesto congelado contém 1.206 imagens e 14.583 instâncias anotadas. Os conjuntos de treinamento são seleções do mesmo pool experimental, e não devem ser somados como conjuntos disjuntos. O conjunto de validação e os quatro testes são compartilhados entre as composições.

| Conjunto | Imagens | Instâncias | Finalidade |
| --- | ---: | ---: | --- |
| Validação | 125 | 1.006 | Seleção de época e determinação do limiar individual de confiança |
| Teste real (`test_real`) | 123 | 711 | Avaliação em imagens reais de partidas externas |
| Teste da partida local (`test_p1p2`) | 113 | 763 | Avaliação em imagens da partida local |
| Teste sintético (`test_synthetic`) | 49 | 1.809 | Avaliação em ambientes sintéticos reservados |
| Teste de variação de aparência (`test_blue`) | 60 | 1.166 | Avaliação complementar de mudança de aparência |

O teste de variação de aparência compartilha geometria e layouts com ambientes sintéticos de origem; portanto, não deve ser interpretado como um teste espacial plenamente independente.

### Configuração de treinamento

| Parâmetro | Valor |
| --- | --- |
| Arquitetura | YOLO26s |
| Resolução de entrada | 960 × 960 |
| Batch size | 2 |
| Épocas máximas | 120 |
| Patience | 20 |
| Otimizador | AdamW |
| Taxa de aprendizado inicial | 0,001 |
| Treinamento determinístico | Ativado |
| AMP | Desativado |

Os parâmetros completos das duas condições de aumento de dados encontram-se em [`scripts/train_experiment_v01.py`](scripts/train_experiment_v01.py). A melhor época é identificada pelo maior mAP50–95 registrado.

### Avaliação

As métricas principais são precisão, recall, F1-score, mAP50 e mAP50–95. Na avaliação experimental final dos testes, precisão, recall e F1-score são calculados com o limiar de confiança individual definido na validação, sem reajustá-lo nos testes. O mAP corresponde à avaliação experimental com confiança inicial de 0,001; não depende da escolha posterior desse limiar individual.

A auditoria independente utiliza CPU, pareamento guloso por confiança e IoU de associação superior a 0,50. As análises complementares investigam generalização, aumento de dados, objetos pequenos, qualidade da localização espacial e exemplos qualitativos. A comparação adicional da validação em CPU é mantida separada dos resultados de teste.

## Organização do repositório

```text
boccia-vision/
├── README.md
├── METHODOLOGY.md
├── AGENTS.md
├── requirements.txt
├── .gitignore
├── docs/                         # Documentação técnica
├── experiments/
│   └── v01/
│       ├── boccia_v01_split_seed42.csv
│       ├── generic_original_confusion_matrices.csv
│       └── audits/               # Registros históricos de auditoria
├── scripts/                      # 14 scripts científicos do V01
├── tests/                        # Testes automatizados
├── data/                         # Dados locais, não fornecidos pelo clone
│   ├── roboflow/
│   │   ├── real_v01/
│   │   └── synthetic_v01/
│   └── processed/
│       └── experiment_v01_seed42/
└── runs/                         # Pesos, avaliações e figuras locais
```

Os caminhos `data/roboflow/`, `data/processed/` e `runs/` são ignorados pelo Git. O clone, por si só, não contém os datasets completos nem os checkpoints necessários para repetir os treinamentos e as avaliações.

## Reprodução experimental

### 1. Ambiente

Clone o repositório e selecione a branch de desenvolvimento do V01:

```powershell
git clone https://github.com/Ezbraz/boccia-vision.git
cd boccia-vision
git switch develop
```

O ambiente histórico de treinamento utiliza Python 3.12.10, Ultralytics 8.4.216 e PyTorch 2.15.0+cu132. O script de treinamento verifica explicitamente as versões de Ultralytics e PyTorch. Para reproduzir os treinamentos, preserve o ambiente original compatível com a GPU e os pesos iniciais `yolo26s.pt`.

Consulte [`requirements.txt`](requirements.txt) para as dependências declaradas. O arquivo é uma lista básica, não um lockfile integral do ambiente histórico; instalar indiscriminadamente versões mais recentes não garante reprodução. PyMuPDF é utilizado na montagem dos apêndices das fichas.

### 2. Dados e integridade

Obtenha, por meio autorizado, as imagens, anotações e demais registros originais do V01. Organize-os nos caminhos locais previstos pelos scripts. Preserve o manifesto congelado e as decisões de auditoria relativas à independência dos conjuntos.

Se os dados processados e os artefatos históricos já estiverem disponíveis, verifique sua integridade antes de reproduzir as análises:

```powershell
.\.venv\Scripts\python.exe scripts/audit_v01_integrity.py
```

Para reconstruir a preparação desde os dados originais, consulte o catálogo dos scripts e os requisitos específicos de procedência. Não substitua o manifesto definitivo nem execute correções históricas automaticamente.

### 3. Pipeline

```mermaid
flowchart TD
    A[Dados originais e auditoria] --> B[Divisões fixas V01]
    B --> C[Treinamento YOLO26s]
    B --> D[Caracterização dos dados]
    C --> E[Avaliação convencional CPU]
    C --> F[Auditoria da validação]
    E --> G[Auditoria independente]
    F --> G
    G --> H[Recuperação de predições]
    G --> I[Fichas e análises comparativas]
    G --> J[Comparação complementar da validação CPU]
    H --> K[Análises estendidas]
    J --> K
    D --> K
    I --> K
```

Os exemplos abaixo são comandos de inspeção ou planejamento, não de retreinamento:

```powershell
.\.venv\Scripts\python.exe scripts/train_experiment_v01.py --mode generic
.\.venv\Scripts\python.exe scripts/evaluate_experiment_cpu.py --mode generic --seeds 42 123 2026 13 18 --tests test_real test_p1p2 test_synthetic test_blue
.\.venv\Scripts\python.exe scripts/generate_model_cards.py --mode generic --dry-run
```

O fluxo detalhado, os caminhos de entrada e saída e as opções de cada rotina estão no [catálogo dos scripts](scripts/README.md). Consulte-o antes de executar etapas que gravam dados. Para reproduzir figuras e tabelas, priorize os artefatos originais já auditados em vez de retreinar os modelos.

### 4. Testes automatizados

No ambiente configurado do projeto, execute:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests
```

Os testes cobrem partes da leitura, validação, auditoria, recuperação de predições e geração de representações. Sua aprovação não substitui a auditoria dos dados e resultados científicos originais.

## Rastreabilidade

- [Manifesto congelado do V01](experiments/v01/boccia_v01_split_seed42.csv): imagens, grupos, divisões, seleção de treinamento e hashes.
- [Transcrição das matrizes de confusão originais Generic](experiments/v01/generic_original_confusion_matrices.csv).
- [Diretório de registros de auditoria](experiments/v01/audits/).
- [Catálogo dos scripts](scripts/README.md): entradas, saídas, ordem de execução e precauções.

Cada execução possui um identificador computacional estável, por exemplo `generic_real_aug_off_seed123`. As fichas individuais utilizam o título editorial correspondente em português — **Modelo real sem aumento de dados - Semente 123** — sem alterar o identificador ou os registros experimentais. O gerador de fichas utiliza o padrão editorial V04, com numeração fixa e marcadores de navegação no apêndice.

## Disponibilidade e uso dos dados

A disponibilização do código não implica autorização para redistribuir imagens, vídeos, anotações ou pesos associados ao estudo. O acesso aos dados e artefatos deve respeitar as permissões de seus titulares. Este README não atribui uma licença de software ou de dados não formalizada no projeto.

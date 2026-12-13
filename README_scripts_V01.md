# Scripts — Boccia Vision 01

Este diretório reúne os 18 scripts do experimento V01 de detecção de bolas de bocha paralímpica. O fluxo cobre preparação dos dados, treinamento, avaliação independente, auditoria, recuperação de predições e produção de representações científicas.

O artigo analisa **30 modelos Generic**: três composições de treinamento (real, sintética e híbrida), duas condições de aumento de dados e cinco sementes (42, 123, 2026, 13 e 18). O código também mantém o suporte a Color onde implementado; esse suporte não implica que os resultados Color façam parte do artigo.

## 1. Convenções de execução

Execute os comandos a partir da raiz do repositório. Os exemplos usam PowerShell e o ambiente virtual `.venv`:

```powershell
.\.venv\Scripts\python.exe scripts/train_experiment_v01.py --help
```

Consulte `--help` antes de executar uma rotina. Nos scripts que oferecem `--dry-run` ou exigem `--run` / `--apply`, faça primeiro a verificação sem execução. Não aplique correções históricas automaticamente a um conjunto já validado.

O diretório `runs/` e os datasets locais não são fornecidos pelo clone Git. É necessário obter os artefatos originais por meio autorizado. Preserve o manifesto versionado, os pesos, os registros de treinamento e os hashes de origem. Não modifique arquivos científicos somente para fazer um comando passar.

## 2. Catálogo dos scripts

### 2.1. Preparação e integridade dos dados (4)

| Script | Responsabilidade | Entradas principais | Saídas principais |
|---|---|---|---|
| [`audit_boccia_v01.py`](audit_boccia_v01.py) | Inventário e auditoria dos dados reais e sintéticos; identificação de duplicidades e similaridades | `data/roboflow/real_v01/`, `data/roboflow/synthetic_v01/` | `data/processed/audit_v01/`: inventário, candidatos a similaridade, grupos de duplicatas e relatório |
| [`fix_cristina_filenames.py`](fix_cristina_filenames.py) | Correção histórica dos nomes de 48 imagens Cristina afetados pela codificação do rclone | Inventário da auditoria V01 e imagens reais originais | Nomes corrigidos somente com `--apply`; prévia sem esse argumento |
| [`prepare_experiment_v01.py`](prepare_experiment_v01.py) | Materialização das divisões fixas com semente 42 e das três composições | Relatórios da auditoria e ZIPs originais de anotações YOLO | `data/processed/experiment_v01_seed42/`, com manifesto, imagens, labels e YAMLs |
| [`audit_v01_integrity.py`](audit_v01_integrity.py) | Verificação de integridade do experimento congelado | Manifesto versionado, dados processados, arquivos de anotação e registros de execução | Diagnóstico de integridade no terminal |

### 2.2. Treinamento e avaliação (2)

| Script | Responsabilidade | Entradas principais | Saídas principais |
|---|---|---|---|
| [`train_experiment_v01.py`](train_experiment_v01.py) | Treinamento YOLO26s com configurações e divisões controladas; oferece também estágio de avaliação | YAMLs processados, pesos iniciais, manifesto | `runs/experiment_v01/`: checkpoints, histórico, configurações e registros por execução |
| [`evaluate_experiment_cpu.py`](evaluate_experiment_cpu.py) | Avaliação independente convencional em CPU dos modelos concluídos | Checkpoints, quatro conjuntos de teste e manifesto | `runs/evaluation_cpu_v01/`, incluindo `summary_tests_cpu.csv` |

### 2.3. Auditoria de métricas (3)

| Script | Responsabilidade | Entradas principais | Saídas principais |
|---|---|---|---|
| [`audit_confidence_experiment_v01.py`](audit_confidence_experiment_v01.py) | Auditoria da validação por confiança; determinação do limiar individual com base na curva F1 suavizada | Modelos Generic e conjunto de validação | `runs/confidence_audit_v01/<lote>/`: CSVs de métricas, curvas, matrizes e metadados |
| [`audit_confidence_independent_v01.py`](audit_confidence_independent_v01.py) | Auditoria independente corrigida, com pareamento guloso por confiança e limiar definido na validação | CSVs da validação, resumo da avaliação CPU, modelos e testes | Auditoria por modelo e teste: métricas, matrizes, registros por imagem, localização e tamanho dos objetos |
| [`audit_validation_cpu_comparison_v01.py`](audit_validation_cpu_comparison_v01.py) | Comparação complementar da validação original com nova validação CPU | Modelos, dados de validação, limiares consolidados e referências de auditoria | `runs/validation_cpu_comparison_v01/`, com `validation_cpu_summary.csv`, comparação e cobertura |

Os identificadores internos históricos, como `operational`, `validation_optimal` e `precision_at_conf`, são preservados por compatibilidade. Na apresentação científica, as métricas são descritas como calculadas **com limiar de validação**. O limiar não deve ser reajustado nos testes independentes.

### 2.4. Recuperação de predições (2)

| Script | Responsabilidade | Entradas principais | Saídas principais |
|---|---|---|---|
| [`recover_predictions_v01.py`](recover_predictions_v01.py) | Recuperação e conferência de predições para modelos e testes selecionados | Auditoria independente corrigida, limiares, checkpoints e resumo CPU | Por padrão, `runs/predictions_recovery_v01/` |
| [`recover_predictions_batch_v01.py`](recover_predictions_batch_v01.py) | Consolidação e recuperação em lote de predições Generic, com verificação de procedência | Referências de auditoria e, quando utilizado, lote piloto de recuperação | `runs/prediction_recovery_v01/` |

O “piloto” de recuperação de predições é uma etapa técnica do V01, não o experimento piloto de treinamento removido do repositório. Seus parâmetros e caminhos permanecem válidos.

### 2.5. Análises e representações científicas (7)

| Script | Responsabilidade | Entradas principais | Saídas principais |
|---|---|---|---|
| [`generate_dataset_analysis_v01.py`](generate_dataset_analysis_v01.py) | Caracterização visual e quantitativa dos conjuntos de dados, incluindo tamanhos de objetos | Manifesto versionado e imagens/labels originais e processados | `runs/dataset_analysis_v01/<geração>/` |
| [`generate_model_cards.py`](generate_model_cards.py) | Fichas A4 individuais e apêndice com identificação em português, numeração fixa e navegação PDF (layout editorial V04) | Histórico de treino, manifesto, auditorias e transcrição das matrizes originais | `runs/model_cards_v01/<geração>/`: PDF, PNG, apêndice e registros de rastreabilidade |
| [`generate_analysis_v01.py`](generate_analysis_v01.py) | Análise comparativa de desempenho, métricas e curvas | Histórico, manifesto e auditorias | `runs/analysis_v01/<geração>/` |
| [`generate_extended_analysis_v01.py`](generate_extended_analysis_v01.py) | Análises complementares de aumento de dados, generalização, localização, objetos pequenos e exemplos qualitativos | Resultados e auditorias, predições recuperadas e insumos adicionais conforme a representação | `runs/extended_analysis_v01/<geração>/` |
| [`export_representations_review.py`](export_representations_review.py) | Empacotamento das representações para revisão, preservando PDFs originais | Gerações existentes de análises e fichas | `runs/review_exports/<geração>/`: ZIPs e manifestos de exportação |
| [`export_presentation_figures_v01.py`](export_presentation_figures_v01.py) | Seleção e empacotamento de figuras para apresentação/impressão | Pastas de análises geradas | `runs/presentation_v01/Boccia_Vision_Generic_V01_Figuras_Impressao.zip` por padrão |
| [`corrigir_figura_02.py`](corrigir_figura_02.py) | Correção histórica do pacote de impressão da Figura 02 | ZIP de impressão e PDF de referência de uma geração específica | Novo ZIP com sufixo `_CORRIGIDO`, sem substituir o original |

O último script depende de um caminho datado de uma geração anterior; não é necessário para gerar novas análises. As opções `--pilot` e `--revision-pilot` dos geradores são modos de amostragem gráfica do próprio V01.

## 3. Ordem lógica de reprodução

```mermaid
flowchart TD
    A[Dados originais V01] --> B[Auditoria e preparação]
    B --> C[Manifesto e dados processados]
    C --> D[Treinamento YOLO26s]
    C --> E[Caracterização dos datasets]
    D --> F[Avaliação convencional CPU]
    D --> G[Auditoria da validação]
    F --> H[Auditoria independente corrigida]
    G --> H
    H --> I[Recuperação de predições]
    H --> J[Comparação complementar da validação CPU]
    H --> K[Fichas e análises comparativas]
    I --> L[Análises estendidas]
    J --> L
    E --> L
    K --> L
    L --> M[Exportação das representações]
```

### 3.1. Dados

Exemplos de inspeção e planejamento:

```powershell
.\.venv\Scripts\python.exe scripts/audit_boccia_v01.py --help
.\.venv\Scripts\python.exe scripts/prepare_experiment_v01.py
.\.venv\Scripts\python.exe scripts/audit_v01_integrity.py
```

A auditoria dos dados gera relatórios quando executada. A preparação efetiva requer `--apply` e confirmação de procedência (`--confirm-provenance`), além dos insumos e decisões de revisão previamente validados. A reprodução deve conferir o manifesto gerado com o manifesto congelado `experiments/v01/boccia_v01_split_seed42.csv`. Não sobrescreva a divisão definitiva.

### 3.2. Treinamento e avaliação

Os comandos abaixo apenas planejam a execução; acrescente `--run` somente quando for necessário reproduzir um resultado e os insumos tiverem sido conferidos.

```powershell
.\.venv\Scripts\python.exe scripts/train_experiment_v01.py --mode generic
.\.venv\Scripts\python.exe scripts/evaluate_experiment_cpu.py --mode generic --seeds 42 123 2026 13 18 --tests test_real test_p1p2 test_synthetic test_blue
.\.venv\Scripts\python.exe scripts/audit_confidence_experiment_v01.py --seeds 42 123 2026 13 18
```

A avaliação CPU utiliza por padrão somente a semente 42 e os dois testes reais; a seleção explícita acima abrange os quatro testes e as cinco sementes. Os comandos não devem ser usados para retreinar modelos já concluídos apenas para reproduzir tabelas e figuras.

### 3.3. Auditoria e recuperação

As rotinas posteriores esperam os registros originais ou consolidados da validação. O caminho utilizado no fluxo documentado é `runs/confidence_audit_v01/validation_thresholds_generic_v01.csv`. O gerador da auditoria de validação grava lotes com `summary_confidence.csv`; não confunda esses arquivos brutos (que podem conter vários limiares por modelo) com a referência consolidada. Se esta referência não estiver disponível, interrompa a reprodução até recuperar ou validar sua consolidação.

```powershell
.\.venv\Scripts\python.exe scripts/audit_confidence_independent_v01.py --validation-csv runs/confidence_audit_v01/validation_thresholds_generic_v01.csv --output runs/confidence_audit_independent_v01_greedy
.\.venv\Scripts\python.exe scripts/recover_predictions_batch_v01.py --dry-run
.\.venv\Scripts\python.exe scripts/audit_validation_cpu_comparison_v01.py --dry-run
```

A auditoria independente tem um nome de saída padrão diferente (`confidence_audit_independent_v01_confidence_greedy`). O comando acima informa explicitamente o diretório `confidence_audit_independent_v01_greedy` esperado pelos consumidores do V01. Não misture resultados com algoritmos de pareamento diferentes nem substitua registros auditados. As rotinas anteriores verificam procedência e podem recusar saídas incompatíveis.

A auditoria complementar de validação CPU está arquivada em `experiments/v01/audits/validation_cpu_comparison_v01.zip`. Preserve esse registro histórico. Para reproduzir as análises a partir dele, utilize uma cópia local conferida; a simples movimentação do ZIP não altera os caminhos de entrada dos scripts.

### 3.4. Análises e fichas

Prévia das entradas e saídas, sem gerar figuras:

```powershell
.\.venv\Scripts\python.exe scripts/generate_dataset_analysis_v01.py --dry-run
.\.venv\Scripts\python.exe scripts/generate_analysis_v01.py --mode generic --dry-run
.\.venv\Scripts\python.exe scripts/generate_model_cards.py --mode generic --dry-run
.\.venv\Scripts\python.exe scripts/generate_extended_analysis_v01.py --mode generic --gap-validation-csv runs/validation_cpu_comparison_v01/validation_cpu_summary.csv --dry-run
```

Para gerar as representações, retire `--dry-run` após conferir a cobertura dos dados. Para o apêndice Generic completo, são esperadas 30 fichas e duas páginas iniciais. Os nomes de arquivos e identificadores computacionais são mantidos mesmo quando os títulos editoriais estão em português. As análises qualitativas completas podem exigir as predições recuperadas e a seleção original aprovada.

### 3.5. Exportação e verificação

```powershell
.\.venv\Scripts\python.exe scripts/export_presentation_figures_v01.py --dry-run
.\.venv\Scripts\python.exe -m unittest discover -s tests
```

`export_representations_review.py` é uma rotina de exportação de gerações existentes, não uma etapa de inferência. Consulte seu código antes de executar: a seleção de gerações e a configuração de saída são definidas nele.

## 4. Rastreabilidade

- Manifesto congelado: [`../experiments/v01/boccia_v01_split_seed42.csv`](../experiments/v01/boccia_v01_split_seed42.csv).
- Transcrição conferida das matrizes originais: [`../experiments/v01/generic_original_confusion_matrices.csv`](../experiments/v01/generic_original_confusion_matrices.csv).
- Arquivo histórico de validação CPU: [`../experiments/v01/audits/validation_cpu_comparison_v01.zip`](../experiments/v01/audits/validation_cpu_comparison_v01.zip).
- Artefatos locais: `data/roboflow/`, `data/processed/` e `runs/`.
- Ambiente histórico: Ultralytics 8.4.216 e PyTorch 2.15.0+cu132 para o treinamento; consulte os registros e requisitos do ambiente antes de instalar ou atualizar dependências. A montagem dos apêndices V04 utiliza PyMuPDF.

Mantenha nomes de scripts, IDs de execução, esquemas dos CSVs e caminhos históricos até que uma mudança de estrutura seja auditada e testada. A organização documental não modifica o protocolo científico nem os resultados.

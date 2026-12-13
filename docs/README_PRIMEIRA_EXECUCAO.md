# Guia de reprodução — Boccia Vision V01

## 1. Escolha o objetivo

- **Inspeção do código e testes unitários:** obtenha o repositório e instale as dependências compatíveis.
- **Reprodução de tabelas, figuras e fichas:** recupere os artefatos históricos e execute os geradores; não é necessário retreinar apenas para gerar representações.
- **Reexecução experimental:** requer os dados originais, as divisões congeladas, os pesos iniciais, o ambiente histórico e hardware compatível. Use um clone de trabalho separado, preservando o histórico original.

As instruções abaixo foram preparadas pela leitura do código. Não são uma certificação de execução em uma máquina nova.

## 2. Ambiente

Exemplos para Windows/PowerShell, a partir da raiz do projeto. Para um clone novo:

```powershell
git clone -b develop https://github.com/Ezbraz/boccia-vision.git
cd boccia-vision
git rev-parse HEAD
py -3.12 -m venv .venv
```

O ambiente histórico de treinamento utilizou Python 3.12.10, Ultralytics 8.4.216 e PyTorch 2.15.0+cu132. O treinamento exige GPU CUDA e usa `device=0`, sem AMP. A avaliação independente final usa CPU. A disponibilidade de builds de PyTorch e as dependências CUDA devem ser verificadas para o sistema utilizado. O `requirements.txt` atual não é um lockfile completo; não instale versões novas por conveniência sobre o ambiente histórico.

Prefira recuperar o inventário de dependências do ambiente original (`pip freeze`) e as instruções de instalação correspondentes ao build histórico. Em ambiente novo, instale as dependências compatíveis sem alterar o ambiente original. Confira:

```powershell
.\.venv\Scripts\python.exe --version
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -c "import torch, ultralytics, cv2; print(torch.__version__, ultralytics.__version__, cv2.__version__); print(torch.cuda.is_available())"
.\.venv\Scripts\python.exe -c "import numpy, pandas, matplotlib, PIL, yaml, pymupdf"
```

A montagem dos PDFs requer PyMuPDF. Análises opcionais de embeddings podem exigir dependências adicionais e pesos locais. Consulte os imports e os argumentos de cada rotina. Não modifique as verificações de versão para contornar incompatibilidades; registre o bloqueio.

## 3. Dados e manifesto

Obtenha os insumos de acordo com [README_DOWNLOAD_DRIVE.md](README_DOWNLOAD_DRIVE.md). Se já possui o dataset materializado, confira a integridade antes de qualquer execução. Se precisar reconstruí-lo, preserve os relatórios de auditoria e as decisões históricas de revisão. O preparador espera `data/processed/audit_v01/`, os ZIPs de labels e as imagens originais.

```powershell
.\.venv\Scripts\python.exe scripts/audit_boccia_v01.py --help
.\.venv\Scripts\python.exe scripts/prepare_experiment_v01.py
```

A segunda chamada apenas planeja. A materialização em ambiente separado requer `--apply --confirm-provenance`, sendo a confirmação uma declaração de que a procedência dos grupos e a exceção de aparência azul foram efetivamente verificadas. Não confirme sem evidência. O script recusa uma pasta de saída já existente. Compare a divisão reconstruída com o manifesto versionado e não substitua a referência congelada para satisfazer uma checagem.

## 4. Treinamento e avaliação

Os comandos seguintes são planos sem execução de inferência ou treinamento. Para efetivamente executar uma rotina que exige `--run`, acrescente essa opção somente após a revisão dos insumos e da saída. O treinamento requer `yolo26s.pt` compatível com o checkpoint inicial histórico e a estrutura processada padrão.

```powershell
.\.venv\Scripts\python.exe scripts/train_experiment_v01.py --mode generic
.\.venv\Scripts\python.exe scripts/evaluate_experiment_cpu.py --mode generic --seeds 42 123 2026 13 18 --tests test_real test_p1p2 test_synthetic test_blue
.\.venv\Scripts\python.exe scripts/audit_confidence_experiment_v01.py --seeds 42 123 2026 13 18
```

O seletor explícito `--mode generic` restringe o treinamento aos 30 modelos do artigo. A avaliação convencional CPU usa, por padrão, apenas a semente 42 e os dois testes reais: a seleção acima evita essa redução. Preserve `job.json`, `completed.json`, `args.yaml`, `results.csv`, pesos e resumos; os arquivos existentes devem ser validados e não sobrescritos. A avaliação convencional CPU não é equivalente à auditoria de métricas com limiar de validação.

## 5. Auditorias e recuperação de predições

A auditoria da validação gera lotes com `summary_confidence.csv`. A referência consolidada usada pelas etapas posteriores é `runs/confidence_audit_v01/validation_thresholds_generic_v01.csv`. Recupere o arquivo histórico e confira a identidade dos 30 modelos e seus limiares. Se não estiver disponível, documente o bloqueio e valide a consolidação a partir dos lotes originais antes de continuar. Não há aqui um comando automatizado de consolidação verificado.

```powershell
.\.venv\Scripts\python.exe scripts/audit_confidence_independent_v01.py --validation-csv runs/confidence_audit_v01/validation_thresholds_generic_v01.csv --output runs/confidence_audit_independent_v01_greedy
.\.venv\Scripts\python.exe scripts/recover_predictions_batch_v01.py --dry-run
.\.venv\Scripts\python.exe scripts/audit_validation_cpu_comparison_v01.py --dry-run
```

Esses comandos planejam/verificam os insumos. O caminho de saída explícito da auditoria independente é necessário para compatibilidade com os consumidores atuais. A execução real usa `--run` quando pertinente. Não misture auditorias produzidas por critérios de pareamento diferentes. O limiar individual é definido exclusivamente na validação e aplicado aos testes, sem reajuste por teste.

O ZIP `experiments/v01/audits/validation_cpu_comparison_v01.zip` preserva registros históricos da validação complementar em CPU. Para consultar `validation_cpu_summary.csv`, extraia uma cópia em uma pasta temporária ou em uma saída nova, nunca por cima de uma execução existente. Se utilizar outro caminho nas análises estendidas, informe-o explicitamente com `--gap-validation-csv`.

## 6. Gerar resultados editoriais

```powershell
.\.venv\Scripts\python.exe scripts/generate_dataset_analysis_v01.py --dry-run
.\.venv\Scripts\python.exe scripts/generate_analysis_v01.py --mode generic --dry-run
.\.venv\Scripts\python.exe scripts/generate_model_cards.py --mode generic --dry-run
.\.venv\Scripts\python.exe scripts/generate_extended_analysis_v01.py --mode generic --gap-validation-csv runs/validation_cpu_comparison_v01/validation_cpu_summary.csv --dry-run
.\.venv\Scripts\python.exe scripts/export_presentation_figures_v01.py --dry-run
```

Confira a cobertura de modelos e testes, os insumos opcionais exigidos por cada representação e as saídas previstas. Retire `--dry-run` quando a cobertura for suficiente. Algumas rotinas dependem de gerações anteriores ou da seleção qualitativa aprovada; consulte o [catálogo dos scripts](../scripts/README.md). Não utilize opções de cobertura parcial para apresentar resultados como completos. O apêndice Generic completo contém 30 fichas e duas páginas iniciais; o layout editorial V04 não é um novo experimento de treinamento.

## 7. Testes e integridade

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe scripts/audit_v01_integrity.py
```

A auditoria integral é somente leitura e exige os dados brutos, os dois esquemas de dados processados e os registros históricos dos modelos Generic. Os testes unitários não substituem a auditoria. Registre as saídas, códigos de retorno, versões, commit e limitações. Não trate a falta de um arquivo local como sucesso. Consulte [tests/README.md](../tests/README.md).

## 8. Limites da reprodução

O V01 possui divisão fixa por grupos, 240 imagens por composição, validação comum e quatro testes. O teste de variação de aparência compartilha geometria/layouts com outras cenas sintéticas, portanto não representa independência espacial irrestrita. Diferenças de hardware e ambiente podem afetar resultados numéricos. A documentação não comprova equivalência bit a bit de novas execuções; compare-as com os registros originais e preserve a procedência de ambas.

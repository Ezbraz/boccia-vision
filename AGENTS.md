# AGENTS.md — Boccia Vision V01

Instruções para agentes de IA e colaboradores que atuem neste repositório. Revisão de 13/12/2026. O objetivo prioritário é preservar a integridade e a rastreabilidade do experimento científico.

## 1. Escopo e fontes de verdade

- Trabalho: **Boccia Vision: análise da contribuição de dados sintéticos para a detecção de bolas de bocha paralímpica** (TCC, Ciência da Computação, UFPB).
- Repositório: `Ezbraz/boccia-vision`; branch de trabalho: `develop`.
- Leia `README.md`, `METHODOLOGY.md` e `scripts/README.md` antes de intervir. Para detalhes de execução, consulte o código e os argumentos reais de cada script.
- O artigo analisa exclusivamente detecção genérica de bolas (classe `ball`), não homografia, tracking, medição de distâncias ou determinação do vencedor. O suporte a Color existente no código deve ser preservado; não atribua resultados Color ao artigo.
- Diferencie fatos medidos, configurações do código, interpretações, propostas e pendências. Se houver divergência entre documentos, artefatos e código, registre-a e solicite aprovação antes de alterar o protocolo. Nunca ajuste um resultado para que coincida com uma expectativa.

## 2. Protocolo científico congelado

| Fator | Configuração V01 |
| --- | --- |
| Detector | YOLO26s, checkpoint inicial `yolo26s.pt` |
| Composição de treino | `real`, `synthetic`, `hybrid` |
| Tamanho do treino por composição | 240 imagens; híbrido com 120 reais + 120 sintéticas |
| Aumento de dados | `off`, `on`, somente no treino |
| Semente da divisão | 42, fixa em todas as execuções |
| Sementes de treinamento | 42, 123, 2026, 13, 18 |
| Escopo do artigo | 3 × 2 × 5 = 30 modelos Generic |
| Validação comum | 125 imagens |
| Testes | `test_real` (123), `test_p1p2` (113), `test_synthetic` (49), `test_blue` (60) |
| Treinamento | `imgsz=960`, `batch=2`, `epochs=120`, `patience=20`, GPU, `amp=False`, `deterministic=True` |
| Otimizador | AdamW, `lr0=0.001`, `lrf=0.01`, `weight_decay=0.0005`, `warmup_epochs=3` |
| Versões exigidas no script de treino | Ultralytics `8.4.216`, PyTorch `2.15.0+cu132` |

- O regime ON usa `hsv_s=0.15`, `hsv_v=0.25`, `degrees=5`, `translate=0.05`, `scale=0.15`, `fliplr=0.5`; os demais parâmetros de augmentation controlados no script são mantidos em zero. OFF desabilita as transformações controladas; não o descreva como ausência de todo pré-processamento.
- Nunca altere a divisão, os pesos iniciais, os hiperparâmetros, as sementes, a seleção de checkpoint ou os critérios de avaliação do V01 sem autorização explícita. Estudos adicionais devem ter identificação e saídas separadas.
- Não selecione pesos, limiares ou hiperparâmetros pelos resultados dos testes. Preserve o checkpoint `best.pt` de cada treinamento e os registros originais; não confunda a época do pico registrado com uma nova seleção de pesos.
- O teste `test_blue` representa variação de aparência com geometria/layouts compartilhados: não constitui teste espacial OOD totalmente independente. Os trechos P1/P2 pertencem à mesma partida local. Não trate frames correlacionados como replicações independentes.

## 3. Dados e artefatos protegidos

Entradas locais (não incluídas no clone):

```text
data/roboflow/real_v01/images/
data/roboflow/real_v01/real_v01_yolo26_labels.zip
data/roboflow/synthetic_v01/images/
data/roboflow/synthetic_v01/synthetic_v01_yolo26_labels.zip
data/processed/audit_v01/
data/processed/experiment_v01_seed42/
runs/experiment_v01/
```

Arquivos versionados de referência:

- `experiments/v01/boccia_v01_split_seed42.csv` — manifesto congelado (1.206 imagens, 14.583 instâncias); preserve o conteúdo e a codificação originais, inclusive finais de linha.
- `experiments/v01/generic_original_confusion_matrices.csv` — transcrições das matrizes originais; não recalcular ou substituir silenciosamente.
- `experiments/v01/audits/validation_cpu_comparison_v01.zip` — arquivo histórico da auditoria de validação em CPU. Preservar os bytes originais e não confundir a localização versionada com o diretório de trabalho esperado pelos scripts.

O SHA-256 esperado do manifesto deve ser obtido do próprio `scripts/audit_v01_integrity.py`, não recalculado e redefinido para aceitar um arquivo alterado. Compare a cópia processada com a referência. Conserve também hashes de imagens, anotações, pesos, configurações, arquivos de resultados e marcadores de conclusão.

- Não sobrescreva dados brutos, labels, manifesto, resultados, checkpoints ou auditorias já concluídas. Use saídas novas e identificáveis. Não remova dados locais ignorados pelo Git.
- A correção histórica `fix_cristina_filenames.py` é condicional: execute a inspeção primeiro e só aplique se a mesma inconsistência estiver presente e a intervenção for autorizada.
- Mantenha IDs semânticos e geometria das caixas: a conversão Generic unifica classes sem alterar bounding boxes. Preserve a proveniência por partida e família de cena.
- Dados e pesos dependem de acesso autorizado. Não publique vídeos, imagens, credenciais, tokens, chaves ou informações privadas; não atribua licença sem decisão expressa. Respeite `.gitignore` e não force a inclusão de dados e pesos.

## 4. Avaliação, métricas e terminologia

- Use os quatro testes congelados e os mesmos critérios para todos os modelos comparados. A avaliação final convencional é executada em CPU por `evaluate_experiment_cpu.py`; a etapa de avaliação do script de treino não é equivalente por definição.
- A auditoria independente usa CPU, `imgsz=960`, batch 2, limite de 2 threads por padrão, confiança inicial 0.001, IoU de supressão 0.70 quando aplicável e máximo de 300 detecções.
- O limiar individual é derivado exclusivamente do máximo da curva F1 suavizada da validação (fator 0.1, mínimo 0.001). Não o reotimize no teste.
- Na auditoria independente Generic, mantenha as detecções com confiança estritamente maior que o limiar. Associe por ordem decrescente de confiança à referência ainda disponível de maior IoU, exigindo IoU > 0.50; não permita associação duplicada. Preserve o algoritmo `ultralytics_8_4_216_confidence_greedy_v1` e a conferência com a matriz nativa.
- Limiar de validação e limiares fixos (0.001, 0.10, 0.25, 0.50, 0.75) têm papéis distintos. mAP50 e mAP50–95 não são F1 e não devem ser apresentados como calculados no limiar individual escolhido para F1.
- Em texto, tabelas e figuras novos, prefira **com limiar de validação** à nomenclatura operacional. Mantenha nomes internos históricos (`F1_op`, `operational`, `conf_validation_optimal` etc.) quando necessários à compatibilidade.
- Identifique a origem e a unidade das métricas (fração, porcentagem, pontos percentuais, pixels). Preserve valores numéricos, precisão disponível e ordem das sementes. Não substitua valores ausentes por zero sem justificativa do protocolo.
- Compare as cinco sementes usando a mesma divisão. Na análise de augmentation, pareie por composição, teste e semente; informe dispersão e limitações. Não generalize uma vantagem observada para todos os domínios.

## 5. Organização e fluxo de trabalho

- `scripts/`: 18 scripts científicos; mantenha caminhos e interfaces CLI para preservar dependências históricas.
- `tests/`: testes automatizados do pipeline e da produção de artefatos.
- `experiments/v01/`: referências científicas versionadas.
- `docs/`: guias de obtenção dos dados e reprodução.
- `runs/` e dados locais: artefatos gerados, ignorados pelo Git.

Leia o catálogo em `scripts/README.md` antes de executar. O fluxo é auditoria/preparação → treino → validação e avaliação CPU → auditoria independente → recuperação de predições/auditoria complementar → análises, fichas e exportação. Alguns scripts consomem resultados de outros e exigem caminhos de saída específicos: confira os argumentos reais e os marcadores de procedência. O script `corrigir_figura_02.py` é uma correção histórica de apresentação, não etapa obrigatória do experimento.

## 6. Regras para alterações futuras

1. Inspecione `git status --short`, branch, arquivos relevantes e dependências antes de editar. Não reverta alterações do usuário nem descarte trabalho alheio.
2. Faça mudanças pequenas e revisáveis; use `pathlib`, `argparse`, funções testáveis e compatibilidade com Windows/PowerShell. Preserve o comportamento padrão de segurança e a possibilidade de planejamento sem gravação.
3. Consulte `--help`; use dry-run quando disponível. Não inicie treinamento, recuperação em lote, download volumoso, correção de dados ou execução que sobrescreva resultados sem autorização específica.
4. Para alterações científicas, descreva o efeito sobre dados, métricas, comparabilidade e reprodutibilidade; aguarde decisão expressa. Não altere hashes esperados, testes ou verificações para ocultar inconsistências.
5. Registre a revisão Git, versões do ambiente, configuração, sementes, insumos e saídas. Preserve os artefatos originais mesmo quando uma auditoria complementar produzir uma nova versão.
6. Execute os testes pertinentes e, quando os dados e pesos locais estiverem disponíveis, a auditoria de integridade. Relate comandos executados, resultados reais, falhas e validações não realizadas. Não afirme aprovação sem evidência.
7. Não use `git clean`, `git reset --hard`, push forçado, reescrita de histórico ou remoção de branches de backup como parte de manutenção ordinária. Não faça commit, push, release ou tag sem autorização correspondente.
8. Atualize os documentos afetados e descreva o que mudou, preservando a terminologia científica e a distinção entre resultados históricos e novos experimentos.

Verificações locais típicas (raiz do repositório, ambiente original):

```powershell
git status --short
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe scripts/audit_v01_integrity.py
```

A auditoria completa depende dos arquivos originais não versionados; sua ausência em um clone novo não autoriza criar dados fictícios nem modificar os critérios de integridade.

**Princípio central:** preserve a evidência científica antes de otimizar, reorganizar ou estender o software.

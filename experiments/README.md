# Artefatos científicos — Experimento V01

O diretório `v01/` conserva referências versionadas do experimento de detecção genérica de bolas de bocha. Não é uma cópia completa dos dados nem dos resultados locais.

| Artefato | Finalidade |
| --- | --- |
| [`boccia_v01_split_seed42.csv`](v01/boccia_v01_split_seed42.csv) | Manifesto congelado: 1.206 imagens, grupos, papéis, composições, hashes e anotações |
| [`generic_original_confusion_matrices.csv`](v01/generic_original_confusion_matrices.csv) | Transcrição das matrizes originais Generic usada nas fichas individuais |
| [`validation_cpu_comparison_v01.zip`](v01/audits/validation_cpu_comparison_v01.zip) | Registro histórico da auditoria complementar da validação CPU dos 30 modelos Generic; inclui métricas por imagem, matrizes, cobertura e comparação com a validação original |

O SHA-256 esperado do manifesto é `bae97a7124b928d527b4d2be450ae88195dcd56d830d431e2aaee41021cd1609`, conforme `scripts/audit_v01_integrity.py`. Não altere os bytes do manifesto, incluindo terminadores de linha, para padronização editorial.

O ZIP foi movido da raiz para `v01/audits/` durante a organização do repositório. Preserve o pacote original. Contém também arquivos auxiliares históricos de configuração, que não são resultados científicos e não devem ser utilizados como credenciais ou redistribuídos separadamente sem revisão. Os scripts ainda esperam os respectivos arquivos locais em `runs/`; a movimentação do ZIP não altera esses caminhos. Não extraia o pacote sobre uma auditoria já existente.

O Git preserva as referências textuais e o arquivo de auditoria acima. Imagens originais, dados processados, pesos e demais execuções permanecem fora do Git. Consulte [a metodologia](../METHODOLOGY.md) e [o guia de reprodução](../docs/README_PRIMEIRA_EXECUCAO.md).

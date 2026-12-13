# Testes automatizados — Boccia Vision V01

A suíte usa `unittest` e contém sete módulos de testes:

| Módulo | Área |
| --- | --- |
| `test_audit_confidence_independent_v01.py` | Pareamento por confiança e métricas da auditoria independente |
| `test_audit_validation_cpu_comparison_v01.py` | Auditoria complementar de validação CPU |
| `test_generate_analysis_v01.py` | Análises comparativas |
| `test_generate_dataset_analysis_v01.py` | Caracterização dos datasets |
| `test_generate_extended_analysis_v01.py` | Análises estendidas e validação de insumos |
| `test_generate_model_cards.py` | Fichas individuais e exportação de representações |
| `test_recover_predictions_batch_v01.py` | Recuperação e consolidação em lote |

Execute na raiz do repositório, com o ambiente compatível:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

A suíte importa bibliotecas científicas e Ultralytics/PyTorch. Falhas de importação ou versão devem ser registradas como problemas de ambiente, e não suprimidas. Não altere testes apenas para obter um resultado positivo.

A verificação integral dos dados e dos registros históricos é uma etapa separada, somente leitura:

```powershell
.\.venv\Scripts\python.exe scripts/audit_v01_integrity.py
```

Ela compara o manifesto congelado, hashes das imagens originais e processadas, labels dos ZIPs atuais, os seis conjuntos processados (Generic/Color × três composições) e os registros dos 30 treinamentos Generic. A comparação com os ZIPs atuais não é prova independente dos bytes históricos das anotações. A auditoria não substitui uma verificação integral dos pesos e das métricas do artigo.

Registre número de testes, falhas, erros, testes ignorados, código de retorno, commit e versões. Não declare a suíte aprovada até executar e conferir a saída. Consulte [o guia de reprodução](../docs/README_PRIMEIRA_EXECUCAO.md).

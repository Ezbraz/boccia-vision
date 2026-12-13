# Acesso e organização dos dados — Boccia Vision V01

## 1. Obtenção autorizada

Os datasets e os resultados de execução são armazenados fora do Git. Obtenha da equipe uma cópia dos dados originais V01, dos arquivos de anotação e dos artefatos históricos necessários ao objetivo da reprodução. Confirme as permissões de uso das imagens reais e dos materiais sintéticos antes de compartilhar ou publicar qualquer arquivo.

A transferência pode ser feita pela interface do Google Drive ou por uma ferramenta de cópia autorizada. O antigo script de download não integra mais o repositório. Não utilize os conjuntos do piloto como substitutos dos originais V01. Não inclua credenciais, tokens ou configurações privadas no Git. A estrutura atual do Drive e suas permissões devem ser confirmadas com a equipe; este guia não promete acesso público nem presume um caminho remoto específico.

## 2. Estrutura local requerida

```text
data/
  roboflow/
    real_v01/
      images/
      real_v01_yolo26_labels.zip
    synthetic_v01/
      images/
      synthetic_v01_yolo26_labels.zip
  processed/
    audit_v01/
    experiment_v01_seed42/
      split_manifest.csv
      generic/
      color/
runs/
  experiment_v01/
  evaluation_cpu_v01/
  confidence_audit_v01/
  confidence_audit_independent_v01_greedy/
  prediction_recovery_v01/
  validation_cpu_comparison_v01/
```

Os ZIPs de anotação originais são entradas do preparador e da auditoria. Preserve seus bytes e a estrutura interna `labels/<nome-base>.txt`. Não substitua as imagens originais por versões redimensionadas, recomprimidas ou renomeadas arbitrariamente. Os caminhos originais registrados no manifesto determinam a localização das imagens.

## 3. Conferência do acervo

| Origem | Imagens |
| --- | ---: |
| Real | 765 |
| Sintética | 441 |
| Total | 1.206 |

O manifesto de referência contém 14.583 instâncias anotadas. As contagens são condições necessárias, mas não suficientes para identificar uma cópia correta. Confira os hashes e as anotações segundo a auditoria de integridade. A referência versionada é `experiments/v01/boccia_v01_split_seed42.csv`.

Na raiz do projeto, com Python disponível:

```powershell
Get-FileHash experiments/v01/boccia_v01_split_seed42.csv -Algorithm SHA256
.\.venv\Scripts\python.exe scripts/audit_v01_integrity.py
```

O hash esperado do manifesto versionado é `bae97a7124b928d527b4d2be450ae88195dcd56d830d431e2aaee41021cd1609`. A auditoria completa também exige dados processados Generic e Color e os registros dos 30 treinamentos Generic. Em uma instalação apenas com os dados brutos, não se espera aprovação integral dessa auditoria. A comparação dos labels com os ZIPs atuais não constitui prova independente dos bytes históricos dos labels.

Se for preciso auditar o acervo bruto, use `scripts/audit_boccia_v01.py` (consulte `--help`; a execução grava relatórios). Faça uma nova auditoria em saída separada para preservar a anterior. `fix_cristina_filenames.py` é uma correção histórica específica de nomes escapados pelo rclone, não um passo obrigatório de toda instalação. Execute sua prévia e só aplique a correção caso o problema original seja confirmado.

## 4. Proteção dos dados

Não execute sincronização destrutiva, não sobrescreva `data/processed/` nem `runs/`, não use `git clean -x` e não force a inclusão de dados ou pesos ignorados. Os arquivos versionados de referência e o ZIP de auditoria devem permanecer no repositório. Para preparar e executar o pipeline, consulte o [guia de reprodução](README_PRIMEIRA_EXECUCAO.md).

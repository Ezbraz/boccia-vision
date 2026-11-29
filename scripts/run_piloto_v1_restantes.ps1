# Boccia Vision — fila dos cinco treinamentos restantes do piloto v1.
# Coloque este arquivo em: <repositorio>\scripts\run_piloto_v1_restantes.ps1
# Execute na raiz do repositorio: .\scripts\run_piloto_v1_restantes.ps1

$ErrorActionPreference = 'Stop'

$repo = Split-Path -Parent $PSScriptRoot
$python = Join-Path $repo '.venv\Scripts\python.exe'
$trainScript = Join-Path $repo 'scripts\train_yolo.py'
$datasetRoot = Join-Path $repo 'data\processed\v1\pilot_seed42\color'
$runsRoot = Join-Path $repo 'runs\detect'
$logsRoot = Join-Path $repo 'runs\queue_logs'

if (-not (Test-Path -LiteralPath $python -PathType Leaf)) {
    throw "Python do ambiente virtual nao encontrado: $python"
}
if (-not (Test-Path -LiteralPath $trainScript -PathType Leaf)) {
    throw "Script de treinamento nao encontrado: $trainScript"
}

$jobs = @(
    @{ Rodada = 'rodada_a'; Cenario = 'synthetic'; Sufixo = 'a_synthetic' },
    @{ Rodada = 'rodada_a'; Cenario = 'hybrid';    Sufixo = 'a_hybrid' },
    @{ Rodada = 'rodada_b'; Cenario = 'real';      Sufixo = 'b_real' },
    @{ Rodada = 'rodada_b'; Cenario = 'synthetic'; Sufixo = 'b_synthetic' },
    @{ Rodada = 'rodada_b'; Cenario = 'hybrid';    Sufixo = 'b_hybrid' }
)

New-Item -Path $logsRoot -ItemType Directory -Force | Out-Null
$timestamp = Get-Date -Format 'yyyyMMdd_HHmmss'
$logPath = Join-Path $logsRoot "piloto_v1_restantes_$timestamp.log"

Push-Location $repo
$transcriptStarted = $false
try {
    Start-Transcript -Path $logPath -ErrorAction Stop | Out-Null
    $transcriptStarted = $true
    Write-Host "Fila dos cinco treinamentos restantes. Log: $logPath"

    # Nao disputa a GPU com o treinamento iniciado manualmente ou com outro treino.
    $avisou = $false
    while ($true) {
        $ativos = @(Get-CimInstance Win32_Process | Where-Object {
            ($_.Name -eq 'python.exe' -or $_.Name -eq 'pythonw.exe') -and
            ($_.CommandLine -match '(^|[\\/])train_yolo\.py')
        })
        if ($ativos.Count -eq 0) { break }
        if (-not $avisou) {
            Write-Host "Ha treinamento YOLO em execucao. Aguardando finalizar antes de iniciar a fila..."
            $avisou = $true
        }
        Start-Sleep -Seconds 15
    }

    for ($i = 0; $i -lt $jobs.Count; $i++) {
        $job = $jobs[$i]
        $nome = "piloto_v1_$($job.Sufixo)_960_seed42"
        $data = Join-Path $datasetRoot "$($job.Rodada)\$($job.Cenario)\data.yaml"
        $pasta = Join-Path $runsRoot $nome
        $csv = Join-Path $pasta 'results.csv'
        $best = Join-Path $pasta 'weights\best.pt'

        if (-not (Test-Path -LiteralPath $data -PathType Leaf)) {
            throw "Dataset YAML nao encontrado: $data"
        }

        # Pula apenas a pasta que comprova 80 epocas e possui best.pt.
        if ((Test-Path -LiteralPath $csv -PathType Leaf) -and
            (Test-Path -LiteralPath $best -PathType Leaf)) {
            $epocas = @(Import-Csv -LiteralPath $csv).Count
            if ($epocas -ge 80) {
                Write-Host "[$($i + 1)/5] JA CONCLUIDO ($epocas epocas): $nome"
                continue
            }
        }

        # Nunca deixa a Ultralytics criar automaticamente uma pasta com sufixo 2/3.
        if (Test-Path -LiteralPath $pasta) {
            throw "Pasta de experimento ja existe, mas nao comprova 80 epocas concluidas: $pasta. Verifique antes de continuar."
        }

        Write-Host ""
        Write-Host "============================================================"
        Write-Host "[$($i + 1)/5] INICIANDO $nome - $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')"
        Write-Host "Dataset: $data"
        Write-Host "============================================================"

        & $python $trainScript `
            --data $data `
            --modelo yolo26s.pt `
            --imgsz 960 `
            --batch 1 `
            --epocas 80 `
            --seed 42 `
            --nome $nome

        if ($LASTEXITCODE -ne 0) {
            throw "Treinamento falhou (exit code $LASTEXITCODE): $nome. Fila interrompida."
        }
        if (-not (Test-Path -LiteralPath $best -PathType Leaf)) {
            throw "Treinamento terminou sem best.pt: $nome. Fila interrompida."
        }
        $epocas = if (Test-Path -LiteralPath $csv) { @(Import-Csv -LiteralPath $csv).Count } else { 0 }
        if ($epocas -lt 80) {
            throw "Treinamento terminou com somente $epocas epocas: $nome. Fila interrompida."
        }

        Write-Host "[$($i + 1)/5] FINALIZADO: $nome ($epocas epocas)"
    }

    Write-Host ""
    Write-Host 'FILA CONCLUIDA: os cinco treinamentos restantes foram verificados.'
    Write-Host "Resultados: $runsRoot"
    Write-Host "Log: $logPath"
}
finally {
    if ($transcriptStarted) { Stop-Transcript | Out-Null }
    Pop-Location
}

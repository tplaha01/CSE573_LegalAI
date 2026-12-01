$ErrorActionPreference = "Stop"

$repoRoot = $PSScriptRoot
$corpusPath = Join-Path $repoRoot "supreme_court_judgments-20261128T034915Z-1-003\supreme_court_judgments\dataset_land_dispute\case_years_with_text.csv"
$envPath = Join-Path $repoRoot ".env"
$envExamplePath = Join-Path $repoRoot ".env.example"
$pythonPath = Join-Path $repoRoot ".venv\Scripts\python.exe"
$port = if ($env:LEGAL_AI_PORT) { $env:LEGAL_AI_PORT } else { "8000" }

if (-not (Test-Path -LiteralPath $corpusPath -PathType Leaf)) {
    throw "The full judgment-text CSV is missing: $corpusPath`nObtain the course dataset bundle and place it at the documented path, or set LEGAL_AI_CORPUS_FILE to its case_years_with_text.csv."
}

if (-not (Test-Path -LiteralPath $envPath -PathType Leaf)) {
    Copy-Item -LiteralPath $envExamplePath -Destination $envPath
    Write-Host "Created .env from .env.example. Add your assigned OPENAI_API_KEY before using AI comparison generation."
}

$env:LEGAL_AI_CORPUS_FILE = $corpusPath
$env:LEGAL_AI_ALLOW_ANNOTATION_CORPUS = "false"
$env:LEGAL_AI_ENABLE_DENSE = "false"

if (-not $env:OPENAI_API_KEY -and -not (Select-String -Path $envPath -Pattern '^OPENAI_API_KEY\s*=\s*\S+' -Quiet)) {
    Write-Warning "OPENAI_API_KEY is blank. The app will start, but AI comparisons require an assigned API key in .env."
}

$uvLauncher = Get-Command uv -ErrorAction SilentlyContinue
if ($uvLauncher) {
    $uvCachePath = Join-Path $repoRoot "tmp\uvcache"
    Write-Host "Using full corpus: $corpusPath"
    Write-Host "Open http://127.0.0.1:$port after startup."
    & $uvLauncher.Source run --cache-dir $uvCachePath --no-project --python 3.13 --with-requirements (Join-Path $repoRoot "requirements.txt") python -m uvicorn app.api:app --host 127.0.0.1 --port $port
    exit $LASTEXITCODE
}

if (-not (Test-Path -LiteralPath $pythonPath -PathType Leaf)) {
    $pyLauncher = Get-Command py -ErrorAction SilentlyContinue
    if (-not $pyLauncher) {
        throw "Python 3.13 and the Windows py launcher are required. Install Python 3.13, then run this script again."
    }
    & $pyLauncher.Source -3.13 -m venv (Join-Path $repoRoot ".venv")
    if ($LASTEXITCODE -ne 0) { throw "Could not create the virtual environment. Confirm Python 3.13 is installed." }
}

& $pythonPath -m pip install -r (Join-Path $repoRoot "requirements.txt")
if ($LASTEXITCODE -ne 0) { throw "Dependency installation failed. Check network access and requirements.txt." }

Write-Host "Using full corpus: $corpusPath"
Write-Host "Open http://127.0.0.1:$port after startup."
& $pythonPath -m uvicorn app.api:app --host 127.0.0.1 --port $port

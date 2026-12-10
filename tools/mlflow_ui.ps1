# Open the MLflow UI for one experiment. The store URI stays one argument.
param(
    [Parameter(Mandatory = $true, Position = 0)]
    [string]$ExperimentId,
    [Parameter(Position = 1)]
    [int]$Port = 5000
)
$Root = Split-Path -Parent $PSScriptRoot
$Db = Join-Path $Root "experiments\$ExperimentId\mlflow_artifacts\mlflow.db"
if (-not (Test-Path -LiteralPath $Db)) {
    Write-Error "no MLflow database at $Db"
    exit 1
}
$Uri = "sqlite:///" + ($Db -replace '\\', '/')
$Python = Join-Path $Root ".venv_wind_energy\Scripts\python.exe"
if (-not (Test-Path -LiteralPath $Python)) { $Python = "python" }
& $Python -m mlflow ui --backend-store-uri $Uri --port $Port

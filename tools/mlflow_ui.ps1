# Open the shared ladder MLflow store. Every exp_* run is under kelmarsh_wind.
# Usage: tools/mlflow_ui.ps1 [port]
# An experiment id from the old form (mlflow_ui.ps1 exp_02 5000) is ignored.
param(
    [Parameter(Position = 0)]
    [string]$Arg1 = "5000",
    [Parameter(Position = 1)]
    [string]$Arg2 = ""
)
$Port = 5000
if ($Arg1 -match '^\d+$') {
    $Port = [int]$Arg1
} elseif ($Arg2 -match '^\d+$') {
    $Port = [int]$Arg2
    Write-Host "experiment id '$Arg1' is ignored; opening the shared kelmarsh_wind store"
}
$Root = Split-Path -Parent $PSScriptRoot
$Db = Join-Path $Root "experiments\mlflow\mlflow.db"
if (-not (Test-Path -LiteralPath $Db)) {
    Write-Error "no MLflow database at $Db"
    exit 1
}
$Uri = "sqlite:///" + ($Db -replace '\\', '/')
$Python = Join-Path $Root ".venv_wind_energy\Scripts\python.exe"
if (-not (Test-Path -LiteralPath $Python)) { $Python = "python" }
& $Python -m mlflow ui --backend-store-uri $Uri --port $Port

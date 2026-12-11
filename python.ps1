$ErrorActionPreference = 'Stop'
$SettingsPath = Join-Path $PSScriptRoot 'system.json'
if (-not (Test-Path $SettingsPath)) { throw '找不到 system.json，請先執行 install.ps1。' }
$Settings = Get-Content -LiteralPath $SettingsPath -Raw -Encoding UTF8 | ConvertFrom-Json
if (-not (Test-Path $Settings.python)) { throw '所選 Python 已不存在，請重新執行 install.ps1。' }
& $Settings.python -B (Join-Path $PSScriptRoot 'src/launch.py') @args
exit $LASTEXITCODE

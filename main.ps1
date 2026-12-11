$ErrorActionPreference = 'Stop'
& (Join-Path $PSScriptRoot 'python.ps1') (Join-Path $PSScriptRoot 'src/main.py') @args
exit $LASTEXITCODE

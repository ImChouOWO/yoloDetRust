$ErrorActionPreference = 'Stop'
& (Join-Path $PSScriptRoot 'python.ps1') (Join-Path $PSScriptRoot 'src/preview.py') --config (Join-Path $PSScriptRoot 'src/preview_conf.yaml') @args
exit $LASTEXITCODE

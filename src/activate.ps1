$YoloSettings = Get-Content -LiteralPath (Join-Path $PSScriptRoot '../system.json') -Raw | ConvertFrom-Json
$env:YOLO_PYTHON = $YoloSettings.python
$env:PATH = ((@($YoloSettings.paths) + @($env:PATH -split [IO.Path]::PathSeparator) | Select-Object -Unique) -join [IO.Path]::PathSeparator)
Remove-Variable YoloSettings

# 共用 Windows 搜尋：只檢查本機磁碟的常見位置，不遞迴掃描整顆硬碟。
function Resolve-PythonExecutable {
    param([string]$Path)
    if (-not $Path) { return $null }
    $Path = [Environment]::ExpandEnvironmentVariables($Path.Trim().Trim('"'))
    if (Test-Path -LiteralPath $Path -PathType Container) { $Path = Join-Path $Path 'python.exe' }
    if (Test-Path -LiteralPath $Path -PathType Leaf) {
        return (Get-Item -LiteralPath $Path).FullName
    }
    return $null
}

function Get-PythonCandidates {
    param([string]$ProjectRoot, [string[]]$SearchRoots)
    $Found = [Collections.Generic.List[string]]::new()
    $Add = {
        param($Value)
        $Executable = Resolve-PythonExecutable $Value
        if ($Executable -and (Split-Path (Split-Path $Executable -Parent) -Leaf) -ne 'WindowsApps') {
            $Found.Add($Executable)
        }
    }
    foreach ($Command in (Get-Command python, python3 -All -ErrorAction SilentlyContinue)) {
        & $Add $Command.Source
    }
    $Record = Join-Path $ProjectRoot 'system.json'
    if (Test-Path -LiteralPath $Record) {
        try {
            $Settings = Get-Content -LiteralPath $Record -Raw | ConvertFrom-Json
            & $Add $Settings.base_python
            & $Add $Settings.python
        } catch { Write-Verbose "忽略無法讀取的舊環境紀錄：$_" }
    }
    foreach ($Registry in @('HKCU:\Software\Python', 'HKLM:\SOFTWARE\Python', 'HKLM:\SOFTWARE\WOW6432Node\Python')) {
        foreach ($Key in (Get-Item "$Registry\*\*\InstallPath" -ErrorAction SilentlyContinue)) {
            $Executable = $Key.GetValue('ExecutablePath')
            $Folder = $Key.GetValue('')
            if (-not $Executable -and $Folder) { $Executable = Join-Path $Folder 'python.exe' }
            & $Add $Executable
        }
    }
    if ($Manager = Get-Command pymanager -ErrorAction SilentlyContinue) {
        try {
            $Listed = & $Manager.Source list --format=exe 2>$null
            if ($LASTEXITCODE -eq 0) { foreach ($Executable in $Listed) { & $Add $Executable } }
        } catch { Write-Verbose "Python 管理器無法列舉：$_" }
    }
    if ($Uv = Get-Command uv -ErrorAction SilentlyContinue) {
        try {
            $Listed = & $Uv.Source --no-cache python list --only-installed --output-format json 2>$null
            if ($LASTEXITCODE -eq 0) {
                foreach ($Item in ($Listed | ConvertFrom-Json)) { & $Add $Item.path }
            }
        } catch { Write-Verbose "uv 無法列舉：$_" }
    }
    & $Add $env:CONDA_PYTHON_EXE
    & $Add $(if ($env:CONDA_PREFIX) { Join-Path $env:CONDA_PREFIX 'python.exe' })
    $CondaEnvironments = Join-Path $HOME '.conda/environments.txt'
    if (Test-Path -LiteralPath $CondaEnvironments) {
        foreach ($Folder in (Get-Content -LiteralPath $CondaEnvironments)) {
            if ($Folder.Trim()) { & $Add (Join-Path ($Folder.Trim()) 'python.exe') }
        }
    }
    $Patterns = @(
        "$env:LOCALAPPDATA/Programs/Python/Python*/python.exe",
        "$env:LOCALAPPDATA/Python/*/python.exe",
        "$HOME/.pyenv/pyenv-win/versions/*/python.exe",
        "$ProjectRoot/.venv/Scripts/python.exe",
        "$ProjectRoot/.tools/python/*/python.exe",
        "$ProjectRoot/../*python*/python.exe"
    )
    if (-not $SearchRoots) {
        $SearchRoots = @(Get-PSDrive -PSProvider FileSystem | Where-Object {
            -not $_.DisplayRoot -and $_.Root -notlike '\\*'
        } | Select-Object -ExpandProperty Root)
    }
    foreach ($DriveRoot in $SearchRoots) {
        foreach ($Pattern in @(
            'python.exe', '*python*/python.exe', '*/python.exe', '*/*python*/python.exe',
            '*/*/*python*/python.exe', 'Program Files/*python*/python.exe',
            '*conda*/python.exe', '*/*conda*/python.exe', '*conda*/envs/*/python.exe',
            '*/*conda*/envs/*/python.exe'
        )) {
            $Patterns += Join-Path $DriveRoot $Pattern
        }
    }
    foreach ($Pattern in $Patterns) {
        foreach ($Item in (Get-ChildItem -Path $Pattern -File -ErrorAction SilentlyContinue)) {
            & $Add $Item.FullName
        }
    }
    return @($Found | Sort-Object -Unique)
}

function Test-PythonExecutable {
    param([string]$Path)
    try {
        $Code = "import json,platform,struct,sys; print(json.dumps(dict(version=list(sys.version_info[:3]),bits=struct.calcsize('P')*8,implementation=platform.python_implementation())))"
        $Output = & $Path -I -c $Code 2>$null
        if ($LASTEXITCODE -ne 0) { return $false }
        $Info = $Output | ConvertFrom-Json
        if ($Info.implementation -eq 'CPython' -and $Info.bits -eq 64 -and
            ($Info.version[0] -gt 3 -or ($Info.version[0] -eq 3 -and $Info.version[1] -ge 10))) {
            return $true
        }
        Write-Verbose "略過 $Path：$($Info.implementation) $($Info.version -join '.')／$($Info.bits) 位元；需要 64 位元 CPython 3.10+。"
    } catch { Write-Verbose "Python 無法執行：$Path；$_" }
    return $false
}

param(
    [switch]$DryRun,
    [switch]$Check,
    [string]$Python,
    [switch]$Venv,
    [switch]$NoVenv
)
$ErrorActionPreference = 'Stop'
if ($DryRun -and $Check) { throw 'DryRun 與 Check 不能同時使用。' }
if ($Venv -and $NoVenv) { throw 'Venv 與 NoVenv 不能同時使用。' }
$Root = $PSScriptRoot
$Arguments = @()
if ($DryRun) { $Arguments += '--dry-run' }
if ($Check) { $Arguments += '--check' }
if ($Python) { $Arguments += @('--python', $Python) }
if ($Venv) { $Arguments += '--venv' }
if ($NoVenv) { $Arguments += '--no-venv' }

# 先以 PowerShell 找到可執行安裝器的 Python，再交由共用選單選擇安裝版本。
. (Join-Path $Root 'src/find_python.ps1')
$Candidates = @()
if (-not $Python) { $Candidates = @(Get-PythonCandidates -ProjectRoot $Root) }
$Bootstrap = $null
if ($Python) {
    $Python = Resolve-PythonExecutable $Python
    if (-not $Python -or -not (Test-PythonExecutable $Python)) {
        throw '指定的 Python 無法使用；請填入 64 位元 CPython 3.10+ 的 python.exe 完整路徑。'
    }
    $Bootstrap = $Python
    $Candidates += $Python
    $PythonArgument = [Array]::IndexOf($Arguments, '--python')
    $Arguments[$PythonArgument + 1] = $Python
} else {
    foreach ($Candidate in $Candidates) {
        if (Test-PythonExecutable $Candidate) { $Bootstrap = $Candidate; break }
    }
}
if (-not $Bootstrap) {
    [Console]::Error.WriteLine('沒有可用的 Python 版本（需要 64 位元 CPython 3.10+）。')
    while (-not $Bootstrap) {
        $Answer = Read-Host '是否退出？(y/n)'
        if ($null -eq $Answer) { exit 1 }
        switch ($Answer.Trim().ToLowerInvariant()) {
            'y' { exit 1 }
            'n' {
                $Manual = Read-Host '請輸入系統已安裝的 python.exe 路徑（也可填安裝資料夾）'
                if ($null -eq $Manual) { exit 1 }
                $Executable = Resolve-PythonExecutable $Manual
                if ($Executable -and (Test-PythonExecutable $Executable)) {
                    $Bootstrap = $Executable
                    $Candidates += $Executable
                    $PythonArgument = [Array]::IndexOf($Arguments, '--python')
                    if ($PythonArgument -ge 0) { $Arguments[$PythonArgument + 1] = $Executable }
                    else { $Arguments += @('--python', $Executable) }
                } else {
                    Write-Warning '無法使用此路徑，請確認為 64 位元 CPython 3.10+。'
                }
            }
            default { Write-Host '請輸入 y 或 n。' }
        }
    }
}
$PreviousCandidates = $env:YOLO_PYTHON_CANDIDATES
try {
    $env:YOLO_PYTHON_CANDIDATES = ConvertTo-Json -InputObject @($Candidates | Sort-Object -Unique) -Compress
    & $Bootstrap -B (Join-Path $Root 'src/install.py') @Arguments
    $Result = $LASTEXITCODE
} finally {
    $env:YOLO_PYTHON_CANDIDATES = $PreviousCandidates
}
exit $Result

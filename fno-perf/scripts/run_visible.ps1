<#
Run a long command in its own visible PowerShell window, with all output also
written to results/logs/<timestamp>_<name>.log. A "DONE (exit N)" line is
appended at the end so the log shows whether it finished.

  pwsh -File scripts/run_visible.ps1 -Name e2_fp32_inf -Command "scripts/run_profile.py --config configs/e2.yaml --pass inference --precision fp32"

-Command is the argument list for the env's Python (path from $env:FNO_PYTHON,
default: ~/miniconda3/envs/fno-hpc/python.exe). The window stays open afterwards.
Windows only; on Linux clusters submit the same python commands through the batch system.
#>
param(
    [Parameter(Mandatory = $true)][string]$Name,
    [Parameter(Mandatory = $true)][string]$Command
)
$root = Split-Path -Parent $PSScriptRoot
$py = if ($env:FNO_PYTHON) { $env:FNO_PYTHON } else { Join-Path $HOME "miniconda3\envs\fno-hpc\python.exe" }
$logDir = Join-Path $root "results\logs"
New-Item -ItemType Directory -Force $logDir | Out-Null
$ts = Get-Date -Format "yyyyMMdd-HHmmss"
$log = Join-Path $logDir "${ts}_$Name.log"
$inner = @"
`$Host.UI.RawUI.WindowTitle = 'fno-perf: $Name'
Set-Location '$root'
`$env:PYTHONUNBUFFERED = '1'
"[`$(Get-Date -Format s)] START $Name" | Tee-Object -FilePath '$log' -Append
"python $Command" | Tee-Object -FilePath '$log' -Append
& '$py' $Command 2>&1 | ForEach-Object { "`$_" } | Where-Object { `$_ -notmatch '^USDT:' } | Tee-Object -FilePath '$log' -Append
"[`$(Get-Date -Format s)] DONE (exit `$LASTEXITCODE)" | Tee-Object -FilePath '$log' -Append
"@
$encoded = [Convert]::ToBase64String([Text.Encoding]::Unicode.GetBytes($inner))
Start-Process pwsh -ArgumentList "-NoExit", "-EncodedCommand", $encoded | Out-Null
Write-Output $log

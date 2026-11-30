# Start the study runner and the watchdog if they are not already running.
# Safe to run any number of times: it never starts a second copy.
# Used by the scheduled task "BraTS-Study-Ensure" (at logon and every 10 minutes).
$root = Split-Path -Parent $PSScriptRoot
$py = Join-Path $root '.venv\Scripts\python.exe'
# pythonw.exe starts the study without any console window (python.exe would open one).
$pyw = Join-Path $root '.venv\Scripts\pythonw.exe'
$exe = if (Test-Path $pyw) { $pyw } else { $py }
$log = Join-Path $root 'logs\runs\_ensure.log'
New-Item -ItemType Directory -Force (Split-Path $log) | Out-Null

function Test-Running($pattern) {
    [bool](Get-CimInstance Win32_Process | Where-Object {
        $_.CommandLine -match $pattern -and $_.CommandLine -notmatch 'ensure_study'
    })
}

function Start-Detached($script) {
    $r = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{
        CommandLine = "`"$exe`" -u scripts\$script"; CurrentDirectory = $root }
    "$(Get-Date -Format s) started $script (rc=$($r.ReturnValue))" | Add-Content $log
}

# Do nothing once the study is finished or was stopped on purpose.
$stateFile = Join-Path $root 'results\study_state.json'
if (Test-Path (Join-Path $root 'STOP')) { exit 0 }
if (Test-Path $stateFile) {
    try {
        $status = [string]((Get-Content $stateFile -Raw | ConvertFrom-Json).status)
        if ($status -eq 'finished' -or $status.StartsWith('stopped')) { exit 0 }
    } catch { }
}

if (-not (Test-Running 'study_runner\.py'))   { Start-Detached 'study_runner.py' }
Start-Sleep 20
if (-not (Test-Running 'study_watchdog\.py')) { Start-Detached 'study_watchdog.py' }

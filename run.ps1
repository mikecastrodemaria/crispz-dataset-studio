# crispz Dataset Studio, PowerShell launcher: the same steps as run.bat (2026-12-13).
#   .\run.ps1                 start the studio (and open the browser)
#   .\run.ps1 --no-browser    any argument goes to ds_server.py
# If PowerShell refuses to run scripts ("running scripts is disabled"):
#   powershell -ExecutionPolicy Bypass -File .\run.ps1
$ErrorActionPreference = "Continue"
Set-Location -LiteralPath $PSScriptRoot

# UTF-8 console (the banner's boxes), Python in UTF-8, a window title
try { [Console]::OutputEncoding = [System.Text.Encoding]::UTF8 } catch { }
$env:PYTHONUTF8 = "1"
try { $Host.UI.RawUI.WindowTitle = "crispz Dataset Studio" } catch { }

# Dataset Studio runs in ITS OWN .venv, made on the first start by install.bat (the
# neighbours' venvs stay a last resort, said), exactly as run.bat does.
$venvPy = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
if (-not (Test-Path -LiteralPath $venvPy)) {
    & cmd.exe /c "`"$PSScriptRoot\install.bat`" auto"
}

$py = @()
if (Test-Path -LiteralPath $venvPy) {
    $py = @($venvPy)
} else {
    foreach ($n in @("crispz-klein", "crispz-flux3")) {
        $p = Join-Path $PSScriptRoot "..\$n\.venv\Scripts\python.exe"
        if (Test-Path -LiteralPath $p) { $py = @((Resolve-Path -LiteralPath $p).Path); break }
    }
    if ($py.Count -eq 0) { $py = @("py", "-3") }
    Write-Host "WARNING: no .venv for Dataset Studio (install.bat failed): running on $($py -join ' ')" -ForegroundColor Yellow
}

$exe = $py[0]
$pre = @($py | Select-Object -Skip 1)

& $exe @pre -c "import PIL" *> $null
if ($LASTEXITCODE -ne 0) {
    Write-Host "Pillow is missing for $($py -join ' '): run install.bat" -ForegroundColor Red
    Read-Host "Press Enter to close"
    exit 1
}

& $exe @pre ds_server.py @args
$code = $LASTEXITCODE
# An older instance still running (or a crash): keep the window open to read why.
if ($code -ne 0) { Read-Host "Press Enter to close" }
exit $code

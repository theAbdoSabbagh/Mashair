$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
$url = "http://127.0.0.1:8000"
function Test-Mashair {
    try { return (Invoke-RestMethod "$url/health" -TimeoutSec 2).service -eq 'mashair' }
    catch { return $false }
}
if (-not (Test-Mashair)) {
    $server = Start-Process -WindowStyle Hidden -PassThru -WorkingDirectory $PSScriptRoot `
        -FilePath "$PSScriptRoot\.venv\Scripts\python.exe" `
        -ArgumentList "-m uvicorn demo:app --host 127.0.0.1 --port 8000" `
        -RedirectStandardError "$PSScriptRoot\server-error.log" `
        -RedirectStandardOutput "$PSScriptRoot\server.log"
    for ($i=0; $i -lt 90; $i++) {
        if (Test-Mashair) { break }
        if ($server.HasExited) { throw "See server-error.log for startup errors." }
        Start-Sleep -Seconds 1
    }
}
if (-not (Test-Mashair)) { throw "Server unavailable. See server-error.log." }
if (-not (Invoke-RestMethod "$url/health").ready) { throw "Missing specialist checkpoints." }
Write-Output "Mashair is running at $url"

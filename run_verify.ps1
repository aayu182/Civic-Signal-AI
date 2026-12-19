Set-Location "c:\Users\HP\OneDrive\Desktop\CivicSignal AI"
$output = python verify_checks.py 2>&1
$output | Out-File "verify_output.txt" -Encoding UTF8
Write-Host "Script exited with code: $LASTEXITCODE"

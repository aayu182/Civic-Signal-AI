Set-Location "c:\Users\HP\OneDrive\Desktop\CivicSignal AI"
$output = python run_all_checks.py 2>&1
$output | Out-File "run_all_checks_out.txt" -Encoding UTF8
"Exit: $LASTEXITCODE" | Out-File "run_all_checks_out.txt" -Encoding UTF8 -Append

Set-Location "c:\Users\HP\OneDrive\Desktop\CivicSignal AI"

Write-Host "=== CHECK 1 ==="
python check1.py 2>&1 | Tee-Object -FilePath "check1_result.txt"

Write-Host "=== CHECK 2 ==="
python check2.py 2>&1 | Tee-Object -FilePath "check2_result.txt"

Write-Host "=== CHECK 3 ==="
python check3.py 2>&1 | Tee-Object -FilePath "check3_result.txt"

Write-Host "=== CHECK 4 ==="
python check4.py 2>&1 | Tee-Object -FilePath "check4_result.txt"

Write-Host "=== CHECK 5 ==="
python check5.py 2>&1 | Tee-Object -FilePath "check5_result.txt"

Write-Host "=== CHECK 6 ==="
python check6.py 2>&1 | Tee-Object -FilePath "check6_result.txt"

Write-Host "=== CHECK 7 ==="
python check7.py 2>&1 | Tee-Object -FilePath "check7_result.txt"

Write-Host "=== CHECK 8 ==="
python check8.py 2>&1 | Tee-Object -FilePath "check8_result.txt"

Write-Host "=== CHECK 9 ==="
python ml\train_model.py 2>&1 | Tee-Object -FilePath "check9_result.txt"

Write-Host "=== CHECK 10 ==="
python check10.py 2>&1 | Tee-Object -FilePath "check10_result.txt"

Write-Host "=== CHECK 11 ==="
python -m py_compile app.py 2>&1 | Tee-Object -FilePath "check11_result.txt"
if ($LASTEXITCODE -eq 0) { "app.py syntax OK" | Tee-Object -FilePath "check11_result.txt" -Append }

Write-Host "=== CHECK 12 ==="
python test_duplicate_detection.py 2>&1 | Tee-Object -FilePath "check12_result.txt"

Write-Host "=== CHECK 13 ==="
python test_multilingual_detection.py 2>&1 | Tee-Object -FilePath "check13_result.txt"

Write-Host "=== ALL CHECKS DONE ==="

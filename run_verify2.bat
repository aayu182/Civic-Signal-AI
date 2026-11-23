@echo off
cd /d "c:\Users\HP\OneDrive\Desktop\CivicSignal AI"
python verify_checks.py > verify_out2.txt 2>&1
echo Exit code: %ERRORLEVEL% >> verify_out2.txt

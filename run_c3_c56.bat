@echo off
cd /d "c:\Users\HP\OneDrive\Desktop\CivicSignal AI"
python ml\train_model.py > c3_out.txt 2>&1
python check56.py > c56_out.txt 2>&1

@echo off
cd /d "c:\Users\HP\OneDrive\Desktop\CivicSignal AI"
rem Remove temporary verification helpers (not deliverables)
del /f /q check1.py 2>nul
del /f /q check2.py 2>nul
del /f /q check56.py 2>nul
del /f /q run_all_checks.py 2>nul
del /f /q verify_checks.py 2>nul
del /f /q run_c1.bat 2>nul
del /f /q run_c2.bat 2>nul
del /f /q run_c3.bat 2>nul
del /f /q run_c3_c56.bat 2>nul
del /f /q run_c4.bat 2>nul
del /f /q run_checks.ps1 2>nul
del /f /q run_verify.ps1 2>nul
del /f /q git_commit.bat 2>nul
del /f /q git_diff_trainmodel.bat 2>nul
del /f /q c1_out.txt 2>nul
del /f /q c1_err.txt 2>nul
del /f /q c2_out.txt 2>nul
del /f /q c3_out.txt 2>nul
del /f /q c4_out.txt 2>nul
del /f /q c56_out.txt 2>nul
del /f /q run_all_checks_out.txt 2>nul
del /f /q run_all_checks_err.txt 2>nul
del /f /q run_and_capture.py 2>nul
del /f /q run_test_capture.py 2>nul
del /f /q git_status.txt 2>nul
del /f /q git_commit.txt 2>nul
del /f /q train_model_before.txt 2>nul
del /f /q train_model_diff.txt 2>nul
del /f /q diag_out.txt 2>nul
del /f /q diag_err.txt 2>nul
del /f /q diag2_out.txt 2>nul
del /f /q diag2_stderr.txt 2>nul
del /f /q diag2_stdout.txt 2>nul
del /f /q ec2_err.txt 2>nul
del /f /q ec2_out.txt 2>nul
del /f /q ec3_err.txt 2>nul
del /f /q ec3_out.txt 2>nul
del /f /q emoji_err.txt 2>nul
del /f /q emoji_out.txt 2>nul
del /f /q emoji_result.txt 2>nul
del /f /q emoji_result3.txt 2>nul
del /f /q final_out.txt 2>nul
del /f /q final_stderr.txt 2>nul
del /f /q final_stdout.txt 2>nul
del /f /q nltk_err.txt 2>nul
del /f /q nltk_out.txt 2>nul
del /f /q stver_err.txt 2>nul
del /f /q stver_out.txt 2>nul
del /f /q st_ver.txt 2>nul
del /f /q st_ver_err.txt 2>nul
del /f /q syntax_out.txt 2>nul
del /f /q verify_err.txt 2>nul
del /f /q verify_out.txt 2>nul
del /f /q verify_out2.txt 2>nul
del /f /q test_duplicate_detection.py 2>nul
rem Do NOT delete: requirements.txt, test_multilingual_detection.py, cleanup_temp.bat itself
git add -A > cleanup_git.txt 2>&1
git commit -m "chore: remove temp verification helper files" >> cleanup_git.txt 2>&1
echo Done > cleanup_done.txt

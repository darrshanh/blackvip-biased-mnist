@echo off
REM Runs the notebook end-to-end and saves outputs into it (Windows). Training resumes from output\ if interrupted.
cd /d "%~dp0"
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 blackvip_biased_mnist.ipynb > output\nbconvert.log 2>&1
echo done > output\DONE.txt

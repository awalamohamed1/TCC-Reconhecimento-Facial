@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo ===============================================
echo DIAGNOSTICO FACENET + YUNET - 200 PARES LFW
echo ===============================================
echo.
python src\diagnostico_yunet.py --pairs 200 --seed 42
echo.
echo Resultado esperado em:
echo resultados\diagnostico_pipeline_facenet_yunet\resumo_yunet.csv
echo.
pause

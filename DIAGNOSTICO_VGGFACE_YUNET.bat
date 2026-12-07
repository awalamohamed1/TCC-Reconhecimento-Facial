@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo ==================================================
echo DIAGNOSTICO VGG-FACE + YUNET - 200 PARES LFW
echo ==================================================
echo.
python src\diagnostico_vggface_yunet.py --pairs 200 --seed 42
echo.
echo Resultado esperado em:
echo resultados\diagnostico_pipeline_vggface_yunet\resumo_yunet_vggface.csv
echo.
pause

@echo off
chcp 65001 >nul
cd /d "%~dp0"

echo ============================================================
echo EXPERIMENTO FINAL CORRIGIDO - FACENET x VGG-FACE - LFW
echo Detector/alinhamento: YuNet
echo Protocolo: 6000 pares / 10 folds
echo ============================================================
echo.

python -c "from deepface import DeepFace; print('DeepFace OK')"
if errorlevel 1 (
    echo.
    echo ERRO: DeepFace nao esta disponivel neste Python.
    echo Execute INSTALAR_SEM_VENV.bat primeiro.
    pause
    exit /b 1
)

python src\experiment_lfw_final_yunet.py

echo.
echo ============================================================
echo FINALIZADO
echo Resultados em: resultados_final_yunet
echo ============================================================
pause

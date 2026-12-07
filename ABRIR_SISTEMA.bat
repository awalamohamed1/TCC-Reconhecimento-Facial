@echo off
cd /d %~dp0
python -c "from deepface import DeepFace; print('DeepFace OK')"
if errorlevel 1 (
  echo ERRO: execute INSTALAR_SEM_VENV.bat primeiro.
  pause
  exit /b 1
)
python src\app.py
pause

@echo off
cd /d %~dp0
echo ================================================
echo INSTALACAO NO PYTHON GLOBAL
echo ================================================
echo.
where python
python --version
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python src\init_db.py
echo.
python -c "from deepface import DeepFace; print('DeepFace OK neste Python')"
echo.
echo Instalacao concluida.
pause

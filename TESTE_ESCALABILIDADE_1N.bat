@echo off
chcp 65001 >nul
cd /d "%~dp0"

echo ============================================================
echo TESTE DE ESCALABILIDADE 1:N - 10 / 100 / 1000 USUARIOS
echo FaceNet e VGG-Face
echo ============================================================
echo.
echo Selecione uma foto facial PNG/JPG quando a janela abrir.
echo Use uma foto nítida, de preferência uma das usadas no protótipo.
echo.

python src\teste_escalabilidade_1n.py

echo.
echo Resultado esperado em:
echo resultados\escalabilidade_1n\resultado_escalabilidade_1n.csv
echo.
pause

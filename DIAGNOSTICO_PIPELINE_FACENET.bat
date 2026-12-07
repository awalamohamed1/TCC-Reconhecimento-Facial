@echo off
cd /d "%~dp0"
echo ============================================================
echo DIAGNOSTICO DE PIPELINE - FACENET / LFW
echo Testa os mesmos 200 pares com: skip, opencv, mtcnn, retinaface
echo NAO altera os resultados finais nem thresholds.json.
echo ============================================================
python src\diagnostico_pipeline_facenet.py --pairs 200 --detectors skip opencv mtcnn retinaface
pause

@echo off
title Pitch Please
cd /d "%~dp0"
set "PATH=%~dp0bin;%PATH%"
set "PITCH_OPEN=1"
set "PITCH_DATA=%~dp0projetos"
set "TORCH_HOME=%~dp0modelos\torch"
set "HF_HOME=%~dp0modelos\hf"
set "PYTHONUTF8=1"
echo.
echo  Pitch Please - abrindo em http://localhost:8000
echo  Deixe esta janela aberta enquanto usa. Para sair, feche esta janela.
echo.
python\python.exe app\app.py
echo.
echo  O programa parou. Se apareceu um erro acima, tire uma foto e mande para quem instalou.
pause

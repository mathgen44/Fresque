@echo off
rem Lanceur Fresque pour Windows.
rem   fresque.bat                lance l'application (coordinateur + worker local)
rem   fresque.bat hw
rem   fresque.bat generate "un chat sur une fresque murale" --runs 3
rem Variante PyTorch : detectee automatiquement (cu132 si GPU NVIDIA, sinon cpu),
rem forcable avec la variable d'environnement FRESQUE_TORCH=cu132|cpu.

setlocal
cd /d "%~dp0"
chcp 65001 >nul

where uv >nul 2>nul
if errorlevel 1 if exist "%USERPROFILE%\.local\bin\uv.exe" set "PATH=%USERPROFILE%\.local\bin;%PATH%"
where uv >nul 2>nul
if errorlevel 1 (
    echo uv est introuvable. Il gere Python et les dependances de Fresque.
    choice /M "Installer uv maintenant depuis astral.sh"
    if errorlevel 2 (
        echo Installation annulee. Voir https://docs.astral.sh/uv/
        exit /b 1
    )
    powershell -NoProfile -ExecutionPolicy ByPass -Command "irm https://astral.sh/uv/install.ps1 | iex"
    set "PATH=%USERPROFILE%\.local\bin;%PATH%"
)

if not defined FRESQUE_TORCH (
    where nvidia-smi >nul 2>nul
    if errorlevel 1 (set "FRESQUE_TORCH=cpu") else (set "FRESQUE_TORCH=cu132")
)

set "EXTRAS=--extra %FRESQUE_TORCH% --extra inference --extra quant --extra server --extra mesh3d"
if "%~1"=="" goto app
uv run %EXTRAS% fresque %*
exit /b

:app

rem Double-clic : l'application complete, en poste partage (pause pendant les jeux).
rem Elle s'arrete avec le code 3 quand l'editeur demande une mise a jour : celle-ci est
rem installee, puis l'application relancee. La boucle est lue en une seule fois par cmd
rem (une mise a jour peut modifier ce fichier pendant qu'il s'execute).
setlocal EnableDelayedExpansion
set "FRESQUE_LAUNCHER=1"
set "OPEN=--open"
for /l %%i in (0,0,1) do (
    uv run %EXTRAS% fresque serve --shared !OPEN!
    if "!errorlevel!"=="3" (
        uv run %EXTRAS% python -m fresque.update --apply --if-pending
        set "OPEN="
    ) else (
        pause
        exit /b 0
    )
)

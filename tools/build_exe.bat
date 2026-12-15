@echo off
rem Build the Windows .exe (onedir) with PyInstaller.
rem PyInstaller is a build-time-only tool: installed here if missing,
rem deliberately NOT part of requirements.txt (runtime deps).
setlocal
cd /d "%~dp0.."

python -m pip install pyinstaller || goto :error
python -m PyInstaller --noconfirm --clean packaging\mkb-det.spec || goto :error

echo.
echo Built: dist\mkb-det\mkb-det.exe
echo Send the whole dist\mkb-det folder (exe + _internal with the bundled
echo models). Double-clicking the exe opens the settings window.
exit /b 0

:error
echo Build failed (see the error above).
exit /b 1

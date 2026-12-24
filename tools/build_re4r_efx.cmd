@echo off
setlocal
cd /d "%~dp0.."
where cl.exe >nul 2>&1
if errorlevel 1 (
    echo Run from an x64 Native Tools Command Prompt for VS 2022.
    exit /b 1
)
if not exist build\re4r mkdir build\re4r
for %%M in (actor distort strip) do (
    call :compile %%M 12
    if errorlevel 1 exit /b 1
)
call :compile mesh 10
if errorlevel 1 exit /b 1
call :compile gpu 12 d3d11.lib dxgi.lib d3dcompiler.lib
exit /b %errorlevel%

:compile
cl /nologo /utf-8 /MD /LD /EHsc /std:c++17 /O2 native\re4_%1.cpp /Fobuild\re4r\%1.obj %3 %4 %5 /link /OUT:build\re4r\re4_%1%2.dll /IMPLIB:build\re4r\%1.lib
exit /b %errorlevel%

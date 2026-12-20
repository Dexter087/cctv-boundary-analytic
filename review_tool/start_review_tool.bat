@echo off
rem Opens the crossing review tool in your browser. Keep this window open while you work.
cd /d "%~dp0\.."
set "VID=review_work\review_tool\videos"
if not exist "%VID%" mkdir "%VID%"
rem One time: browser-playable copies with frequent keyframes, so seeking is fast.
for %%f in (review_videos\*-boundary-review.mp4) do (
  if not exist "%VID%\%%~nxf" (
    echo Converting %%~nxf ...
    ffmpeg -nostdin -v error -y -i "%%f" -c:v libx264 -preset veryfast -crf 20 -g 12 -pix_fmt yuv420p -movflags +faststart -an "%VID%\part.mp4" && move /y "%VID%\part.mp4" "%VID%\%%~nxf" >nul
  )
)
set "PY=python"
if exist ".venv\Scripts\python.exe" set "PY=.venv\Scripts\python.exe"
"%PY%" review_tool\server.py
pause

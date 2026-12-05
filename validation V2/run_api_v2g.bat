@echo off
setlocal
cd /d C:\Users\rahma\OneDrive\Desktop\validation
set PORT=8003
if not exist step5_api_v2g.py (echo step5_api_v2g.py NOT FOUND in %cd% & pause & exit /b 1)
if not exist step4_v2g\gate_v2g.onnx (echo step4_v2g\gate_v2g.onnx NOT FOUND in %cd% & pause & exit /b 1)
if not exist gate_ui_v2g.html (echo gate_ui_v2g.html NOT FOUND in %cd% & pause & exit /b 1)
findstr /c:"CORSMiddleware" step5_api_v2g.py >nul || (echo step5_api_v2g.py is the OLD version without CORS. Replace it with the new one. & pause & exit /b 1)
netstat -ano | findstr /r /c:":%PORT% .*LISTENING" >nul && (echo The API is already running on port %PORT%. Opening the page. & start "" gate_ui_v2g.html & timeout /t 3 >nul & exit /b 0)
set GATE_ONNX=
python -c "import imageio_ffmpeg" 2>nul || (echo NOTE: imageio-ffmpeg is not installed. The page will show only the checked frame, not the video. To get the video run: python -m pip install imageio-ffmpeg)
echo Starting the API on http://127.0.0.1:%PORT% ... keep this window open.
start "" gate_ui_v2g.html
python -m uvicorn step5_api_v2g:app --port %PORT%
pause

Set-Location "C:\Projects\Project3-Emotion-Recognition"
if (Test-Path ".venv") {
    Remove-Item -Path ".venv" -Recurse -Force
}
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe run_pipeline.py --step evaluate

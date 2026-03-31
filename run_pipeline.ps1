# Run the AI-Powered Intrusion Detection System pipeline
Write-Host "Activating virtual environment..."
If (Test-Path ".\.venv\Scripts\Activate.ps1" -PathType Leaf) {
    . ".\.venv\Scripts\Activate.ps1"
} Else {
    Write-Warning "No virtual environment found at .\.venv\Scripts\Activate.ps1"
}

Write-Host "Step 1/4: Downloading Data Subset..."
python src/data_ingestion/download_data.py
if ($LASTEXITCODE -ne 0) { Write-Error "Download failed"; exit 1 }

Write-Host "Step 2/4: Running Preprocessing Pipeline..."
python src/data_ingestion/preprocess.py
if ($LASTEXITCODE -ne 0) { Write-Error "Preprocessing failed"; exit 1 }

Write-Host "Step 3/4: Training the Machine Learning Models..."
python src/models/train.py
if ($LASTEXITCODE -ne 0) { Write-Error "Training failed"; exit 1 }

Write-Host "Step 4/4: Launching Demo Dashboard..."
streamlit run dashboard/app.py

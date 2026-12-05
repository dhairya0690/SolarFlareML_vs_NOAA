# ME 597 Project: Can ML Beat NOAA's Daily Solar Flare Forecast?

University of Waterloo, ME 597 (Machine Learning), Fall 2026.

Every day NOAA's Space Weather Prediction Center (SWPC) issues the official probability of an
M-class or larger solar flare for the next three days. This project builds machine-learning
forecasters (PyTorch, with a TensorFlow/Keras reproduction) that use only the information NOAA
had at issue time, and tests whether they give better-calibrated day-ahead probabilities than
the official forecast on 2019-2025.

## Data
NOAA SWPC daily reports archived at NCEI (US government, public domain):
https://www.ngdc.noaa.gov/stp/space-weather/swpc-products/daily_reports/

- `RSGA`: NOAA's official forecast (the benchmark)
- `SRS`: Solar Region Summary (model inputs)
- `events`: GOES X-ray flare events (labels)

Raw data is not stored in this repository. Run the download script to fetch it.

## Setup
```
python3.11 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt    # Windows + NVIDIA GPU: install CUDA PyTorch first
python check_env.py
```

## Layout
- `src/`: download, parsing, dataset building, models, training, evaluation
- `notebooks/`: exploration and results
- `data/`: raw and processed data (git-ignored)
- `results/`: figures and metrics

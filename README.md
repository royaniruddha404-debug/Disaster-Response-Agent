# Disaster Response Agent

Detects new water in Sentinel-1 radar images of an Assam district, estimates which
buildings, roads and villages may be affected, writes a short report and shows the
result on a local web map.

**This is a student prototype. Do not use it for emergency decisions.**

![Map demo showing the Dhubri result: new water, existing water, roads and villages possibly affected](docs/map.png)

## How it works

1. Download a Sentinel-1 image (VV and VH, in dB) from Google Earth Engine.
2. Detect water with a U-Net trained on Sen1Floods11.
3. Compare with a dry-season image to find new water.
4. Overlay OpenStreetMap roads and villages, and Google Open Buildings.
5. A LangGraph agent writes the report. The LLM writes only placeholders; code checks
   the draft and fills in the figures. After three rejected drafts a template is used.
6. A FastAPI backend and Leaflet map show the layers and the report.

## Setup (Windows, PowerShell, from the project folder)

You need Python 3.11, an NVIDIA GPU (tested on an RTX 3050 Laptop, 4 GB), a Google
Cloud project registered for noncommercial Earth Engine use, and a Groq API key.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cu130
.\.venv\Scripts\python.exe -m pip install -r requirements.txt -r requirements-phase3.txt -r requirements-phase4.txt -r requirements-buildings.txt -r requirements-phase5.txt -r requirements-phase6.txt
.\.venv\Scripts\python.exe -c "import ee; ee.Authenticate()"
```

## Train and evaluate

```powershell
.\.venv\Scripts\python.exe src\download_data.py
.\.venv\Scripts\python.exe src\explore.py
.\.venv\Scripts\python.exe src\train.py --variant a
.\.venv\Scripts\python.exe src\evaluate.py --variant a
.\.venv\Scripts\python.exe src\train.py --variant b
.\.venv\Scripts\python.exe src\evaluate.py --variant b
```

## Run the demo

```powershell
$env:EE_PROJECT = "your-project-id"
$secure = Read-Host "Paste your Groq key" -AsSecureString
$env:GROQ_API_KEY = [System.Net.NetworkCredential]::new("", $secure).Password
.\.venv\Scripts\python.exe -m uvicorn server:app --app-dir src
```

Open http://127.0.0.1:8000. Saved results open without the key or project ID. The
basemap and Leaflet need an internet connection.

## Model results (water IoU, pooled over valid pixels)

Model A uses the official split. Model B has India removed from training and
validation. The baseline is a VH darkness threshold chosen on validation chips.

| Test set | Model A | Baseline A | Model B | Baseline B |
|---|---|---|---|---|
| Official test (90 chips) | 0.670 | 0.539 | not run | not run |
| India test (14 chips) | 0.682 | 0.622 | 0.646 | 0.598 |
| All India (68 chips) | not comparable | not comparable | 0.503 | 0.453 |
| Bolivia (15 chips) | 0.609 | 0.581 | 0.674 | 0.543 |

On the official test set, Model A has precision 0.825 and recall 0.781. Model B's
recall on all India chips is 0.572. The demo uses Model A, whose training data
includes chips from in or near Assam. These scores measure all water, not only floods.

## Example: Dhubri, 16 July 2026 compared with 11 March 2026 (IST)

| Measure | Value |
|---|---|
| New water | 396.0 km² |
| Detected buildings on new water | 4,346 |
| Detected buildings on or within 30 m | 41,375 |
| Roads, tracks and paths possibly affected | 76.7 km |
| Mapped villages with new water within 500 m | 11 of 12 |

These are estimates with unknown accuracy, not confirmed damage.

## Limitations

- There is no ground truth for the Assam scenes.
- A single image may miss the flood peak.
- New water includes normal seasonal river rise and may include wet paddy fields.
- Radar often misses water under vegetation and between buildings.
- The permanent water map is historical, and river channels move.
- Buildings come from a May 2023 dataset detected by a model.
- OpenStreetMap had only 12 villages mapped in Dhubri. A place not listed is not shown to be safe.
- The report checks cannot catch a correct figure placed in a wrong sentence.

## Data and credits

- [Sen1Floods11](https://github.com/cloudtostreet/Sen1Floods11) (Bonafilia et al., 2020)
- Copernicus Sentinel-1, via Google Earth Engine
- JRC Global Surface Water
- geoBoundaries (district boundaries)
- OpenStreetMap contributors, via Geofabrik
- Google Open Buildings v3 (CC BY 4.0)

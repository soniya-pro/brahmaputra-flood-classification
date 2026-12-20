# Brahmaputra Flood Classification and Its Evaluation

Can a hybrid CNN-LSTM tell which 1 km cells are flooded from rainfall, soil moisture and the distance to the river? This repository trains the model on the 2020 Brahmaputra flood, tests it on the 2024 flood and on five Niger floods, and compares it with simple baselines. On the 2024 flood the distance to the river alone ranks the cells better than the network, so **do not use the model for decisions**. The results are in `paper/`.

## Project Structure

```
Brahmaputra/
├── clean_water_level.py      # Step 1: Clean water-level observations
├── precipitation_analysis.py # Step 2: Basin precipitation series and graph
├── data_prep.py              # Step 3: Flood labels, rainfall, soil moisture, distance to river
├── cnn_lstm_model.py         # Step 4: Hybrid CNN-LSTM, ablations, calibration (NumPy)
├── evaluate_model.py         # Step 5: Metrics against classical and trivial baselines
├── seed_experiment.py        # Paper: ten seeds and grouped confidence intervals
├── tune_baselines.py         # Paper: tuned LR, k-NN, random forest, gradient boosting
├── split_experiment.py       # Paper: random, date, spatial and event splits
├── sensor_experiment.py      # Paper: Sentinel-1, VIIRS and Sentinel-2 labels
├── niger_data.py             # Paper: dataset of five Niger floods
├── flood_experiment.py       # Paper: each Niger flood left out in turn
├── weather_experiment.py     # Paper: does weather add skill to flood history?
├── discharge_experiment.py   # Paper: timing score, with weather and river discharge
├── discharge_checks.py       # Paper: does the timing result hold up?
├── code99_check.py         # Paper: is VIIRS code 99 water? Compared with Sentinel-2
├── satellite_figure.py       # Paper: satellite photos and the three flood maps of 2024
├── paper_outputs.py          # Paper: all tables and figures, from the stored results
├── paper/                    # Tables (CSV) and figures (PNG)
├── numpy_dl.py               # Neural network layers and training in NumPy
├── ml_baselines.py, metrics.py, geo_io.py, experiment_common.py   # Shared code
├── inspect_nc.py             # Prints what is inside the NetCDF files
├── tests/                    # One script per topic: python tests/test_<name>.py
├── main.py                   # Full workflow orchestrator
├── app.py                    # Streamlit web application
├── requirements.txt          # Python dependencies
├── README.md                 # This file
├── water_level/
│   └── water_level_at_VS/    # 285 NetCDF files (satellite altimetry WSE)
├── Precipitation/            # CHIRPS rainfall NetCDF file
├── soil_moisture/            # SMAP soil moisture NetCDF file
├── River_Discharge/          # Gauge positions and discharge
├── Flood_extent/             # Sentinel-1/2 and VIIRS flood maps (TIFF)
├── eo4flood_basins/Niger/    # Niger files (see below)
└── clean_graphs/             # All outputs
    ├── ml_dataset/           # Model inputs, labels, splits
    ├── ml_models/            # Trained model, metrics, experiment results
    ├── niger/                # Niger dataset and results
    └── figures/              # Evaluation figures
```

The data folders are not in the repository. They come from [EO4FLOOD](https://doi.org/10.5281/zenodo.21699983) on Zenodo (CC BY 4.0). `test_floods.py`, `test_discharge.py`, `test_soil.py` and `test_weather.py` need them; the app and the other tests run without them.

## Installation

```powershell
# Create virtual environment (recommended)
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# Install dependencies
pip install -r requirements.txt
```

## Usage

### Run Complete Workflow
```powershell
python main.py
```

This runs 5 steps and stops at the first one that fails:
1. `clean_water_level.py` — Cleans the altimetry water levels (285 stations) and draws the graphs
2. `precipitation_analysis.py` — Basin-average CHIRPS precipitation
3. `data_prep.py` — Labels grid cells from the flood rasters (S1/S2/VIIRS) and builds the rainfall, soil moisture and distance-to-river inputs
4. `cnn_lstm_model.py` — Cross-validates, trains and calibrates the hybrid model and its two branches (about 10 minutes)
5. `evaluate_model.py` — Compares them with classical and trivial baselines; results in `clean_graphs/evaluation_report.txt`

### Reproduce the Paper Results
Run after `main.py`, in this order:
```powershell
python seed_experiment.py
python tune_baselines.py
python split_experiment.py
python sensor_experiment.py
python niger_data.py
python flood_experiment.py
python flood_experiment.py --long
python weather_experiment.py
python discharge_experiment.py
python discharge_checks.py
python paper_outputs.py
python satellite_figure.py
```
The split, sensor and weather experiments take about 10 to 30 minutes each, and the others up to 10 minutes.

`niger_data.py` needs files that are not in this repository: from `Niger.zip` of [EO4FLOOD v2](https://doi.org/10.5281/zenodo.21699983), put `From S1`, `From S2`, `From VIIRS`, `River_Discharge` and the CHIRPS and SMAP NetCDF files in `eo4flood_basins/Niger/`.

### Flood Map Classes
| Sensor | Flooded | Dry | Not used |
|---|---|---|---|
| Sentinel-1 | 1 (one polarisation), 2 (both) | 0 | river pixels, 255 no data |
| Sentinel-2 | 2 | 1 | river pixels, 3 cloud, 0 no data |
| VIIRS | 200 | 17 | 99 normal water, 30 cloud, 20 snow |

The codes come from `README_FloodExtent.txt` in `Notebook.zip` of [EO4FLOOD v2](https://doi.org/10.5281/zenodo.21699983). It does not list VIIRS 99; that meaning was inferred from the maps, and `code99_check.py` compares it with Sentinel-2 (68 % water under code 99, 3.5 % under code 17). River pixels are those that VIIRS maps as normal water in at least half of its clear observations (`RiverMap` in `data_prep.py`).

Earlier results in the git history used other rules (Sentinel-1 class 2 as permanent water, Sentinel-2 water with the river included, and before that cloud as dry and VIIRS 99 as flood). They are not comparable.

### Run Streamlit Web App
```powershell
streamlit run app.py
# Or: python -m streamlit run app.py
```

App opens at: `http://localhost:8501`

## Output Files

| File | Description |
|------|-------------|
| `clean_graphs/water_level_cleaned.csv` | 48,780 water levels from 285 stations (shown in the app, not a model input) |
| `clean_graphs/precipitation_analysis.csv` | Mean CHIRPS rainfall of the map area |
| `clean_graphs/ml_dataset/dataset.npz`, `samples.csv` | Inputs, labels and splits; one row per cell and flood map |
| `clean_graphs/ml_dataset/events.csv` | Observed, flooded and dry cells of every flood map |
| `clean_graphs/ml_models/cnn_lstm_flood.npz` | Trained hybrid model |
| `clean_graphs/ml_models/metrics.json`, `clean_graphs/evaluation_report.txt` | Scores of all models |
| `clean_graphs/ml_models/*_experiment.*`, `tuned_baselines.*` | Brahmaputra experiments of the paper |
| `clean_graphs/niger/` | Niger experiments of the paper |
| `paper/` | Tables and figures of the paper |

## Model

- **Inputs:** rainfall, soil moisture and distance to the river. The observed flood is never an input.
- **CNN branch:** a 5 x 5 cell patch with seven-day rainfall, soil moisture and log distance to the river.
- **LSTM branch:** seven days of daily rainfall, three-day mean rainfall and soil moisture.
- **Output:** both branches joined, a dense layer and a flood probability. 11,809 parameters.

SMAP passes over a cell on about two days in three. On other days the cell keeps its own last value.

## Data Credits

The flood maps, water levels and discharge, and the copies of CHIRPS rainfall and SMAP soil moisture used here, come from EO4FLOOD by A. Tarpanelli et al. ([doi:10.5281/zenodo.21699983](https://doi.org/10.5281/zenodo.21699983), CC BY 4.0). The files in `clean_graphs/` and the maps in `paper/` are derived from it. The Sentinel-2 photos in `paper/source_images/` are from NASA's Global Imagery Browse Services (GIBS), part of NASA's Earth Science Data and Information System (ESDIS).

## License

The code is under the [MIT licence](LICENSE). It does not cover the data: files derived from EO4FLOOD follow its CC BY 4.0 licence, so please credit EO4FLOOD when you reuse them.

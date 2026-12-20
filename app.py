"""
app.py

Brahmaputra River Flood Susceptibility — Streamlit Web App
==========================================================
Run: streamlit run app.py

Pages:
  Overview          -> WSE, precipitation, flood extent graphs
  Station Analysis  -> Per-station time-series
  Satellite Imagery -> NASA GIBS recent satellite images
  ML Flood Model    -> CNN-LSTM model results + prediction
  Flood Maps        -> Observed floods and model score
  Data Tables       -> Raw data tables
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from PIL import Image
import json
from datetime import date, timedelta
import requests
from io import BytesIO

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
OUT_DIR = BASE_DIR / "clean_graphs"
MODEL_DIR = OUT_DIR / "ml_models"
DATA_DIR = OUT_DIR / "ml_dataset"
GIBS_WMS_URL = "https://gibs.earthdata.nasa.gov/wms/epsg4326/best/wms.cgi"
BRAHMAPUTRA_BBOX = (81.0, 23.0, 99.0, 32.0)  # west, south, east, north
# Tried in this order: no satellite covers every date, and GIBS answers with a
# blank image, not an error, when it has none.
GIBS_LAYERS = {
    "VIIRS NOAA-20": "VIIRS_NOAA20_CorrectedReflectance_TrueColor",
    "MODIS Terra": "MODIS_Terra_CorrectedReflectance_TrueColor",
    "MODIS Aqua": "MODIS_Aqua_CorrectedReflectance_TrueColor",
    "VIIRS NOAA-21": "VIIRS_NOAA21_CorrectedReflectance_TrueColor",
}

st.set_page_config(
    page_title="Brahmaputra Flood Susceptibility",
    page_icon=":material/water:",
    layout="wide",
)

st.title("Brahmaputra River flood susceptibility", icon=":material/water:")
st.caption("Exploration of water-surface elevation, precipitation, flood extent, and model outputs.")

# ---------------------------------------------------------------------------
# Load data
# ---------------------------------------------------------------------------
def file_mtime(path: Path):
    """Return a cache key that changes when a generated output is replaced."""
    return path.stat().st_mtime_ns if path.exists() else None


@st.cache_data(max_entries=12, show_spinner=False)
def load_cleaned(path_str, _mtime):
    path = Path(path_str)
    if path.exists():
        return pd.read_csv(path, parse_dates=["date"])
    return None


@st.cache_data(max_entries=12, show_spinner=False)
def load_summary(path_str, _mtime):
    path = Path(path_str)
    if path.exists():
        return pd.read_csv(path)
    return None


@st.cache_data(max_entries=12, show_spinner=False)
def load_precipitation(path_str, _mtime):
    path = Path(path_str)
    if path.exists():
        return pd.read_csv(path, parse_dates=["time"])
    return None


@st.cache_data(max_entries=12, show_spinner=False)
def load_flood_labels(path_str, _mtime):
    path = Path(path_str)
    if path.exists():
        return pd.read_csv(path, parse_dates=["date"])
    return None


@st.cache_data(max_entries=12, show_spinner=False)
def load_json(path_str, _mtime):
    path = Path(path_str)
    if path.exists():
        with open(path) as f:
            return json.load(f)
    return None


@st.cache_data(ttl="6h", max_entries=20, show_spinner=False)
def fetch_nasa_gibs_true_color(date_str, bbox, width=1200, height=600):
    """(satellite, PNG) from the first satellite that covers most of the box."""
    for satellite, layer in GIBS_LAYERS.items():
        content, covered = request_gibs_image(layer, date_str, bbox, width, height)
        if covered > 0.5:
            return satellite, content
    raise ValueError(f"no satellite has an image for {date_str}; try another date")


def request_gibs_image(layer, date_str, bbox, width, height):
    """(PNG, share of pixels that are not blank) for one NASA GIBS layer."""
    west, south, east, north = bbox
    params = {
        "SERVICE": "WMS",
        "REQUEST": "GetMap",
        "VERSION": "1.3.0",
        "LAYERS": layer,
        "CRS": "EPSG:4326",
        "BBOX": f"{south},{west},{north},{east}",
        "WIDTH": width,
        "HEIGHT": height,
        "FORMAT": "image/png",
        "TIME": date_str,
        "STYLES": "",
    }
    response = requests.get(
        GIBS_WMS_URL,
        params=params,
        timeout=30,
        headers={"User-Agent": "Brahmaputra-Flood-Explorer/1.0"},
    )
    response.raise_for_status()
    content_type = response.headers.get("Content-Type", "")
    if "image" not in content_type.lower() and not response.content.startswith(b"\x89PNG"):
        preview = response.text[:200].replace("\n", " ")
        raise ValueError(f"NASA GIBS returned {content_type or 'a non-image response'}: {preview}")

    with Image.open(BytesIO(response.content)) as image:
        brightest = np.asarray(image.convert("RGB")).max(axis=2)
    return response.content, float((brightest > 0).mean())


@st.cache_resource(max_entries=2, show_spinner=False)
def load_prediction_model(model_path_str, _mtime):
    """Load the trained hybrid model only when the prediction panel needs it."""
    from numpy_dl import HybridCNNLSTM
    return HybridCNNLSTM.load(Path(model_path_str))


def demonstration_input(rain, soil, distance, stats):
    """Standardised model inputs for constant weather, in the layout of data_prep.py."""
    size, days = stats["patch_size"], stats["sequence_length"]
    spatial = (np.array([rain * days, soil, np.log1p(distance)]) - stats["spatial_means"]) \
        / np.array(stats["spatial_stds"])
    temporal = (np.array([rain, rain, soil]) - stats["temporal_means"]) / np.array(stats["temporal_stds"])
    return (np.tile(spatial[None, :, None, None], (1, 1, size, size)).astype("float32"),
            np.tile(temporal, (1, days, 1)).astype("float32"))


cleaned_path = OUT_DIR / "water_level_cleaned.csv"
summary_path = OUT_DIR / "station_summary.csv"
precipitation_path = OUT_DIR / "precipitation_analysis.csv"
flood_labels_path = DATA_DIR / "events.csv"
data_quality_path = DATA_DIR / "data_quality.json"

data = load_cleaned(str(cleaned_path), file_mtime(cleaned_path))
summary = load_summary(str(summary_path), file_mtime(summary_path))
precip = load_precipitation(str(precipitation_path), file_mtime(precipitation_path))
flood_labels = load_flood_labels(str(flood_labels_path), file_mtime(flood_labels_path))
data_quality = load_json(str(data_quality_path), file_mtime(data_quality_path))

if data is None or data.empty:
    st.error("The cleaned water-level dataset is unavailable. Run `python main.py` first.")
    st.stop()

st.caption(
    f"Loaded {len(data):,} observations from {data['station'].nunique()} stations "
    f"({data['date'].min():%d %b %Y} to {data['date'].max():%d %b %Y})."
)

# ---------------------------------------------------------------------------
# Sidebar navigation
# ---------------------------------------------------------------------------
st.sidebar.header("Navigation", icon=":material/menu:")
page = st.sidebar.radio(
    "Select page",
    ["Overview", "Station Analysis", "Satellite Imagery", "ML Flood Model", "Flood Maps", "Data Tables"],
    key="page_navigation",
)

st.sidebar.header("Project summary", icon=":material/analytics:")
st.sidebar.metric("Stations", f"{data['station'].nunique():,}")
st.sidebar.metric("WSE observations", f"{len(data):,}")
st.sidebar.metric("Precipitation records", f"{len(precip) if precip is not None else 0:,}")
st.sidebar.metric("Flood maps", f"{len(flood_labels) if flood_labels is not None else 0:,}")

# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------
def show_image(filename, caption, alt):
    path = OUT_DIR / filename
    if path.exists():
        st.image(str(path), caption=caption, alt=alt, width="stretch")
        return True
    else:
        st.warning(f"Generated image not found: {filename}")
        return False

# ---------------------------------------------------------------------------
# PAGE 1: Overview
# ---------------------------------------------------------------------------
if page == "Overview":
    st.header("Overview", icon=":material/analytics:")

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Stations", f"{data['station'].nunique():,}", border=True)
    with col2:
        st.metric("Observations", f"{len(data):,}", border=True)
    with col3:
        st.metric("Date range", f"{data['date'].min().year}–{data['date'].max().year}", border=True)
    with col4:
        st.metric("WSE range", f"{data['wse'].min():.1f}–{data['wse'].max():.1f} m", border=True)

    st.subheader("Generated overview graphs")
    show_image(
        "brahmaputra_water_level_combined.png",
        "Combined water-surface elevation observations",
        "Water-surface elevation observations from all stations over time.",
    )
    show_image(
        "anomaly_combined.png",
        "Water-surface elevation anomaly by station",
        "Water-surface elevation anomaly after subtracting each station median.",
    )
    show_image(
        "seasonal_cycle.png",
        "Seasonal water-surface elevation anomaly",
        "Average water-surface elevation anomaly for each calendar month.",
    )
    show_image(
        "precipitation_graph.png",
        "Basin-average precipitation",
        "Daily basin-average CHIRPS precipitation over the available period.",
    )

# ---------------------------------------------------------------------------
# PAGE 2: Station Analysis
# ---------------------------------------------------------------------------
elif page == "Station Analysis":
    st.header("Station analysis", icon=":material/location_on:")

    all_stations = sorted(data["station"].unique(), key=lambda x: int(x) if str(x).isdigit() else 0)
    selected_station = st.sidebar.selectbox(
        "Select station ID",
        options=all_stations,
        index=0,
        key="station_id",
    )

    st_data = data[data["station"] == selected_station].sort_values("date")
    st_summ = None
    if summary is not None:
        st_summ = summary[summary["station"] == selected_station]

    mcol1, mcol2, mcol3, mcol4 = st.columns(4)
    with mcol1:
        st.metric("Observations", f"{len(st_data):,}", border=True)
    with mcol2:
        st.metric("Minimum WSE", f"{st_data['wse'].min():.2f} m", border=True)
    with mcol3:
        st.metric("Maximum WSE", f"{st_data['wse'].max():.2f} m", border=True)
    with mcol4:
        st.metric("Median WSE", f"{st_data['wse'].median():.2f} m", border=True)

    if st_summ is not None and len(st_summ):
        st.info(
            f"Summary: count={int(st_summ['count'].iloc[0])}, "
            f"min={st_summ['min'].iloc[0]:.2f}, max={st_summ['max'].iloc[0]:.2f}, "
            f"range={st_summ['range'].iloc[0]:.2f} m"
        )

    st.subheader(f"Station {selected_station} water-surface elevation")
    fig, ax = plt.subplots(figsize=(14, 5))
    ax.plot(st_data["date"], st_data["wse"], ".", ms=3, alpha=0.7, color="steelblue")
    ax.set_xlabel("Year")
    ax.set_ylabel("WSE (m)")
    ax.set_title(f"Station {selected_station} — Water Surface Elevation")
    ax.grid(True, ls="--", alpha=0.3)
    fig.autofmt_xdate()
    st.pyplot(
        fig,
        alt=f"Water-surface elevation observations over time for station {selected_station}.",
    )
    plt.close(fig)

    st.subheader("Recent observations")
    recent_columns = [
        column
        for column in ["date", "wse", "wse_u", "mission", "phase", "timeliness"]
        if column in st_data.columns
    ]
    st.dataframe(
        st_data.tail(20)[recent_columns],
        width="stretch",
        hide_index=True,
        alt=f"Twenty most recent water-surface elevation observations for station {selected_station}.",
    )

# ---------------------------------------------------------------------------
# PAGE 3: Satellite Imagery
# ---------------------------------------------------------------------------
elif page == "Satellite Imagery":
    st.header("Satellite imagery", icon=":material/satellite_alt:")
    st.markdown(
        "Load a true-colour satellite image from NASA GIBS for the Brahmaputra "
        "bounding box (81°E–99°E, 23°N–32°N). The request runs only when submitted."
    )
    st.caption("NASA GIBS is designed for visual reference. Cloud cover and service availability vary by date.")

    default_satellite_date = date.today() - timedelta(days=7)
    with st.form("satellite_request"):
        sat_date = st.date_input(
            "Image date",
            value=default_satellite_date,
            min_value=date(2000, 2, 24),
            max_value=date.today(),
            key="satellite_date",
        )
        request_image = st.form_submit_button(
            "Load satellite image",
            type="primary",
            icon=":material/satellite_alt:",
        )

    if request_image:
        sat_date_str = sat_date.isoformat()
        try:
            with st.spinner(f"Loading NASA GIBS imagery for {sat_date_str}..."):
                satellite, image_bytes = fetch_nasa_gibs_true_color(
                    sat_date_str,
                    BRAHMAPUTRA_BBOX,
                )
            st.session_state["satellite_image_bytes"] = image_bytes
            st.session_state["satellite_image_date"] = sat_date_str
            st.session_state["satellite_name"] = satellite
            st.session_state.pop("satellite_image_error", None)
        except (requests.RequestException, ValueError, OSError) as exc:
            st.session_state["satellite_image_error"] = str(exc)
            st.session_state.pop("satellite_image_bytes", None)

    satellite_error = st.session_state.get("satellite_image_error")
    if satellite_error:
        st.warning(
            "NASA GIBS did not return an image for the requested date. "
            f"Details: {satellite_error}"
        )

    image_bytes = st.session_state.get("satellite_image_bytes")
    image_date = st.session_state.get("satellite_image_date")
    if image_bytes and image_date:
        satellite = st.session_state["satellite_name"]
        st.image(
            BytesIO(image_bytes),
            caption=f"NASA GIBS {satellite} true-colour image — {image_date}",
            width="stretch",
            alt=f"True-colour {satellite} image of the Brahmaputra bounding box for {image_date}.",
        )
        st.download_button(
            label="Download satellite image",
            data=image_bytes,
            file_name=f"brahmaputra_{satellite.lower().replace(' ', '_')}_{image_date}.png",
            mime="image/png",
            icon=":material/download:",
        )
    elif not satellite_error:
        st.info("Select a date and choose “Load satellite image” to request an image from NASA GIBS.")

    st.subheader("Upload a reference image", icon=":material/upload:")
    st.caption("PNG, JPEG, or GeoTIFF images from USGS, ESA, or another source can be previewed here.")

    uploaded_file = st.file_uploader(
        "Choose a satellite image",
        type=["png", "jpg", "jpeg", "tif", "tiff"],
        help="Upload Brahmaputra basin satellite image from USGS EarthExplorer or ESA Copernicus",
    )

    if uploaded_file is not None:
        try:
            uploaded_img = Image.open(uploaded_file)
            st.image(
                uploaded_img,
                caption=f"Uploaded satellite image: {uploaded_file.name}",
                width="stretch",
                alt=f"User-uploaded satellite image named {uploaded_file.name}.",
            )
            st.success(f"Image loaded: {uploaded_file.name} ({uploaded_img.size[0]} × {uploaded_img.size[1]} pixels)")
        except (OSError, ValueError) as exc:
            st.error(f"The uploaded file could not be read as an image: {exc}")

    st.markdown("""
    ### Satellite data sources

    | Source | Resolution | Best For | Cost |
    |--------|-----------|----------|------|
    | NASA GIBS | 250 m–1 km | Visual quick-look | Free |
    | USGS EarthExplorer | 15–30 m (Landsat) | Higher-resolution study | Free with registration |
    | ESA Copernicus | 10 m (Sentinel-2) | Water and flood mapping | Free with registration |
    """)

# ---------------------------------------------------------------------------
# PAGE 4: ML Flood Model
# ---------------------------------------------------------------------------
elif page == "ML Flood Model":
    st.header("CNN-LSTM flood model", icon=":material/model_training:")

    metrics_path = MODEL_DIR / "metrics.json"
    model_path = MODEL_DIR / "cnn_lstm_flood.npz"
    norm_stats_path = DATA_DIR / "normalization_stats.json"
    metrics = load_json(str(metrics_path), file_mtime(metrics_path))
    norm_stats = load_json(str(norm_stats_path), file_mtime(norm_stats_path))

    if metrics:
        test = metrics["test"]
        hybrid = test["CNN-LSTM (hybrid)"]
        st.subheader("Scores on the 2024 flood")
        st.caption(f"Trained on the 2020 flood. {hybrid['n']:,} test samples, "
                   f"{hybrid['flood_fraction']:.0%} flooded.")
        for column, label, key in zip(
            st.columns(5),
            ["ROC-AUC", "Accuracy", "Precision", "Recall", "F1 score"],
            ["roc_auc", "accuracy", "precision", "recall", "f1"],
        ):
            column.metric(label, f"{hybrid[key]:.3f}", border=True)
        if test["Distance only"]["roc_auc"] > hybrid["roc_auc"]:
            st.warning(
                f"Distance to the river alone reaches a ROC-AUC of "
                f"{test['Distance only']['roc_auc']:.3f} on the same samples, more than this model. "
                "Do not use the model for decisions."
            )
        st.dataframe(
            pd.DataFrame([
                {"Model": name, "ROC-AUC": m["roc_auc"], "PR-AUC": m["pr_auc"], "Brier": m["brier"]}
                for name, m in test.items() if not name.startswith("Hybrid calibrated")
            ]).style.format(precision=3),
            hide_index=True, width="stretch",
        )
        st.caption("(*) Persistence uses earlier flood maps of the test period; the other models do not.")

        for name, caption in (
            ("figure_5.1_roc_pr.png", "ROC and precision-recall curves"),
            ("figure_5.2_confusion_matrix.png", "Confusion matrices"),
            ("figure_5.3_training_history.png", "Training history"),
            ("figure_5.4_calibration.png", "Calibration"),
        ):
            show_image(f"figures/{name}", caption, caption)
    else:
        st.warning("Model metrics are unavailable. Run `python main.py` to generate them.")

    st.subheader("Flood-probability demonstration", icon=":material/query_stats:")
    st.caption(
        "The same rainfall and soil moisture are used for all seven days and the whole 5 x 5 cell "
        "patch. This is a model demonstration, not a validated operational forecast."
    )

    if model_path.exists() and norm_stats:
        rain_mean, _, soil_mean = norm_stats["temporal_means"]
        with st.form("flood_prediction"):
            rain_column, soil_column, distance_column = st.columns(3)
            rain = rain_column.number_input(
                "Rainfall (mm/day)", value=round(rain_mean, 1), min_value=0.0, max_value=500.0, step=1.0)
            soil = soil_column.number_input(
                "Soil moisture (m³/m³)", value=round(soil_mean, 2), min_value=0.0, max_value=1.0, step=0.01)
            distance = distance_column.number_input(
                "Distance to the river (km)", value=1.0, min_value=0.0, max_value=50.0, step=0.1)
            predict = st.form_submit_button(
                "Estimate probability", type="primary", icon=":material/play_arrow:")

        if predict:
            spatial, temporal = demonstration_input(rain, soil, distance, norm_stats)
            model = load_prediction_model(str(model_path), file_mtime(model_path))
            probability = float(np.ravel(model.predict_proba(spatial, temporal))[0])
            st.metric("Estimated flood probability", f"{probability:.3f}", border=True)
            largest = max(np.abs(spatial).max(), np.abs(temporal).max())
            if largest > 3:
                st.warning("An input lies far outside the training data, so the estimate is unreliable.")
    else:
        st.info("Train the model with `python main.py` to enable the probability demonstration.")

# ---------------------------------------------------------------------------
# PAGE 5: Susceptibility Map
# ---------------------------------------------------------------------------
elif page == "Flood Maps":
    st.header("Flood maps", icon=":material/map:")
    st.warning(
        "The model score is a research result for one small area. On this flood the distance to "
        "the river alone ranks the cells better. Do not use the maps for decisions."
    )
    for name, caption in (
        ("fig1_maps.png", "Share of observations in which each cell was flooded in (a) 2020 and "
                          "(b) 2024, and (c) mean score of the CNN-LSTM for 2024"),
        ("fig6_satellites.png", "The 2024 flood as three satellites saw it"),
        ("fig7_photos.png", "Sentinel-2 images before and during the 2024 flood (NASA GIBS)"),
    ):
        show_image(f"../paper/figures/{name}", caption, caption)

# ---------------------------------------------------------------------------
# PAGE 6: Data Tables
# ---------------------------------------------------------------------------
elif page == "Data Tables":
    st.header("Data tables", icon=":material/table_chart:")

    tab1, tab2, tab3, tab4 = st.tabs(
        ["Cleaned WSE", "Station summary", "Precipitation", "Flood maps"]
    )

    with tab1:
        if data is not None:
            st.dataframe(
                data.head(30),
                width="stretch",
                hide_index=True,
                alt="Sample of cleaned water-surface elevation observations.",
            )

    with tab2:
        if summary is not None:
            st.dataframe(
                summary.head(20),
                width="stretch",
                hide_index=True,
                alt="Summary statistics for the first twenty water-level stations.",
            )

    with tab3:
        if precip is not None:
            st.dataframe(
                precip.head(30),
                width="stretch",
                hide_index=True,
                alt="Sample of basin-average daily precipitation records.",
            )

    with tab4:
        if flood_labels is not None:
            st.dataframe(
                flood_labels,
                width="stretch",
                hide_index=True,
                alt="Cells observed, flooded and dry in every flood map, by date and satellite.",
            )

# ---------------------------------------------------------------------------
# Footer
# ---------------------------------------------------------------------------
st.caption(
    "Data sources: EO4FLOOD satellite altimetry, CHIRPS precipitation, and "
    "Sentinel-1, Sentinel-2, and VIIRS flood extent products."
)

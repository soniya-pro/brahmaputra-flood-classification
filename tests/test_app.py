"""
Opens the pages of app.py, checks the prediction panel against the stored
predictions, and tests the satellite page with a stand-in for the NASA server.

    python tests/test_app.py
"""
import datetime
import io
import json
import sys
from pathlib import Path
from unittest import mock

import numpy as np

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))
FAILED = []


def check(name, ok, detail=""):
    print(f"  [{'PASS' if ok else 'FAIL'}] {name} {detail}")
    if not ok:
        FAILED.append(name)


def open_page(name):
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(BASE / "app.py"), default_timeout=120).run()
    return at.sidebar.radio[0].set_value(name).run()


def test_pages():
    for name in ("Overview", "Station Analysis", "ML Flood Model", "Flood Maps", "Data Tables"):
        at = open_page(name)
        check(f"page {name} opens", not at.exception, "; ".join(e.value[:200] for e in at.exception))
        missing = [w.value for w in at.warning if "not found" in w.value or "unavailable" in w.value]
        check(f"page {name} finds its files", not missing, "; ".join(missing))


def probability(distance):
    at = open_page("ML Flood Model")
    at.number_input[2].set_value(distance)
    at.button[0].click().run()
    check(f"prediction at {distance} km runs", not at.exception)
    return float(next(m.value for m in at.metric if m.label == "Estimated flood probability"))


def test_prediction():
    near, far = probability(0.2), probability(5.0)
    check("values are probabilities that depend on the input",
          0 <= far <= 1 and 0 <= near <= 1 and near != far, f"{near:.3f} near, {far:.3f} far")
    from numpy_dl import HybridCNNLSTM
    data = np.load(BASE / "clean_graphs/ml_dataset/dataset.npz", allow_pickle=True)
    stats = json.loads((BASE / "clean_graphs/ml_dataset/normalization_stats.json").read_text())
    raw = data["spatial_raw"][0, :, 2, 2]
    z = (raw - stats["spatial_means"]) / np.array(stats["spatial_stds"])
    check("inputs are standardised as in data_prep.py",
          np.allclose(z, data["spatial"][0, :, 2, 2], atol=1e-3))
    model = HybridCNNLSTM.load(BASE / "clean_graphs/ml_models/cnn_lstm_flood.npz")
    p = np.ravel(model.predict_proba(data["spatial"][:200], data["temporal"][:200]))
    saved = np.load(BASE / "clean_graphs/ml_models/predictions.npz")
    check("loaded model gives the stored predictions",
          any(saved[k].shape[:1] == data["spatial"].shape[:1] and saved[k].ndim == 1
              and np.allclose(saved[k][:200], p, atol=1e-4) for k in saved.files))


def satellite_page(day, working):
    """Load the image of ``day`` while only the layers in ``working`` have one."""
    from PIL import Image

    def answer(url, params, **_):
        shade = 120 if any(w in params["LAYERS"] for w in working) else 0
        png = io.BytesIO()
        Image.new("RGB", (40, 20), (shade,) * 3).save(png, "PNG")
        return mock.Mock(content=png.getvalue(), headers={"Content-Type": "image/png"})

    with mock.patch("requests.get", answer):
        at = open_page("Satellite Imagery")
        at.date_input[0].set_value(day)
        return at.button[0].click().run()


def test_satellite_page():
    at = satellite_page(datetime.date(2024, 1, 1), ["NOAA20", "Terra"])
    check("satellite image loads", not at.exception and not at.warning
          and at.session_state["satellite_name"] == "VIIRS NOAA-20")
    at = satellite_page(datetime.date(2024, 1, 2), ["Aqua"])
    check("a blank image is replaced by another satellite", not at.exception
          and at.session_state["satellite_name"] == "MODIS Aqua")
    at = satellite_page(datetime.date(2024, 1, 3), [])
    check("a date without any image gives a message", not at.exception
          and any("no satellite" in w.value for w in at.warning)
          and "satellite_image_bytes" not in at.session_state)


if __name__ == "__main__":
    test_pages()
    test_prediction()
    test_satellite_page()
    print("ALL TESTS PASSED" if not FAILED else f"FAILED: {FAILED}")
    sys.exit(bool(FAILED))

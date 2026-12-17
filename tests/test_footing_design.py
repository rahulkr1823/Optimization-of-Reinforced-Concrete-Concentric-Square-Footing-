"""
Unit and integration tests for IS 456:2000 Square Footing Design,
Cost Optimization, ML Pipeline (ANN, RF, DT), and PDF Report Generation.
"""

from pathlib import Path
import joblib
import pytest

from src.is456_footing import FootingInput, CostRates, analyze_footing, get_tau_c
from src.optimizer import optimize_footing, conventional_manual_design
from src.ml_pipeline import MODEL_NAMES, predict_with_model
from src.report_generator import generate_pdf_report


def test_tau_c_is456_table19():
    # IS 456 Table 19 for M20, pt = 0.25% -> 0.36 MPa
    tau_c = get_tau_c(20.0, 0.25)
    assert abs(tau_c - 0.36) < 0.01


@pytest.mark.parametrize("load_kn,col_mm", [
    (500.0, 230.0),
    (1200.0, 400.0),
    (2000.0, 500.0),
    (2500.0, 600.0),
])
def test_optimizer_safer_and_cheaper_than_manual(load_kn: float, col_mm: float):
    inp = FootingInput(
        axial_load_kn=load_kn,
        sbc_kpa=200.0,
        col_width_mm=col_mm,
        fck_mpa=25.0,
        fy_mpa=500.0,
    )
    opt = optimize_footing(inp, clear_cover_mm=30.0)
    manual = conventional_manual_design(inp, clear_cover_mm=30.0)

    assert opt.is_safe is True
    assert manual.is_safe is True
    assert opt.bearing_ratio <= 1.0001
    assert opt.one_way_shear_ratio <= 1.0001
    assert opt.two_way_shear_ratio <= 1.0001
    assert opt.total_cost <= manual.total_cost
    assert opt.concrete_volume_m3 <= manual.concrete_volume_m3


def test_ml_bundle_and_pdf_report():
    root = Path(__file__).resolve().parent.parent
    bundle_path = root / "models" / "ml_bundle.joblib"
    assert bundle_path.exists(), "ML bundle should be pre-trained in models/ml_bundle.joblib"

    bundle = joblib.load(bundle_path)
    assert bundle["best_model_name"] in MODEL_NAMES

    inp = FootingInput(1200.0, 200.0, 400.0, 25.0, 500.0)
    rates = CostRates()
    manual_res = conventional_manual_design(inp, rates=rates, clear_cover_mm=30.0)
    opt_res = optimize_footing(inp, rates=rates, clear_cover_mm=30.0)

    ml_evals = {}
    for m_name in MODEL_NAMES:
        assert bundle["metrics"][m_name]["mean_R2"] > 0.99
        pred = predict_with_model(bundle, m_name, {
            "axial_load_kn": 1200.0,
            "sbc_kpa": 200.0,
            "col_width_mm": 400.0,
            "fck_mpa": 25.0,
            "fy_mpa": 500.0,
        })
        ev = analyze_footing(inp, pred["opt_width_m"], pred["opt_depth_mm"], clear_cover_mm=30.0, rates=rates)
        ml_evals[m_name] = ev

    pdf_bytes = generate_pdf_report(
        inp, 30.0, manual_res, opt_res, ml_evals, bundle["best_model_name"]
    )
    assert pdf_bytes.startswith(b"%PDF")

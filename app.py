"""
Vercel FastAPI Web Backend for:
Optimization of Reinforced Concrete Concentric Square Footing Under Axial Loading Conditions (IS 456:2000)
Serves the interactive HTML/CSS/JS platform and exposes JSON APIs for ANN, Random Forest, and Decision Tree.
"""

from __future__ import annotations

import csv
import json
import sys
import traceback
from pathlib import Path
from typing import Any, Dict, List

import joblib
import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel, Field

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.is456_footing import (
    CostRates,
    FootingAnalysisResult,
    FootingInput,
    analyze_footing,
    compute_foundation_depth_m,
)
from src.optimizer import conventional_manual_design, optimize_footing

MODEL_NAMES = [
    "Artificial Neural Network (ANN)",
    "Random Forest (RF)",
    "Decision Tree (DT)",
]

BUNDLE_PATH = ROOT_DIR / "models" / "ml_bundle.joblib"
METRICS_JSON_PATH = ROOT_DIR / "data" / "model_evaluation_metrics.json"
DATASET_CSV_PATH = ROOT_DIR / "data" / "footing_dataset.csv"
STATIC_HTML_PATH = ROOT_DIR / "static" / "index.html"

app = FastAPI(
    title="RC Square Footing ML Optimizer (IS 456:2000)",
    version="2.0.0",
)

_BUNDLE_CACHE: Dict[str, Any] | None = None


def get_bundle() -> Dict[str, Any]:
    global _BUNDLE_CACHE
    if _BUNDLE_CACHE is None:
        if not BUNDLE_PATH.exists():
            raise FileNotFoundError(f"Model bundle not found at {BUNDLE_PATH}")
        bundle = joblib.load(BUNDLE_PATH)
        for m in bundle.get("models", {}).values():
            if hasattr(m, "n_jobs"):
                m.n_jobs = 1
        _BUNDLE_CACHE = bundle
    return _BUNDLE_CACHE


def predict_single(bundle: Dict[str, Any], model_name: str, input_dict: Dict[str, float]) -> Dict[str, float]:
    feature_cols = bundle["feature_columns"]
    target_cols = bundle["target_columns"]
    model = bundle["models"][model_name]
    x_row = np.array([[float(input_dict[col]) for col in feature_cols]], dtype=float)
    y_hat = model.predict(x_row)[0]
    return {col: float(val) for col, val in zip(target_cols, y_hat)}


def snap_width_m(raw_w: float, col_mm: float) -> float:
    return max(col_mm / 1000.0 + 0.2, round(raw_w * 20.0) / 20.0)


def snap_depth_mm(raw_d: float) -> float:
    return max(150.0, round(raw_d / 25.0) * 25.0)


def result_to_dict(res: FootingAnalysisResult) -> Dict[str, Any]:
    return {
        "width_m": round(res.width_m, 3),
        "depth_overall_mm": round(res.depth_overall_mm, 1),
        "effective_depth_mm": round(res.effective_depth_mm, 1),
        "footing_dimension": f"{res.width_m:.2f} m x {res.width_m:.2f} m x {int(round(res.depth_overall_mm))} mm",
        "gross_bearing_kpa": round(res.gross_bearing_pressure_kpa, 2),
        "net_upward_pressure_kpa": round(res.net_upward_pressure_kpa, 2),
        "bearing_ratio": round(res.bearing_ratio, 3),
        "bearing_safe": bool(res.bearing_ratio <= 1.0),
        "mu_knm": round(res.bending_moment_knm, 2),
        "mu_lim_knm": round(res.mu_lim_knm, 2),
        "ast_required_mm2": round(res.ast_required_mm2, 1),
        "ast_min_mm2": round(res.ast_min_mm2, 1),
        "ast_provided_mm2": round(res.ast_provided_mm2, 1),
        "bar_dia_mm": int(res.bar_dia_mm),
        "num_bars_each_way": int(res.num_bars_each_way),
        "bar_spacing_mm": round(res.bar_spacing_mm, 0),
        "flexure_ratio": round(res.flexure_ratio, 3),
        "flexure_safe": bool(res.flexure_ratio <= 1.0),
        "vu1_kn": round(res.one_way_shear_kn, 2),
        "tau_v1_mpa": round(res.tau_v1_mpa, 3),
        "tau_c_mpa": round(res.tau_c_mpa, 3),
        "one_way_shear_ratio": round(res.one_way_shear_ratio, 3),
        "one_way_shear_safe": bool(res.one_way_shear_ratio <= 1.0),
        "vu2_kn": round(res.two_way_shear_kn, 2),
        "tau_p_mpa": round(res.tau_v2_mpa, 3),
        "tau_p_allow_mpa": round(res.tau_p_mpa, 3),
        "two_way_shear_ratio": round(res.two_way_shear_ratio, 3),
        "two_way_shear_safe": bool(res.two_way_shear_ratio <= 1.0),
        "ld_required_mm": round(res.ld_required_mm, 1),
        "ld_available_mm": round(res.ld_available_mm, 1),
        "ld_safe": bool(res.ld_ok),
        "concrete_volume_m3": round(res.concrete_volume_m3, 3),
        "steel_volume_m3": round(res.steel_volume_m3, 5),
        "steel_weight_kg": round(res.steel_weight_kg, 2),
        "excavation_volume_m3": round(res.excavation_volume_m3, 3),
        "formwork_area_m2": round(res.formwork_area_m2, 2),
        "total_cost": round(res.total_cost, 2),
        "is_safe": bool(res.is_safe),
    }


class DesignRequest(BaseModel):
    axial_load_kn: float = Field(1200.0, ge=500.0, le=2500.0)
    col_width_mm: float = Field(400.0, ge=230.0, le=600.0)
    sbc_kpa: float = 200.0
    fck_mpa: float = 25.0
    fy_mpa: float = 500.0
    clear_cover_mm: float = 30.0
    snap_safe: bool = True
    auto_depth: bool = True
    depth_found_m: float = 1.8
    conc_rate: float = Field(5750.0, ge=5000.0, le=6500.0)
    steel_rate: float = Field(68.0, ge=58.0, le=78.0)
    exc_rate: float = Field(265.0, ge=177.0, le=350.0)
    form_rate: float = Field(500.0, ge=323.0, le=700.0)


class BatchRequest(BaseModel):
    load_step_kn: int = Field(100, ge=50, le=100)
    col_width_mm: float = Field(400.0, ge=230.0, le=600.0)
    snap_safe: bool = True
    auto_depth: bool = True
    depth_found_m: float = 1.8
    conc_rate: float = 5750.0
    steel_rate: float = 68.0
    exc_rate: float = 265.0
    form_rate: float = 500.0


@app.get("/", response_class=HTMLResponse)
@app.get("/app.py", response_class=HTMLResponse)
def serve_home() -> HTMLResponse:
    if not STATIC_HTML_PATH.exists():
        return HTMLResponse("<h1>Frontend not found</h1>", status_code=404)
    return HTMLResponse(STATIC_HTML_PATH.read_text(encoding="utf-8"))


@app.get("/api/health")
def health_check() -> Dict[str, Any]:
    bundle = get_bundle()
    return {
        "status": "ok",
        "best_model_name": bundle["best_model_name"],
        "n_train": bundle["n_train"],
        "n_test": bundle["n_test"],
    }


@app.get("/api/metrics")
def get_metrics() -> JSONResponse:
    if METRICS_JSON_PATH.exists():
        data = json.loads(METRICS_JSON_PATH.read_text(encoding="utf-8"))
    else:
        bundle = get_bundle()
        data = {
            "best_model_name": bundle["best_model_name"],
            "n_train": bundle["n_train"],
            "n_test": bundle["n_test"],
            "models": bundle["metrics"],
        }
    bundle = get_bundle()
    data["feature_importances"] = bundle.get("feature_importances", {})
    return JSONResponse(data)


@app.get("/api/parity")
def get_parity(target: str = "opt_cost_inr") -> Dict[str, Any]:
    bundle = get_bundle()
    target_cols = bundle["target_columns"]
    if target not in target_cols:
        raise HTTPException(status_code=400, detail=f"Invalid target: {target}")
    t_idx = target_cols.index(target)
    y_true = [round(float(v), 4) for v in bundle["y_test"][:, t_idx]]
    preds = {}
    for m_name in MODEL_NAMES:
        preds[m_name] = [round(float(v), 4) for v in bundle["predictions"][m_name][:, t_idx]]
    return {"target": target, "y_true": y_true, "predictions": preds}


@app.get("/api/dataset")
def get_dataset(limit: int = 30) -> Dict[str, Any]:
    if not DATASET_CSV_PATH.exists():
        raise HTTPException(status_code=404, detail="Dataset CSV not found.")
    rows: List[Dict[str, Any]] = []
    with DATASET_CSV_PATH.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        columns = reader.fieldnames or []
        for idx, row in enumerate(reader):
            if idx < limit:
                rows.append(row)
        total_rows = idx + 1 if "idx" in locals() else 0
    return {
        "total_rows": total_rows,
        "columns": columns,
        "preview": rows,
    }


@app.post("/api/design")
def run_design(req: DesignRequest) -> Dict[str, Any]:
    try:
        return _run_design_impl(req)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}")


def _run_design_impl(req: DesignRequest) -> Dict[str, Any]:
    bundle = get_bundle()
    df_m = (
        compute_foundation_depth_m(req.axial_load_kn, req.col_width_mm, req.sbc_kpa)
        if req.auto_depth
        else req.depth_found_m
    )
    rates = CostRates(
        concrete_per_m3=req.conc_rate,
        steel_per_kg=req.steel_rate,
        excavation_per_m3=req.exc_rate,
        formwork_per_m2=req.form_rate,
        depth_of_foundation_m=df_m,
    )
    inp = FootingInput(
        axial_load_kn=req.axial_load_kn,
        sbc_kpa=req.sbc_kpa,
        col_width_mm=req.col_width_mm,
        fck_mpa=req.fck_mpa,
        fy_mpa=req.fy_mpa,
    )

    manual_res = conventional_manual_design(inp, rates=rates, clear_cover_mm=req.clear_cover_mm)
    opt_res = optimize_footing(inp, rates=rates, clear_cover_mm=req.clear_cover_mm)

    feat_dict = {
        "axial_load_kn": req.axial_load_kn,
        "sbc_kpa": req.sbc_kpa,
        "col_width_mm": req.col_width_mm,
        "fck_mpa": req.fck_mpa,
        "fy_mpa": req.fy_mpa,
    }

    algorithms = []
    best_name = bundle["best_model_name"]
    for m_name in MODEL_NAMES:
        raw_pred = predict_single(bundle, m_name, feat_dict)
        if req.snap_safe:
            w_m = snap_width_m(raw_pred["opt_width_m"], req.col_width_mm)
            d_mm = snap_depth_mm(raw_pred["opt_depth_mm"])
        else:
            w_m = max(req.col_width_mm / 1000.0 + 0.1, raw_pred["opt_width_m"])
            d_mm = max(150.0, raw_pred["opt_depth_mm"])

        ev = analyze_footing(inp, w_m, d_mm, clear_cover_mm=req.clear_cover_mm, rates=rates)
        if req.snap_safe and not ev.is_safe:
            ev = opt_res

        ev_dict = result_to_dict(ev)
        ev_dict["model_name"] = m_name
        ev_dict["is_best"] = m_name == best_name
        ev_dict["raw_pred"] = {
            "opt_width_m": round(raw_pred["opt_width_m"], 3),
            "opt_depth_mm": round(raw_pred["opt_depth_mm"], 1),
            "opt_ast_mm2": round(raw_pred["opt_ast_mm2"], 1),
        }
        ev_dict["conc_save_pct"] = round((1.0 - ev.concrete_volume_m3 / manual_res.concrete_volume_m3) * 100.0, 1)
        ev_dict["steel_save_pct"] = round((1.0 - ev.steel_weight_kg / manual_res.steel_weight_kg) * 100.0, 1)
        ev_dict["cost_save_pct"] = round((1.0 - ev.total_cost / manual_res.total_cost) * 100.0, 1)
        algorithms.append(ev_dict)

    return {
        "inputs": {
            "axial_load_kn": req.axial_load_kn,
            "col_width_mm": req.col_width_mm,
            "sbc_kpa": req.sbc_kpa,
            "fck_mpa": req.fck_mpa,
            "fy_mpa": req.fy_mpa,
            "clear_cover_mm": req.clear_cover_mm,
            "depth_of_foundation_m": df_m,
        },
        "best_model_name": best_name,
        "manual": result_to_dict(manual_res),
        "optimizer": result_to_dict(opt_res),
        "algorithms": algorithms,
    }


@app.post("/api/batch")
def run_batch(req: BatchRequest) -> Dict[str, Any]:
    bundle = get_bundle()
    loads = list(range(500, 2501, req.load_step_kn))
    rows = []
    for p_kn in loads:
        df_m = (
            compute_foundation_depth_m(float(p_kn), req.col_width_mm, 200.0)
            if req.auto_depth
            else req.depth_found_m
        )
        rates = CostRates(
            concrete_per_m3=req.conc_rate,
            steel_per_kg=req.steel_rate,
            excavation_per_m3=req.exc_rate,
            formwork_per_m2=req.form_rate,
            depth_of_foundation_m=df_m,
        )
        inp = FootingInput(float(p_kn), 200.0, req.col_width_mm, 25.0, 500.0)
        manual = conventional_manual_design(inp, rates=rates, clear_cover_mm=30.0)
        opt = optimize_footing(inp, rates=rates, clear_cover_mm=30.0)

        row: Dict[str, Any] = {
            "load_kn": p_kn,
            "col_mm": int(req.col_width_mm),
            "df_m": df_m,
            "manual_dim": f"{manual.width_m:.2f}x{manual.width_m:.2f}x{int(manual.depth_overall_mm)}",
            "manual_conc_m3": round(manual.concrete_volume_m3, 3),
            "manual_steel_kg": round(manual.steel_weight_kg, 2),
            "manual_cost_inr": round(manual.total_cost, 0),
        }
        feat_dict = {"axial_load_kn": float(p_kn), "col_width_mm": req.col_width_mm}
        for key, m_name in [("ann", MODEL_NAMES[0]), ("rf", MODEL_NAMES[1]), ("dt", MODEL_NAMES[2])]:
            pred = predict_single(bundle, m_name, feat_dict)
            w_m = snap_width_m(pred["opt_width_m"], req.col_width_mm) if req.snap_safe else pred["opt_width_m"]
            d_mm = snap_depth_mm(pred["opt_depth_mm"]) if req.snap_safe else pred["opt_depth_mm"]
            ev = analyze_footing(inp, w_m, d_mm, clear_cover_mm=30.0, rates=rates)
            if req.snap_safe and not ev.is_safe:
                ev = opt
            row[f"{key}_dim"] = f"{ev.width_m:.2f}x{ev.width_m:.2f}x{int(ev.depth_overall_mm)}"
            row[f"{key}_conc_m3"] = round(ev.concrete_volume_m3, 3)
            row[f"{key}_steel_kg"] = round(ev.steel_weight_kg, 2)
            row[f"{key}_cost_inr"] = round(ev.total_cost, 0)
            row[f"{key}_safe"] = ev.is_safe
            if key == "rf":
                row["rf_conc_save_pct"] = round((1.0 - ev.concrete_volume_m3 / manual.concrete_volume_m3) * 100.0, 1)
                row["rf_steel_save_pct"] = round((1.0 - ev.steel_weight_kg / manual.steel_weight_kg) * 100.0, 1)
                row["rf_cost_save_pct"] = round((1.0 - ev.total_cost / manual.total_cost) * 100.0, 1)
        rows.append(row)
    return {"count": len(rows), "rows": rows}

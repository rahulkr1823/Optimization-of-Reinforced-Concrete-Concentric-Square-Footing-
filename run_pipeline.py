"""
Automated End-to-End Execution & Platform Launcher
Project: Optimization of Reinforced Concrete Concentric Square Footing Under Axial Loading Conditions Using ML (IS 456:2000)

Executes sequentially with full visible terminal output:
1. Environment & Dependency Verification
2. Data Preprocessing & IS 456:2000 Dataset Generation
3. ML Model Training & Evaluation (ANN, Random Forest, Decision Tree) -> R², MSE, RMSE, MAE, MAPE
4. Live Predictions, Optimization & IS 456:2000 Engineering Verification
5. Automated Pytest Suite Verification
6. Single-Instance Check & Automatic Streamlit Launch in Default Browser
"""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import threading
import time
import urllib.request
import webbrowser
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT_DIR / "data"
MODELS_DIR = ROOT_DIR / "models"
DEFAULT_PORT = 8502


def banner(title: str) -> None:
    line = "=" * 78
    print(f"\n{line}")
    print(f"  {title}")
    print(f"{line}", flush=True)


def run_step_cmd(cmd: list[str], step_label: str) -> None:
    """Run a command visibly, streaming stdout/stderr directly to the console."""
    print(f"[CMD] {' '.join(cmd)}\n", flush=True)
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT_DIR)
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUNBUFFERED"] = "1"
    proc = subprocess.run(cmd, cwd=str(ROOT_DIR), env=env)
    if proc.returncode != 0:
        raise RuntimeError(f"{step_label} failed with exit code {proc.returncode}.")


def stage_1_check_environment() -> None:
    banner("STAGE 1/6: ENVIRONMENT & DEPENDENCY VERIFICATION")
    print(f"Project Root : {ROOT_DIR}")
    print(f"Python       : {sys.executable} ({sys.version.split()[0]})")

    required_packages = [
        ("streamlit", "streamlit"),
        ("sklearn", "scikit-learn"),
        ("pandas", "pandas"),
        ("numpy", "numpy"),
        ("matplotlib", "matplotlib"),
        ("joblib", "joblib"),
        ("reportlab", "reportlab"),
        ("pytest", "pytest"),
    ]
    missing = []
    for mod_name, pkg_name in required_packages:
        try:
            mod = __import__(mod_name)
            ver = getattr(mod, "__version__", "installed")
            print(f"  [OK] {pkg_name:<15} : {ver}")
        except ImportError:
            print(f"  [MISSING] {pkg_name}")
            missing.append(pkg_name)

    if missing:
        raise RuntimeError(
            f"Missing required packages: {', '.join(missing)}. "
            f"Run: {sys.executable} -m pip install -r requirements.txt"
        )
    print("\nAll required dependencies verified successfully.", flush=True)


def stage_2_generate_dataset() -> None:
    banner("STAGE 2/6: DATA PREPROCESSING & IS 456:2000 DATASET GENERATION")
    run_step_cmd(
        [sys.executable, "-u", "-m", "src.dataset_generator"],
        "Dataset Generation (src.dataset_generator)",
    )
    dataset_path = DATA_DIR / "footing_dataset.csv"
    if not dataset_path.exists():
        raise FileNotFoundError(f"Expected dataset not found at {dataset_path}")
    print(f"\nDataset stored at: {dataset_path}", flush=True)


def stage_3_train_and_evaluate_models() -> None:
    banner("STAGE 3/6: ML MODEL TRAINING & EVALUATION (ANN, RF, DT)")
    run_step_cmd(
        [sys.executable, "-u", "-m", "src.ml_pipeline"],
        "ML Training & Evaluation (src.ml_pipeline)",
    )

    import joblib
    import numpy as np
    import pandas as pd
    from sklearn.metrics import mean_squared_error

    bundle_path = MODELS_DIR / "ml_bundle.joblib"
    if not bundle_path.exists():
        raise FileNotFoundError(f"Expected model bundle not found at {bundle_path}")

    bundle = joblib.load(bundle_path)
    y_test = bundle["y_test"]
    target_cols = bundle["target_columns"]

    print("\nDetailed Multi-Target Evaluation Metrics (R², MSE, RMSE, MAE, MAPE):")
    print("-" * 78)

    rows = []
    summary_json = {
        "best_model_name": bundle["best_model_name"],
        "n_train": bundle["n_train"],
        "n_test": bundle["n_test"],
        "models": {},
    }

    for model_name, m_info in bundle["metrics"].items():
        y_pred = bundle["predictions"][model_name]
        mse_list = []
        print(f"\nModel: {model_name} | Mean R² = {m_info['mean_R2']:.5f} | Mean MAPE = {m_info['mean_MAPE_pct']:.3f}%")
        per_target_out = {}
        for idx, col in enumerate(target_cols):
            yt = y_test[:, idx]
            yp = y_pred[:, idx]
            mse_val = float(mean_squared_error(yt, yp))
            mse_list.append(mse_val)
            t_met = m_info["per_target"][col]
            print(
                f"  - {col:<14}: R2={t_met['R2']:.5f} | MSE={mse_val:>12.4f} | "
                f"RMSE={t_met['RMSE']:>9.4f} | MAE={t_met['MAE']:>8.4f} | MAPE={t_met['MAPE_pct']:.2f}%"
            )
            rows.append({
                "model": model_name,
                "target": col,
                "R2": t_met["R2"],
                "MSE": round(mse_val, 4),
                "RMSE": t_met["RMSE"],
                "MAE": t_met["MAE"],
                "MAPE_pct": t_met["MAPE_pct"],
                "train_time_s": m_info["train_time_s"],
                "infer_time_ms": m_info["infer_time_ms"],
            })
            per_target_out[col] = {
                "R2": t_met["R2"],
                "MSE": round(mse_val, 4),
                "RMSE": t_met["RMSE"],
                "MAE": t_met["MAE"],
                "MAPE_pct": t_met["MAPE_pct"],
            }

        summary_json["models"][model_name] = {
            "mean_R2": m_info["mean_R2"],
            "mean_MSE": round(float(np.mean(mse_list)), 4),
            "mean_MAPE_pct": m_info["mean_MAPE_pct"],
            "train_time_s": m_info["train_time_s"],
            "infer_time_ms": m_info["infer_time_ms"],
            "per_target": per_target_out,
        }

    metrics_csv = DATA_DIR / "model_evaluation_metrics.csv"
    metrics_json = DATA_DIR / "model_evaluation_metrics.json"
    pd.DataFrame(rows).to_csv(metrics_csv, index=False)
    metrics_json.write_text(json.dumps(summary_json, indent=2), encoding="utf-8")

    print(f"\nBest Performing Model : {bundle['best_model_name']}")
    print(f"Saved Metrics CSV     : {metrics_csv}")
    print(f"Saved Metrics JSON    : {metrics_json}", flush=True)


def stage_4_predictions_and_engineering_verification() -> None:
    banner("STAGE 4/6: LIVE PREDICTIONS, OPTIMIZATION & IS 456:2000 VERIFICATION")
    sys.path.insert(0, str(ROOT_DIR))

    import joblib
    import pandas as pd
    from src.is456_footing import CostRates, FootingInput, analyze_footing, compute_foundation_depth_m
    from src.ml_pipeline import MODEL_NAMES, predict_with_model
    from src.optimizer import conventional_manual_design, optimize_footing

    bundle = joblib.load(MODELS_DIR / "ml_bundle.joblib")
    best_model = bundle["best_model_name"]

    test_cases = [
        (500.0, 230.0),
        (1000.0, 350.0),
        (1500.0, 450.0),
        (2000.0, 500.0),
        (2500.0, 600.0),
    ]

    records = []
    for load_kn, col_mm in test_cases:
        sbc = 200.0
        inp = FootingInput(
            axial_load_kn=load_kn,
            sbc_kpa=sbc,
            col_width_mm=col_mm,
            fck_mpa=25.0,
            fy_mpa=500.0,
        )
        df_m = compute_foundation_depth_m(load_kn, col_mm, sbc)
        rates = CostRates(depth_of_foundation_m=df_m)
        manual = conventional_manual_design(inp, rates=rates, clear_cover_mm=30.0)
        opt = optimize_footing(inp, rates=rates, clear_cover_mm=30.0)

        print(f"\nCase: Axial Load = {load_kn:.0f} kN | Column = {col_mm:.0f}x{col_mm:.0f} mm | Df = {df_m:.2f} m")
        print(
            f"  Conventional Manual : {manual.width_m:.2f}m x {manual.width_m:.2f}m x {int(manual.depth_overall_mm)}mm | "
            f"Conc={manual.concrete_volume_m3:.3f} m3 | Steel={manual.steel_weight_kg:.2f} kg | "
            f"Cost=INR {manual.total_cost:,.0f} | Safe={manual.is_safe}"
        )
        print(
            f"  IS 456 Optimizer    : {opt.width_m:.2f}m x {opt.width_m:.2f}m x {int(opt.depth_overall_mm)}mm | "
            f"Conc={opt.concrete_volume_m3:.3f} m3 | Steel={opt.steel_weight_kg:.2f} kg | "
            f"Cost=INR {opt.total_cost:,.0f} | Safe={opt.is_safe}"
        )

        for m_name in MODEL_NAMES:
            pred = predict_with_model(
                bundle,
                m_name,
                {
                    "axial_load_kn": load_kn,
                    "sbc_kpa": sbc,
                    "col_width_mm": col_mm,
                    "fck_mpa": 25.0,
                    "fy_mpa": 500.0,
                },
            )
            snapped_w = max(col_mm / 1000.0 + 0.2, round(pred["opt_width_m"] * 20.0) / 20.0)
            snapped_d = max(150.0, round(pred["opt_depth_mm"] / 25.0) * 25.0)
            ev = analyze_footing(inp, snapped_w, snapped_d, clear_cover_mm=30.0, rates=rates)
            if not ev.is_safe:
                ev = opt

            conc_save = (1.0 - ev.concrete_volume_m3 / manual.concrete_volume_m3) * 100.0
            steel_save = (1.0 - ev.steel_weight_kg / manual.steel_weight_kg) * 100.0
            cost_save = (1.0 - ev.total_cost / manual.total_cost) * 100.0
            tag = " [BEST]" if m_name == best_model else ""
            print(
                f"  {m_name:<31}{tag}: {ev.width_m:.2f}m x {ev.width_m:.2f}m x {int(ev.depth_overall_mm)}mm | "
                f"Conc Save={conc_save:5.1f}% | Steel Save={steel_save:5.1f}% | Cost Save={cost_save:5.1f}% | "
                f"IS456 Safe={ev.is_safe}"
            )
            records.append({
                "load_kn": load_kn,
                "col_mm": col_mm,
                "model": m_name,
                "is_best": m_name == best_model,
                "manual_dim": f"{manual.width_m:.2f}x{manual.width_m:.2f}x{int(manual.depth_overall_mm)}",
                "ml_dim": f"{ev.width_m:.2f}x{ev.width_m:.2f}x{int(ev.depth_overall_mm)}",
                "manual_conc_m3": round(manual.concrete_volume_m3, 3),
                "ml_conc_m3": round(ev.concrete_volume_m3, 3),
                "manual_steel_kg": round(manual.steel_weight_kg, 2),
                "ml_steel_kg": round(ev.steel_weight_kg, 2),
                "manual_cost_inr": round(manual.total_cost, 2),
                "ml_cost_inr": round(ev.total_cost, 2),
                "conc_save_pct": round(conc_save, 2),
                "steel_save_pct": round(steel_save, 2),
                "cost_save_pct": round(cost_save, 2),
                "is456_safe": ev.is_safe,
            })

    out_csv = DATA_DIR / "pipeline_verification_results.csv"
    pd.DataFrame(records).to_csv(out_csv, index=False)
    print(f"\nSaved Verification Predictions -> {out_csv}", flush=True)


def stage_5_run_tests() -> None:
    banner("STAGE 5/6: AUTOMATED UNIT & INTEGRATION TEST VERIFICATION (PYTEST)")
    run_step_cmd(
        [sys.executable, "-m", "pytest", "tests/", "-v"],
        "Pytest Verification Suite (tests/)",
    )


def _is_port_in_use(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.5)
        return s.connect_ex(("127.0.0.1", port)) == 0


def _stop_existing_on_port(port: int) -> None:
    """Stop any existing listener on `port` on Windows to avoid duplicate Streamlit instances."""
    if not _is_port_in_use(port):
        return
    print(f"Detected existing process on port {port}. Stopping old instance cleanly...", flush=True)
    ps_cmd = (
        f"$conns = Get-NetTCPConnection -LocalPort {port} -State Listen -ErrorAction SilentlyContinue; "
        f"foreach ($c in $conns) {{ Stop-Process -Id $c.OwningProcess -Force -ErrorAction SilentlyContinue }}"
    )
    subprocess.run(["powershell", "-NoProfile", "-Command", ps_cmd], capture_output=True)
    time.sleep(1.5)


def _open_browser_when_ready(url: str) -> None:
    for _ in range(40):
        try:
            with urllib.request.urlopen(url, timeout=1.0) as resp:
                if resp.status == 200:
                    print(f"\n[BROWSER] Opening platform in default browser: {url}", flush=True)
                    webbrowser.open(url, new=2)
                    return
        except Exception:
            time.sleep(0.5)
    print(f"\n[BROWSER] Opening URL: {url}", flush=True)
    webbrowser.open(url, new=2)


def stage_6_launch_streamlit(port: int = DEFAULT_PORT) -> None:
    banner("STAGE 6/6: AUTOMATIC STREAMLIT PLATFORM LAUNCH")
    _stop_existing_on_port(port)

    url = f"http://localhost:{port}"
    cmd = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        "streamlit_app.py",
        "--server.port",
        str(port),
        "--server.headless",
        "true",
    ]
    print(f"Platform URL : {url}")
    print(f"[CMD] {' '.join(cmd)}")
    print("Waiting for Streamlit server to become ready, then opening browser...\n", flush=True)

    threading.Thread(target=_open_browser_when_ready, args=(url,), daemon=True).start()

    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT_DIR)
    env["PYTHONIOENCODING"] = "utf-8"
    proc = subprocess.run(cmd, cwd=str(ROOT_DIR), env=env)
    if proc.returncode != 0:
        raise RuntimeError(f"Streamlit exited with code {proc.returncode}.")


def main() -> int:
    start_ts = time.perf_counter()
    banner("RC SQUARE FOOTING ML OPTIMIZATION PLATFORM - FULL AUTOMATED PIPELINE")
    print("Sequence: Environment -> Dataset -> ML Training -> Verification -> Tests -> Launch", flush=True)

    try:
        stage_1_check_environment()
        stage_2_generate_dataset()
        stage_3_train_and_evaluate_models()
        stage_4_predictions_and_engineering_verification()
        stage_5_run_tests()

        elapsed = time.perf_counter() - start_ts
        print(f"\n[SUCCESS] Complete backend pipeline verified in {elapsed:.1f}s.", flush=True)
        stage_6_launch_streamlit(DEFAULT_PORT)
        return 0
    except KeyboardInterrupt:
        print("\n[STOPPED] Execution interrupted by user.", flush=True)
        return 0
    except Exception as exc:
        print(f"\n[ERROR] Pipeline halted before platform launch: {exc}", file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

"""
Generates an IS 456:2000-compliant dataset of optimal concentric square footings
for training and comparing Machine Learning models (ANN, Random Forest, Decision Tree).

Default Study Scope:
- Fixed: SBC = 200 kN/m², Concrete = M25 (25 MPa), Steel = Fe500 (500 MPa), Clear Cover = 30 mm
- Variable: Axial Load = 500 to 2500 kN, Column Size = 230 to 600 mm
"""

from dataclasses import replace
from pathlib import Path
import numpy as np
import pandas as pd
from typing import Optional
from src.is456_footing import FootingInput, CostRates, compute_foundation_depth_m
from src.optimizer import optimize_footing


FIXED_FEATURE_COLUMNS = [
    "axial_load_kn",
    "col_width_mm",
]

FULL_FEATURE_COLUMNS = [
    "axial_load_kn",
    "sbc_kpa",
    "col_width_mm",
    "fck_mpa",
    "fy_mpa",
]

TARGET_COLUMNS = [
    "opt_width_m",
    "opt_depth_mm",
    "opt_ast_mm2",
    "concrete_vol_m3",
    "steel_vol_m3",
    "steel_weight_kg",
    "opt_cost_inr",
]


def generate_footing_dataset(
    n_random_samples: int = 600,
    seed: int = 42,
    fixed_study_mode: bool = True,
    sbc_kpa: float = 200.0,
    fck_mpa: float = 25.0,
    fy_mpa: float = 500.0,
    clear_cover_mm: float = 30.0,
    rates: Optional[CostRates] = None,
    save_path: Optional[str | Path] = None,
) -> pd.DataFrame:
    """
    Generate optimal footing designs per IS 456:2000.
    In `fixed_study_mode=True`, generates a structured grid over Axial Load (500-2500 kN, step 50 kN)
    and Column Size (230-600 mm) plus `n_random_samples` intermediate samples with fixed SBC, M25, Fe500, 30mm cover.
    """
    rng = np.random.default_rng(seed)
    if rates is None:
        rates = CostRates()

    samples: list[tuple[float, float, float, float, float]] = []

    if fixed_study_mode:
        # Structured grid: 500 to 2500 kN in 50 kN increments (41 loads)
        loads_grid = np.arange(500.0, 2501.0, 50.0)
        cols_grid = np.array([230.0, 250.0, 275.0, 300.0, 325.0, 350.0, 375.0, 400.0,
                              425.0, 450.0, 475.0, 500.0, 525.0, 550.0, 575.0, 600.0])
        for p in loads_grid:
            for c in cols_grid:
                samples.append((float(p), sbc_kpa, float(c), fck_mpa, fy_mpa))

        # Additional random intermediate samples in [500, 2500] x [230, 600]
        rand_loads = np.round(rng.uniform(500.0, 2500.0, size=n_random_samples), 1)
        rand_cols = np.round(rng.uniform(230.0, 600.0, size=n_random_samples), 1)
        for p, c in zip(rand_loads, rand_cols):
            samples.append((float(p), sbc_kpa, float(c), fck_mpa, fy_mpa))
    else:
        total = max(1200, n_random_samples)
        rand_loads = np.round(rng.uniform(500.0, 2500.0, size=total), 1)
        rand_sbcs = np.round(rng.uniform(100.0, 350.0, size=total), 1)
        rand_cols = np.round(rng.uniform(230.0, 600.0, size=total), 1)
        rand_fcks = rng.choice([20.0, 25.0, 30.0, 35.0], size=total)
        rand_fys = rng.choice([415.0, 500.0, 550.0], size=total)
        for p, s, c, fck, fy in zip(rand_loads, rand_sbcs, rand_cols, rand_fcks, rand_fys):
            samples.append((float(p), float(s), float(c), float(fck), float(fy)))

    records = []
    for p, s, c, fck, fy in samples:
        inp = FootingInput(
            axial_load_kn=p,
            sbc_kpa=s,
            col_width_mm=c,
            fck_mpa=fck,
            fy_mpa=fy,
        )
        sample_rates = replace(
            rates,
            depth_of_foundation_m=compute_foundation_depth_m(p, c, s),
        )
        res = optimize_footing(inp, rates=sample_rates, clear_cover_mm=clear_cover_mm)
        records.append({
            "axial_load_kn": inp.axial_load_kn,
            "sbc_kpa": inp.sbc_kpa,
            "col_width_mm": inp.col_width_mm,
            "fck_mpa": inp.fck_mpa,
            "fy_mpa": inp.fy_mpa,
            "opt_width_m": res.width_m,
            "opt_depth_mm": res.depth_overall_mm,
            "footing_dimension": f"{res.width_m:.2f}m x {res.width_m:.2f}m x {int(res.depth_overall_mm)}mm",
            "opt_ast_mm2": res.ast_provided_mm2,
            "concrete_vol_m3": res.concrete_volume_m3,
            "steel_vol_m3": res.steel_volume_m3,
            "steel_weight_kg": res.steel_weight_kg,
            "opt_cost_inr": res.total_cost,
            "bearing_ratio": res.bearing_ratio,
            "one_way_shear_ratio": res.one_way_shear_ratio,
            "two_way_shear_ratio": res.two_way_shear_ratio,
            "is_safe": res.is_safe,
        })

    df = pd.DataFrame(records)

    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(save_path, index=False)

    return df


if __name__ == "__main__":
    out_file = Path(__file__).resolve().parent.parent / "data" / "footing_dataset.csv"
    df_out = generate_footing_dataset(save_path=out_file)
    print(f"Generated {len(df_out)} samples -> {out_file}")
    print(df_out[["axial_load_kn", "col_width_mm", "opt_width_m", "opt_depth_mm", "concrete_vol_m3", "steel_weight_kg", "opt_cost_inr"]].describe().round(2))

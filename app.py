"""
Streamlit Platform:
Optimization of Reinforced Concrete Concentric Square Footing Under Axial Loading Conditions
Using Machine Learning Techniques (IS 456:2000)
"""

from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import streamlit as st

from src.is456_footing import (
    FootingInput,
    CostRates,
    FootingAnalysisResult,
    analyze_footing,
    compute_foundation_depth_m,
)
from src.optimizer import optimize_footing, conventional_manual_design
from src.dataset_generator import generate_footing_dataset
from src.ml_pipeline import (
    MODEL_NAMES,
    train_and_evaluate_models,
    predict_with_model,
)
from src.visualizer import (
    plot_footing_drawing,
    plot_model_comparison_bars,
    plot_actual_vs_predicted,
    plot_feature_importance,
)
from src.report_generator import generate_pdf_report


ROOT_DIR = Path(__file__).resolve().parent
DATA_PATH = ROOT_DIR / "data" / "footing_dataset.csv"
MODEL_PATH = ROOT_DIR / "models" / "ml_bundle.joblib"


st.set_page_config(
    page_title="RC Square Footing ML Optimizer (IS 456:2000)",
    page_icon="🏗️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# High-end Shades-of-Blue UI Styling
st.markdown("""
<style>
    /* Global compact typography & spacing */
    .block-container {
        padding-top: 1.4rem;
        padding-bottom: 2rem;
        max-width: 1440px;
    }
    html, body, [class*="css"] {
        font-size: 14px;
        color: #0F172A;
    }
    h1, h2, h3 {
        color: #0B1F3A;
        letter-spacing: -0.01em;
    }
    .section-title {
        font-size: 1.08rem;
        font-weight: 700;
        color: #0B1F3A;
        margin: 0.4rem 0 0.65rem 0;
        padding-left: 0.55rem;
        border-left: 4px solid #1D4ED8;
    }

    /* Top Header Banner (Deep Navy -> Royal Blue -> Steel Blue) */
    .main-header {
        background: linear-gradient(115deg, #0B1F3A 0%, #1E3A8A 55%, #2563EB 100%);
        padding: 1.05rem 1.4rem;
        border-radius: 12px;
        color: #FFFFFF;
        margin-bottom: 1rem;
        box-shadow: 0 4px 16px rgba(15, 23, 42, 0.14);
        border: 1px solid rgba(147, 197, 253, 0.25);
    }
    .main-header h2 {
        margin: 0;
        font-size: 1.22rem;
        font-weight: 700;
        color: #FFFFFF;
        line-height: 1.3;
    }
    .main-header p {
        margin: 0.3rem 0 0 0;
        font-size: 0.84rem;
        color: #DBEAFE;
        font-weight: 400;
    }

    /* Sidebar polish */
    section[data-testid="stSidebar"] {
        background-color: #EBF2FE;
        border-right: 1px solid #BFDBFE;
    }
    section[data-testid="stSidebar"] h2, section[data-testid="stSidebar"] h3 {
        font-size: 1.02rem;
        color: #0B1F3A;
    }

    /* Tabs styling */
    .stTabs [data-baseweb="tab-list"] {
        gap: 6px;
        background-color: #E2ECFC;
        padding: 5px;
        border-radius: 10px;
        border: 1px solid #BFDBFE;
    }
    .stTabs [data-baseweb="tab"] {
        height: 36px;
        border-radius: 7px;
        padding: 0 14px;
        font-size: 0.85rem;
        font-weight: 600;
        color: #1E3A8A;
    }
    .stTabs [aria-selected="true"] {
        background-color: #1D4ED8 !important;
        color: #FFFFFF !important;
        box-shadow: 0 2px 6px rgba(29, 78, 216, 0.28);
    }

    /* Algorithm Cards */
    .algo-card {
        background: #FFFFFF;
        border: 1px solid #CBD5E1;
        border-top: 4px solid #3B82F6;
        border-radius: 11px;
        padding: 0.85rem 0.9rem;
        box-shadow: 0 2px 10px rgba(15, 23, 42, 0.05);
        margin-bottom: 0.6rem;
    }
    .algo-card-best {
        background: linear-gradient(180deg, #F0F6FF 0%, #FFFFFF 35%);
        border: 1.5px solid #2563EB;
        border-top: 4px solid #1E3A8A;
        box-shadow: 0 4px 16px rgba(37, 99, 235, 0.12);
    }
    .algo-card-header {
        display: flex;
        justify-content: space-between;
        align-items: center;
        gap: 6px;
        padding-bottom: 0.55rem;
        margin-bottom: 0.65rem;
        border-bottom: 1px solid #E2E8F0;
    }
    .algo-title {
        font-size: 0.98rem;
        font-weight: 700;
        color: #0B1F3A;
        white-space: nowrap;
    }
    .badge-row {
        display: flex;
        gap: 4px;
        align-items: center;
        flex-shrink: 0;
    }
    .best-badge {
        background-color: #1D4ED8;
        color: #FFFFFF;
        padding: 2px 7px;
        border-radius: 999px;
        font-weight: 700;
        font-size: 0.68rem;
        letter-spacing: 0.03em;
    }
    .safe-badge {
        background-color: #DCFCE7;
        color: #166534;
        border: 1px solid #86EFAC;
        padding: 2px 7px;
        border-radius: 999px;
        font-weight: 700;
        font-size: 0.68rem;
    }
    .warn-badge {
        background-color: #FEF3C7;
        color: #92400E;
        border: 1px solid #FCD34D;
        padding: 2px 7px;
        border-radius: 999px;
        font-weight: 700;
        font-size: 0.68rem;
    }

    /* Compact 3-column Metric Grid inside cards */
    .kpi-grid {
        display: grid;
        grid-template-columns: repeat(3, 1fr);
        gap: 6px;
        margin-bottom: 0.55rem;
    }
    .kpi-box {
        background-color: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-radius: 7px;
        padding: 0.42rem 0.48rem;
    }
    .kpi-label {
        font-size: 0.69rem;
        font-weight: 600;
        color: #475569;
        text-transform: uppercase;
        letter-spacing: 0.02em;
        margin-bottom: 2px;
    }
    .kpi-val {
        font-size: 0.96rem;
        font-weight: 700;
        color: #0B1F3A;
        line-height: 1.2;
    }
    .kpi-delta {
        font-size: 0.68rem;
        font-weight: 600;
        color: #1D4ED8;
        margin-top: 2px;
    }
    .kpi-delta-green {
        color: #047857;
    }

    .dim-banner {
        background-color: #EFF6FF;
        border: 1px solid #BFDBFE;
        border-radius: 7px;
        padding: 0.36rem 0.6rem;
        font-size: 0.8rem;
        color: #1E3A8A;
        font-weight: 600;
        text-align: center;
        margin-bottom: 0.55rem;
    }

    /* Compact IS 456 Evaluation Table inside cards */
    .is-table {
        width: 100%;
        border-collapse: collapse;
        font-size: 0.74rem;
        margin-top: 0.25rem;
        margin-bottom: 0.45rem;
        border-radius: 6px;
        overflow: hidden;
    }
    .is-table th {
        background-color: #1E3A8A;
        color: #FFFFFF;
        text-align: left;
        padding: 5px 6px;
        font-weight: 600;
        font-size: 0.71rem;
    }
    .is-table td {
        padding: 4px 6px;
        border-bottom: 1px solid #E2E8F0;
        color: #0F172A;
    }
    .is-table tr:nth-child(even) td {
        background-color: #F4F8FF;
    }
    .card-footer-note {
        font-size: 0.73rem;
        color: #334155;
        background-color: #F8FAFC;
        border-radius: 6px;
        padding: 0.35rem 0.5rem;
        border: 1px solid #E2E8F0;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_ml_bundle():
    if MODEL_PATH.exists():
        return joblib.load(MODEL_PATH)
    if DATA_PATH.exists():
        df = pd.read_csv(DATA_PATH)
    else:
        df = generate_footing_dataset(save_path=DATA_PATH)
    return train_and_evaluate_models(df, save_path=MODEL_PATH)


@st.cache_data
def load_dataset():
    if DATA_PATH.exists():
        return pd.read_csv(DATA_PATH)
    return generate_footing_dataset(save_path=DATA_PATH)


bundle = load_ml_bundle()
df_dataset = load_dataset()


# ---------------- HEADER ----------------
st.markdown("""
<div class="main-header">
    <h2>🏗️ Optimization of Reinforced Concrete Concentric Square Footing Under Axial Loading Conditions Using Machine Learning</h2>
    <p>IS 456:2000 Limit State Design • Automatic 3-Formula Structural Evaluation • ANN vs Random Forest vs Decision Tree</p>
</div>
""", unsafe_allow_html=True)


# ---------------- MAIN PAGE USER INPUTS ----------------
st.markdown('<div class="section-title">Design Input Parameters</div>', unsafe_allow_html=True)
in_col1, in_col2, in_col3 = st.columns([1.2, 1.2, 1.4])

with in_col1:
    axial_load_kn = st.number_input(
        "Axial Service Load P (kN) [500 – 2500]",
        min_value=500.0,
        max_value=2500.0,
        value=1200.0,
        step=50.0,
        help="Enter axial load between 500 kN and 2500 kN (increment 50–100 kN).",
    )

with in_col2:
    col_width_mm = st.number_input(
        "Square Column Size bc (mm) [230 – 600]",
        min_value=230.0,
        max_value=600.0,
        value=400.0,
        step=10.0,
        help="Enter square column width between 230 mm and 600 mm.",
    )

with in_col3:
    unlock_fixed = st.checkbox("Customize Fixed Parameters (SBC, M25, Fe500, Cover)", value=False)
    if unlock_fixed:
        fc1, fc2 = st.columns(2)
        with fc1:
            sbc_kpa = st.number_input("SBC (kN/m²)", 50.0, 600.0, 200.0, 10.0)
            fck_mpa = float(st.selectbox("Concrete (fck)", [20, 25, 30, 35, 40], index=1))
        with fc2:
            fy_mpa = float(st.selectbox("Steel (fy)", [415, 500, 550], index=1))
            clear_cover_mm = st.number_input("Cover (mm)", 20.0, 75.0, 30.0, 5.0)
    else:
        sbc_kpa = 200.0
        fck_mpa = 25.0
        fy_mpa = 500.0
        clear_cover_mm = 30.0
        st.info("**Fixed Constants:** SBC = `200 kN/m²` | Concrete = `M25` | Steel = `Fe 500` | Cover = `30 mm`")


# ---------------- SIDEBAR OPTIONS ----------------
with st.sidebar:
    st.header("⚙️ Solver & Cost Settings")
    snap_safe = st.checkbox(
        "Snap ML predictions to practical 50mm/25mm safe increments",
        value=True,
        help="Ensures ML-predicted dimensions are rounded to practical construction steps and satisfy all IS 456 checks.",
    )

    with st.expander("💰 Unit Cost Rates (INR)", expanded=True):
        conc_rate = st.number_input("Concrete (₹/m³) [5000–6500]", 5000.0, 6500.0, 5750.0, 50.0)
        steel_rate = st.number_input("Steel (₹/kg) [58–78]", 58.0, 78.0, 68.0, 1.0)
        exc_rate = st.number_input("Excavation (₹/m³) [177–350]", 177.0, 350.0, 265.0, 1.0)
        form_rate = st.number_input("Formwork (₹/m²) [323–700]", 323.0, 700.0, 500.0, 1.0)

        auto_depth = st.checkbox(
            "Auto Foundation Depth from Column & Footing Dimensions",
            value=True,
            help="Computes foundation depth Df (m) from column size (bc) and estimated footing dimensions (B, D).",
        )
        auto_depth_val = compute_foundation_depth_m(axial_load_kn, col_width_mm, sbc_kpa)
        if auto_depth:
            depth_found = auto_depth_val
            st.info(
                f"**Foundation Depth ($D_f$):** `{depth_found:.1f} m` "
                f"(derived from Col = `{int(col_width_mm)} mm` & Load = `{int(axial_load_kn)} kN`)"
            )
        else:
            depth_found = st.number_input("Foundation Depth (m)", 1.0, 3.0, auto_depth_val, 0.1)


rates = CostRates(
    concrete_per_m3=conc_rate,
    steel_per_kg=steel_rate,
    excavation_per_m3=exc_rate,
    formwork_per_m2=form_rate,
    depth_of_foundation_m=depth_found,
)

footing_inp = FootingInput(
    axial_load_kn=axial_load_kn,
    sbc_kpa=sbc_kpa,
    col_width_mm=col_width_mm,
    fck_mpa=fck_mpa,
    fy_mpa=fy_mpa,
)


def _evaluate_ml_prediction(model_name: str) -> tuple[dict, FootingAnalysisResult]:
    pred = predict_with_model(
        bundle,
        model_name,
        {
            "axial_load_kn": axial_load_kn,
            "sbc_kpa": sbc_kpa,
            "col_width_mm": col_width_mm,
            "fck_mpa": fck_mpa,
            "fy_mpa": fy_mpa,
        },
    )
    b_pred = max(0.8, pred["opt_width_m"])
    d_pred = max(200.0, pred["opt_depth_mm"])
    ast_pred = max(100.0, pred["opt_ast_mm2"])

    if snap_safe:
        # Round to practical 0.05 m (50 mm) width & 25 mm depth
        b_use = np.ceil(b_pred / 0.05) * 0.05
        d_use = np.ceil(d_pred / 25.0) * 25.0
        res = analyze_footing(
            footing_inp, width_m=float(b_use), depth_overall_mm=float(d_use),
            ast_provided_mm2=None, clear_cover_mm=clear_cover_mm, rates=rates
        )
        # If marginally unsafe due to ML rounding, step up D by 25mm until safe
        tries = 0
        while not res.is_safe and tries < 10:
            if res.bearing_ratio > 1.0001:
                b_use = round(b_use + 0.05, 4)
            else:
                d_use += 25.0
            res = analyze_footing(
                footing_inp, width_m=float(b_use), depth_overall_mm=float(d_use),
                ast_provided_mm2=None, clear_cover_mm=clear_cover_mm, rates=rates
            )
            tries += 1
        return pred, res
    else:
        res = analyze_footing(
            footing_inp, width_m=float(b_pred), depth_overall_mm=float(d_pred),
            ast_provided_mm2=float(ast_pred), clear_cover_mm=clear_cover_mm, rates=rates
        )
        return pred, res


# Compute Conventional Manual, Exact IS 456 Optimizer, and all 3 ML Algorithms
manual_res = conventional_manual_design(footing_inp, rates=rates, clear_cover_mm=clear_cover_mm)
opt_res = optimize_footing(footing_inp, rates=rates, clear_cover_mm=clear_cover_mm)

ml_preds = {}
ml_evals: dict[str, FootingAnalysisResult] = {}
for m_name in MODEL_NAMES:
    p_dict, e_res = _evaluate_ml_prediction(m_name)
    ml_preds[m_name] = p_dict
    ml_evals[m_name] = e_res


# ---------------- MAIN TABS ----------------
tab1, tab2, tab3, tab4 = st.tabs([
    "⚡ 3-Algorithm Comparison & IS 456 Design",
    "📊 ML Model Performance (ANN vs RF vs DT)",
    "📁 Dataset & Live Retraining",
    "📦 Batch Footing Design (50–100 kN Steps)",
])


# =========================================================
# TAB 1: 3 MAIN DIVISIONS FOR 3 ALGORITHMS + IS 456 CHECKS
# =========================================================
with tab1:
    best_name = bundle["best_model_name"]
    st.success(
        f"**Best Performing Model:** `{best_name}` (Mean R² = {bundle['metrics'][best_name]['mean_R2']:.5f}) "
        f"— Predictions below are automatically evaluated using the **3 IS 456:2000 Formulas** (Bearing, One-Way Shear, Two-Way Shear)."
    )

    st.markdown('<div class="section-title">1. Three-Algorithm Prediction & Automatic IS 456:2000 Evaluation</div>', unsafe_allow_html=True)
    col_ann, col_rf, col_dt = st.columns(3)

    algo_columns = [
        (col_ann, "Artificial Neural Network (ANN)", "ANN (MLP)"),
        (col_rf, "Random Forest (RF)", "Random Forest"),
        (col_dt, "Decision Tree (DT)", "Decision Tree"),
    ]

    for col_ui, m_name, short_title in algo_columns:
        res = ml_evals[m_name]
        raw_p = ml_preds[m_name]
        is_best = (m_name == best_name)
        conc_save = (1.0 - res.concrete_volume_m3 / manual_res.concrete_volume_m3) * 100.0
        steel_save = (1.0 - res.steel_weight_kg / manual_res.steel_weight_kg) * 100.0
        cost_save = (1.0 - res.total_cost / manual_res.total_cost) * 100.0

        card_cls = "algo-card algo-card-best" if is_best else "algo-card"
        best_html = '<span class="best-badge">BEST MODEL</span>' if is_best else ""
        status_html = '<span class="safe-badge">IS 456 SAFE</span>' if res.is_safe else '<span class="warn-badge">CHECK</span>'

        b_ok = "✅" if res.bearing_ratio <= 1.0001 else "❌"
        s1_ok = "✅" if res.one_way_shear_ratio <= 1.0001 else "❌"
        s2_ok = "✅" if res.two_way_shear_ratio <= 1.0001 else "❌"
        ld_ok_icon = "✅" if res.ld_ok else "❌"

        card_html = f"""
        <div class="{card_cls}">
            <div class="algo-card-header">
                <span class="algo-title">{short_title}</span>
                <div class="badge-row">{best_html}{status_html}</div>
            </div>
            <div class="kpi-grid">
                <div class="kpi-box">
                    <div class="kpi-label">Width B</div>
                    <div class="kpi-val">{res.width_m:.2f} m</div>
                    <div class="kpi-delta">Raw: {raw_p['opt_width_m']:.3f} m</div>
                </div>
                <div class="kpi-box">
                    <div class="kpi-label">Depth D</div>
                    <div class="kpi-val">{int(res.depth_overall_mm)} mm</div>
                    <div class="kpi-delta">Raw: {raw_p['opt_depth_mm']:.0f} mm</div>
                </div>
                <div class="kpi-box">
                    <div class="kpi-label">Steel Ast</div>
                    <div class="kpi-val">{res.ast_provided_mm2:.0f} mm²</div>
                    <div class="kpi-delta">Raw: {raw_p['opt_ast_mm2']:.0f} mm²</div>
                </div>
            </div>
            <div class="dim-banner">
                Footing Dimension: {res.width_m:.2f} m × {res.width_m:.2f} m × {int(res.depth_overall_mm)} mm
            </div>
            <div class="kpi-grid">
                <div class="kpi-box">
                    <div class="kpi-label">Vol. Concrete</div>
                    <div class="kpi-val">{res.concrete_volume_m3:.3f} m³</div>
                    <div class="kpi-delta kpi-delta-green">-{conc_save:.1f}% vs Manual</div>
                </div>
                <div class="kpi-box">
                    <div class="kpi-label">Vol. Steel</div>
                    <div class="kpi-val">{res.steel_volume_m3:.5f}</div>
                    <div class="kpi-delta kpi-delta-green">-{steel_save:.1f}% vs Manual</div>
                </div>
                <div class="kpi-box">
                    <div class="kpi-label">Wt. Steel & Cost</div>
                    <div class="kpi-val">{res.steel_weight_kg:.1f} kg</div>
                    <div class="kpi-delta kpi-delta-green">₹{res.total_cost:,.0f} (-{cost_save:.1f}%)</div>
                </div>
            </div>
            <table class="is-table">
                <thead>
                    <tr>
                        <th>IS 456 Formula</th>
                        <th>Actual</th>
                        <th>Allowable</th>
                        <th>Ratio</th>
                        <th>OK</th>
                    </tr>
                </thead>
                <tbody>
                    <tr>
                        <td>1. Bearing</td>
                        <td>{res.gross_bearing_pressure_kpa:.1f} kPa</td>
                        <td>{sbc_kpa:.0f} kPa</td>
                        <td>{res.bearing_ratio:.3f}</td>
                        <td>{b_ok}</td>
                    </tr>
                    <tr>
                        <td>2. 1-Way Shear (d)</td>
                        <td>{res.tau_v1_mpa:.3f} MPa</td>
                        <td>{res.tau_c_mpa:.3f} MPa</td>
                        <td>{res.one_way_shear_ratio:.3f}</td>
                        <td>{s1_ok}</td>
                    </tr>
                    <tr>
                        <td>3. 2-Way Shear (d/2)</td>
                        <td>{res.tau_v2_mpa:.3f} MPa</td>
                        <td>{res.tau_p_mpa:.3f} MPa</td>
                        <td>{res.two_way_shear_ratio:.3f}</td>
                        <td>{s2_ok}</td>
                    </tr>
                </tbody>
            </table>
            <div class="card-footer-note">
                <b>Rebar:</b> {res.num_bars_each_way} nos. Ø{res.bar_dia_mm} @ {res.bar_spacing_mm:.0f} mm c/c &nbsp;|&nbsp;
                <b>Flexure:</b> {res.flexure_ratio:.3f} &nbsp;|&nbsp; <b>Ld:</b> {ld_ok_icon}
            </div>
        </div>
        """

        with col_ui:
            st.markdown(card_html, unsafe_allow_html=True)

    # ---------------- SIDE-BY-SIDE COMPARISON TABLE ----------------
    st.divider()
    st.markdown('<div class="section-title">2. Compared Values: Conventional Manual vs Exact Optimizer vs ANN vs RF vs DT</div>', unsafe_allow_html=True)

    comp_rows = [
        ("Conventional Manual (IS 456)", manual_res),
        ("Exact IS 456 Optimizer", opt_res),
        ("Artificial Neural Network (ANN)", ml_evals["Artificial Neural Network (ANN)"]),
        ("Random Forest (RF)", ml_evals["Random Forest (RF)"]),
        ("Decision Tree (DT)", ml_evals["Decision Tree (DT)"]),
    ]

    table_data = []
    for label, r in comp_rows:
        c_save = (1.0 - r.concrete_volume_m3 / manual_res.concrete_volume_m3) * 100.0
        s_save = (1.0 - r.steel_weight_kg / manual_res.steel_weight_kg) * 100.0
        cost_sv = (1.0 - r.total_cost / manual_res.total_cost) * 100.0
        table_data.append({
            "Method / Algorithm": label,
            "Dimension of Footing (B × B × D)": f"{r.width_m:.2f}m × {r.width_m:.2f}m × {int(r.depth_overall_mm)}mm",
            "Width B (m)": round(r.width_m, 3),
            "Depth D (mm)": round(r.depth_overall_mm, 1),
            "Ast (mm²)": round(r.ast_provided_mm2, 1),
            "Vol of Concrete (m³)": round(r.concrete_volume_m3, 4),
            "Vol of Steel (m³)": round(r.steel_volume_m3, 6),
            "Wt of Steel (kg)": round(r.steel_weight_kg, 2),
            "Total Cost (₹)": round(r.total_cost, 0),
            "Concrete Saved": f"{c_save:.1f}%",
            "Steel Saved": f"{s_save:.1f}%",
            "Bearing Ratio": round(r.bearing_ratio, 3),
            "1-Way Shear Ratio": round(r.one_way_shear_ratio, 3),
            "2-Way Shear Ratio": round(r.two_way_shear_ratio, 3),
            "IS 456 Status": "SAFE ✅" if r.is_safe else "CHECK ⚠️",
        })

    st.dataframe(pd.DataFrame(table_data), hide_index=True, use_container_width=True)

    # ---------------- 2D DRAWING & PDF EXPORT ----------------
    st.divider()
    st.markdown(f'<div class="section-title">3. Engineering Drawing & Structural Report ({best_name})</div>', unsafe_allow_html=True)
    draw_col, info_col = st.columns([2.2, 1.0])
    best_res = ml_evals[best_name]

    with draw_col:
        fig_draw = plot_footing_drawing(
            footing_inp,
            best_res,
            title=f"Optimized Square Footing — {best_name} (P = {axial_load_kn:.0f} kN, Col = {col_width_mm:.0f} mm)",
            clear_cover_mm=clear_cover_mm,
        )
        st.pyplot(fig_draw, use_container_width=True)

    with info_col:
        st.markdown("#### Detailed IS 456:2000 Summary")
        st.write(f"- **Factored Load ($P_u$):** `{best_res.factored_load_kn:.1f} kN`")
        st.write(f"- **Net Upward Pressure ($q_u$):** `{best_res.net_upward_pressure_kpa:.2f} kN/m²`")
        st.write(f"- **Design Moment ($M_u$):** `{best_res.bending_moment_knm:.2f} kNm` (Lim: `{best_res.mu_lim_knm:.2f} kNm`)")
        st.write(f"- **One-Way Shear ($V_{{u1}}$):** `{best_res.one_way_shear_kn:.2f} kN`")
        st.write(f"- **Two-Way Shear ($V_{{u2}}$):** `{best_res.two_way_shear_kn:.2f} kN`")
        st.write(f"- **Dev. Length ($L_d$):** `{best_res.ld_required_mm:.0f} mm` req ≤ `{best_res.ld_available_mm:.0f} mm` avail")

        pdf_bytes = generate_pdf_report(
            footing_inp, clear_cover_mm, manual_res, opt_res, ml_evals, best_name
        )
        st.download_button(
            label="📄 Download Full PDF Design Report",
            data=pdf_bytes,
            file_name=f"Footing_Design_P{int(axial_load_kn)}_C{int(col_width_mm)}.pdf",
            mime="application/pdf",
            use_container_width=True,
        )


# =========================================================
# TAB 2: ML MODEL COMPARISON (ANN vs RF vs DT)
# =========================================================
with tab2:
    st.subheader("Machine Learning Model Evaluation & Comparison (Held-Out 20% Test Set)")
    st.write(
        f"Training samples: **{bundle['n_train']}** | Test samples: **{bundle['n_test']}** | "
        f"Features used: `{', '.join(bundle['feature_columns'])}`"
    )

    best_name = bundle["best_model_name"]
    st.success(f"🏆 **Best Performing Algorithm:** **{best_name}** (Mean R² = **{bundle['metrics'][best_name]['mean_R2']:.5f}**)")

    # Summary Table
    summary_rows = []
    for m_name in MODEL_NAMES:
        m = bundle["metrics"][m_name]
        summary_rows.append({
            "Algorithm": m_name,
            "Mean R² (All Targets)": m["mean_R2"],
            "Mean MAPE (%)": m["mean_MAPE_pct"],
            "Width R²": m["per_target"]["opt_width_m"]["R2"],
            "Depth R²": m["per_target"]["opt_depth_mm"]["R2"],
            "Ast R²": m["per_target"]["opt_ast_mm2"]["R2"],
            "Concrete R²": m["per_target"]["concrete_vol_m3"]["R2"],
            "Steel Vol R²": m["per_target"].get("steel_vol_m3", {}).get("R2", m["per_target"]["steel_weight_kg"]["R2"]),
            "Steel Wt R²": m["per_target"]["steel_weight_kg"]["R2"],
            "Cost R²": m["per_target"]["opt_cost_inr"]["R2"],
            "Train Time (s)": m["train_time_s"],
            "Inference (ms)": m["infer_time_ms"],
        })
    st.dataframe(pd.DataFrame(summary_rows), hide_index=True, use_container_width=True)

    st.pyplot(plot_model_comparison_bars(bundle), use_container_width=True)

    st.divider()
    st.subheader("Actual vs Predicted Parity Plots (ANN vs RF vs DT)")
    target_choice = st.selectbox(
        "Select Target Parameter to Inspect",
        bundle["target_columns"],
        index=0,
    )
    st.pyplot(plot_actual_vs_predicted(bundle, target_choice), use_container_width=True)

    # Per-target detailed metrics
    with st.expander("View Detailed Per-Target Metrics (R², RMSE, MAE, MAPE)"):
        detail_rows = []
        for m_name in MODEL_NAMES:
            for t_col, t_met in bundle["metrics"][m_name]["per_target"].items():
                detail_rows.append({
                    "Algorithm": m_name,
                    "Target": t_col,
                    "R²": t_met["R2"],
                    "RMSE": t_met["RMSE"],
                    "MAE": t_met["MAE"],
                    "MAPE (%)": t_met["MAPE_pct"],
                })
        st.dataframe(pd.DataFrame(detail_rows), hide_index=True, use_container_width=True)

    fig_fi = plot_feature_importance(bundle)
    if fig_fi is not None:
        st.subheader("Feature Importance (Tree-Based Models)")
        st.pyplot(fig_fi, use_container_width=True)


# =========================================================
# TAB 3: DATASET EXPLORER & LIVE RETRAINING
# =========================================================
with tab3:
    st.subheader("IS 456:2000 Result Data & Dataset Explorer")
    st.write(f"Optimized Result Dataset shape: **{df_dataset.shape[0]} rows × {df_dataset.shape[1]} columns**")

    # Show key columns prominently first
    priority_cols = [
        c for c in [
            "axial_load_kn", "col_width_mm", "sbc_kpa", "fck_mpa", "fy_mpa",
            "footing_dimension", "opt_width_m", "opt_depth_mm", "opt_ast_mm2",
            "concrete_vol_m3", "steel_vol_m3", "steel_weight_kg", "opt_cost_inr",
            "bearing_ratio", "one_way_shear_ratio", "two_way_shear_ratio", "is_safe",
        ] if c in df_dataset.columns
    ]
    st.dataframe(df_dataset[priority_cols].head(200), use_container_width=True)

    st.divider()
    st.subheader("Upload & Compare Your Manual Design CSV (Optional)")
    uploaded_manual = st.file_uploader("Upload Manual Design Dataset CSV (e.g., b (mm), P (KN), L adpt (m), Vol of St (m3), Vol of Con (m3))", type=["csv"])
    if uploaded_manual is not None:
        df_manual_up = pd.read_csv(uploaded_manual)
        st.write(f"Uploaded Manual Dataset: **{df_manual_up.shape[0]} rows × {df_manual_up.shape[1]} columns**")
        st.dataframe(df_manual_up.head(50), use_container_width=True)

    col_dl, col_re = st.columns(2)
    with col_dl:
        st.download_button(
            "⬇️ Download Dataset (CSV)",
            data=df_dataset.to_csv(index=False).encode("utf-8"),
            file_name="footing_dataset.csv",
            mime="text/csv",
        )

    with col_re:
        study_mode = st.radio(
            "Dataset Generation Mode",
            ["Fixed Study Constants (SBC=200, M25, Fe500, Cover=30mm)", "Full Parametric (Varying SBC, fck, fy)"],
            index=0,
        )
        if st.button("🔄 Regenerate Dataset & Retrain ANN / RF / DT"):
            with st.spinner("Generating IS 456:2000 optimal designs & training ANN, RF, DT..."):
                is_fixed = study_mode.startswith("Fixed")
                new_df = generate_footing_dataset(
                    fixed_study_mode=is_fixed,
                    sbc_kpa=sbc_kpa,
                    fck_mpa=fck_mpa,
                    fy_mpa=fy_mpa,
                    clear_cover_mm=clear_cover_mm,
                    rates=rates,
                    save_path=DATA_PATH,
                )
                train_and_evaluate_models(new_df, save_path=MODEL_PATH)
                st.cache_resource.clear()
                st.cache_data.clear()
                st.success("Dataset regenerated and all 3 ML models retrained! Reloading...")
                st.rerun()


# =========================================================
# TAB 4: BATCH DESIGN (50 - 100 kN INCREMENTS)
# =========================================================
with tab4:
    st.subheader("Batch Optimization Across Axial Load Increments (500 to 2500 kN)")
    b_col1, b_col2 = st.columns(2)
    with b_col1:
        batch_step = st.selectbox("Axial Load Increment (kN)", [50, 100], index=1)
    with b_col2:
        batch_col_size = st.slider("Column Size for Batch (mm)", 230, 600, 400, 10)

    if st.button("🚀 Run Batch Comparison (Manual vs ANN vs RF vs DT)"):
        loads = np.arange(500.0, 2501.0, float(batch_step))
        batch_rows = []
        best_m = bundle["best_model_name"]

        for p_val in loads:
            b_inp = FootingInput(p_val, sbc_kpa, float(batch_col_size), fck_mpa, fy_mpa)
            m_res = conventional_manual_design(b_inp, rates=rates, clear_cover_mm=clear_cover_mm)

            row_d = {
                "Load P (kN)": int(p_val),
                "Manual Conc (m³)": m_res.concrete_volume_m3,
                "Manual Steel (kg)": m_res.steel_weight_kg,
                "Manual Cost (₹)": round(m_res.total_cost, 0),
            }
            for mn, tag in [
                ("Artificial Neural Network (ANN)", "ANN"),
                ("Random Forest (RF)", "RF"),
                ("Decision Tree (DT)", "DT"),
            ]:
                pr = predict_with_model(bundle, mn, {
                    "axial_load_kn": p_val, "sbc_kpa": sbc_kpa,
                    "col_width_mm": float(batch_col_size), "fck_mpa": fck_mpa, "fy_mpa": fy_mpa,
                })
                b_u = float(np.ceil(max(0.8, pr["opt_width_m"]) / 0.05) * 0.05)
                d_u = float(np.ceil(max(200.0, pr["opt_depth_mm"]) / 25.0) * 25.0)
                ev = analyze_footing(b_inp, b_u, d_u, clear_cover_mm=clear_cover_mm, rates=rates)
                row_d[f"{tag} Dim"] = f"{ev.width_m:.2f}m×{ev.width_m:.2f}m×{int(ev.depth_overall_mm)}mm"
                row_d[f"{tag} Vol Con (m³)"] = ev.concrete_volume_m3
                row_d[f"{tag} Vol St (m³)"] = ev.steel_volume_m3
                row_d[f"{tag} Wt St (kg)"] = ev.steel_weight_kg
                row_d[f"{tag} Safe"] = "✅" if ev.is_safe else "⚠️"

            batch_rows.append(row_d)

        batch_df = pd.DataFrame(batch_rows)
        st.dataframe(batch_df, hide_index=True, use_container_width=True)
        st.download_button(
            "⬇️ Download Batch Results (CSV)",
            data=batch_df.to_csv(index=False).encode("utf-8"),
            file_name=f"Batch_Footing_Design_Col{batch_col_size}_Step{batch_step}.csv",
            mime="text/csv",
        )

"""
Visualization utilities for IS 456:2000 Concentric Square Footing
and ML Model Comparison (ANN vs Random Forest vs Decision Tree).
"""

from typing import Dict, Any
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from src.is456_footing import FootingInput, FootingAnalysisResult


plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "sans-serif"]
plt.rcParams["axes.edgecolor"] = "#CBD5E1"
plt.rcParams["axes.linewidth"] = 0.8


def plot_footing_drawing(
    inp: FootingInput,
    res: FootingAnalysisResult,
    title: str = "Optimized Square Footing Plan & Cross-Section (IS 456:2000)",
    clear_cover_mm: float = 30.0,
) -> plt.Figure:
    """Create a 2-panel engineering drawing: Plan View (left) and Cross-Section (right)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 5.4), dpi=130)
    fig.patch.set_facecolor("#FFFFFF")

    B = res.width_m * 1000.0  # mm
    D = res.depth_overall_mm
    d = res.effective_depth_mm
    bc = inp.col_width_mm

    # ---------------- PANEL 1: PLAN VIEW ----------------
    ax1.set_aspect("equal")
    pad = B * 0.22
    ax1.set_xlim(-B / 2 - pad, B / 2 + pad)
    ax1.set_ylim(-B / 2 - pad, B / 2 + pad)
    ax1.axis("off")
    ax1.set_title("PLAN VIEW (Reinforcement & Shear Perimeters)", fontsize=11, fontweight="bold", pad=10, color="#0F172A")

    # Footing outline
    footing_rect = patches.Rectangle(
        (-B / 2, -B / 2), B, B,
        linewidth=2.0, edgecolor="#1E293B", facecolor="#F1F5F9", zorder=1
    )
    ax1.add_patch(footing_rect)

    # Reinforcement mesh lines (schematic)
    cover = clear_cover_mm
    n_show = min(13, max(5, res.num_bars_each_way))
    bar_coords = np.linspace(-B / 2 + cover, B / 2 - cover, n_show)
    for pos in bar_coords:
        ax1.plot([-B / 2 + cover, B / 2 - cover], [pos, pos], color="#2563EB", lw=0.7, alpha=0.55, zorder=2)
        ax1.plot([pos, pos], [-B / 2 + cover, B / 2 - cover], color="#2563EB", lw=0.7, alpha=0.55, zorder=2)

    # Two-way punching shear perimeter (d/2 from column face)
    punch_side = bc + d
    if punch_side < B:
        punch_rect = patches.Rectangle(
            (-punch_side / 2, -punch_side / 2), punch_side, punch_side,
            linewidth=1.5, linestyle="--", edgecolor="#DC2626", facecolor="none", zorder=3,
            label="Two-way shear (d/2)"
        )
        ax1.add_patch(punch_rect)

    # One-way shear line (d from column face)
    one_way_x = bc / 2 + d
    if one_way_x < B / 2:
        ax1.plot([one_way_x, one_way_x], [-B / 2, B / 2],
                 color="#D97706", linestyle="-.", linewidth=1.6, zorder=3, label="One-way shear (d)")

    # Column
    col_rect = patches.Rectangle(
        (-bc / 2, -bc / 2), bc, bc,
        linewidth=1.8, edgecolor="#0F172A", facecolor="#64748B", zorder=4
    )
    ax1.add_patch(col_rect)
    ax1.text(0, 0, f"Col\n{int(bc)}x{int(bc)}", ha="center", va="center", color="white", fontsize=8, fontweight="bold", zorder=5)

    # Dimension arrows
    y_dim = -B / 2 - pad * 0.45
    ax1.annotate("", xy=(-B / 2, y_dim), xytext=(B / 2, y_dim),
                 arrowprops=dict(arrowstyle="<->", color="#0F172A", lw=1.2))
    ax1.text(0, y_dim - pad * 0.12, f"B = {res.width_m:.2f} m ({int(B)} mm)",
             ha="center", va="top", fontsize=9.5, fontweight="bold", color="#0F172A")

    ax1.legend(loc="upper right", fontsize=7.5, framealpha=0.9)

    # ---------------- PANEL 2: CROSS-SECTION ----------------
    ax2.set_aspect("equal")
    col_stub_h = max(350.0, D * 0.75)
    ax2.set_xlim(-B / 2 - pad, B / 2 + pad)
    ax2.set_ylim(-D * 0.55, D + col_stub_h + D * 0.25)
    ax2.axis("off")
    ax2.set_title("CROSS-SECTION (Elevation & Soil Pressure)", fontsize=11, fontweight="bold", pad=10, color="#0F172A")

    # Footing concrete body
    sec_footing = patches.Rectangle(
        (-B / 2, 0), B, D,
        linewidth=2.0, edgecolor="#1E293B", facecolor="#E2E8F0", zorder=1
    )
    ax2.add_patch(sec_footing)

    # Column stub
    sec_col = patches.Rectangle(
        (-bc / 2, D), bc, col_stub_h,
        linewidth=1.8, edgecolor="#1E293B", facecolor="#94A3B8", zorder=2
    )
    ax2.add_patch(sec_col)

    # Axial load arrow
    ax2.annotate(
        "", xy=(0, D + col_stub_h), xytext=(0, D + col_stub_h + D * 0.28),
        arrowprops=dict(arrowstyle="->", color="#DC2626", lw=2.2)
    )
    ax2.text(bc * 0.15, D + col_stub_h + D * 0.16, f"P = {inp.axial_load_kn:.0f} kN",
             fontsize=9.5, fontweight="bold", color="#DC2626", va="center")

    # Bottom reinforcement bar
    bar_y = cover + res.bar_dia_mm / 2.0
    ax2.plot([-B / 2 + cover, B / 2 - cover], [bar_y, bar_y], color="#2563EB", lw=2.8, zorder=3)
    # Upward hooks
    ax2.plot([-B / 2 + cover, -B / 2 + cover], [bar_y, min(D - cover, bar_y + 100)], color="#2563EB", lw=2.4, zorder=3)
    ax2.plot([B / 2 - cover, B / 2 - cover], [bar_y, min(D - cover, bar_y + 100)], color="#2563EB", lw=2.4, zorder=3)

    # Upward soil pressure arrows
    arrow_xs = np.linspace(-B / 2 + B * 0.08, B / 2 - B * 0.08, 7)
    for ax_x in arrow_xs:
        ax2.annotate("", xy=(ax_x, -5), xytext=(ax_x, -D * 0.28),
                     arrowprops=dict(arrowstyle="->", color="#059669", lw=1.2))
    ax2.plot([-B / 2, B / 2], [-D * 0.28, -D * 0.28], color="#059669", lw=1.2)
    ax2.text(0, -D * 0.34, f"Net Upward Pressure qu = {res.net_upward_pressure_kpa:.1f} kN/m²",
             ha="center", va="top", fontsize=8.5, fontweight="bold", color="#059669")

    # Depth D annotation
    x_dim = B / 2 + pad * 0.35
    ax2.annotate("", xy=(x_dim, 0), xytext=(x_dim, D),
                 arrowprops=dict(arrowstyle="<->", color="#0F172A", lw=1.2))
    ax2.text(x_dim + pad * 0.08, D / 2, f"D = {int(D)} mm\n(d = {int(d)} mm)",
             ha="left", va="center", fontsize=8.5, fontweight="bold", color="#0F172A")

    # Reinforcement label
    ax2.text(0, D * 0.45,
             f"{res.num_bars_each_way} nos. Ø{res.bar_dia_mm} @ {res.bar_spacing_mm:.0f} mm c/c both ways\n(Ast = {res.ast_provided_mm2:.0f} mm², Cover = {int(cover)} mm)",
             ha="center", va="center", fontsize=8, color="#1E3A8A",
             bbox=dict(boxstyle="round,pad=0.3", facecolor="#EFF6FF", edgecolor="#93C5FD"))

    fig.suptitle(title, fontsize=12.5, fontweight="bold", color="#0F172A", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    return fig


def plot_model_comparison_bars(bundle: Dict[str, Any]) -> plt.Figure:
    """Bar charts comparing Mean R² and Mean MAPE (%) across ANN, RF, and DT."""
    metrics = bundle["metrics"]
    names = list(metrics.keys())
    short_names = ["ANN", "Random Forest", "Decision Tree"]
    r2_vals = [metrics[n]["mean_R2"] for n in names]
    mape_vals = [metrics[n]["mean_MAPE_pct"] for n in names]

    colors = ["#2563EB", "#059669", "#D97706"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2), dpi=120)
    fig.patch.set_facecolor("#FFFFFF")

    bars1 = ax1.bar(short_names, r2_vals, color=colors, width=0.52, edgecolor="#1E293B", linewidth=0.7)
    ax1.set_ylim(max(0.0, min(r2_vals) - 0.05), 1.02)
    ax1.set_ylabel("Mean R² Score (Higher is Better)", fontsize=10, fontweight="bold")
    ax1.set_title("Model Accuracy (Mean R² Across All Targets)", fontsize=11, fontweight="bold")
    ax1.grid(axis="y", linestyle="--", alpha=0.4)
    for bar, val in zip(bars1, r2_vals):
        ax1.text(bar.get_x() + bar.get_width() / 2, val + 0.004, f"{val:.4f}",
                 ha="center", va="bottom", fontsize=9.5, fontweight="bold")

    bars2 = ax2.bar(short_names, mape_vals, color=colors, width=0.52, edgecolor="#1E293B", linewidth=0.7)
    ax2.set_ylabel("Mean MAPE % (Lower is Better)", fontsize=10, fontweight="bold")
    ax2.set_title("Prediction Error (Mean MAPE %)", fontsize=11, fontweight="bold")
    ax2.grid(axis="y", linestyle="--", alpha=0.4)
    for bar, val in zip(bars2, mape_vals):
        ax2.text(bar.get_x() + bar.get_width() / 2, val + max(mape_vals) * 0.02, f"{val:.2f}%",
                 ha="center", va="bottom", fontsize=9.5, fontweight="bold")

    plt.tight_layout()
    return fig


def plot_actual_vs_predicted(bundle: Dict[str, Any], target_col: str) -> plt.Figure:
    """3-panel Actual vs Predicted scatter plot for ANN, RF, and DT."""
    target_cols = bundle["target_columns"]
    t_idx = target_cols.index(target_col)
    y_true = bundle["y_test"][:, t_idx]

    names = list(bundle["models"].keys())
    short_names = ["ANN", "Random Forest", "Decision Tree"]
    colors = ["#2563EB", "#059669", "#D97706"]

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2), dpi=120)
    fig.patch.set_facecolor("#FFFFFF")

    min_v = float(np.min(y_true))
    max_v = float(np.max(y_true))

    for ax, name, short, col in zip(axes, names, short_names, colors):
        y_pred = bundle["predictions"][name][:, t_idx]
        r2 = bundle["metrics"][name]["per_target"][target_col]["R2"]
        rmse = bundle["metrics"][name]["per_target"][target_col]["RMSE"]

        ax.scatter(y_true, y_pred, alpha=0.55, s=18, color=col, edgecolors="none")
        ax.plot([min_v, max_v], [min_v, max_v], "r--", lw=1.4, label="Ideal (y = x)")
        ax.set_xlabel(f"Actual {target_col}", fontsize=9)
        ax.set_ylabel(f"Predicted {target_col}", fontsize=9)
        ax.set_title(f"{short}\nR² = {r2:.4f} | RMSE = {rmse:.3f}", fontsize=10, fontweight="bold")
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend(fontsize=8, loc="upper left")

    plt.tight_layout()
    return fig


def plot_feature_importance(bundle: Dict[str, Any]) -> plt.Figure | None:
    """Plot feature importances for Random Forest and Decision Tree."""
    fi = bundle.get("feature_importances", {})
    if not fi:
        return None

    fig, axes = plt.subplots(1, len(fi), figsize=(5.5 * len(fi), 3.6), dpi=120)
    if len(fi) == 1:
        axes = [axes]
    fig.patch.set_facecolor("#FFFFFF")

    for ax, (name, imp_dict) in zip(axes, fi.items()):
        feats = list(imp_dict.keys())
        vals = list(imp_dict.values())
        ax.barh(feats, vals, color="#0F766E", edgecolor="#1E293B", height=0.5)
        ax.set_xlim(0, 1.05)
        ax.set_xlabel("Relative Importance", fontsize=9)
        ax.set_title(name, fontsize=10.5, fontweight="bold")
        for i, v in enumerate(vals):
            ax.text(v + 0.02, i, f"{v:.3f}", va="center", fontsize=8.5, fontweight="bold")
        ax.grid(axis="x", linestyle="--", alpha=0.35)

    plt.tight_layout()
    return fig

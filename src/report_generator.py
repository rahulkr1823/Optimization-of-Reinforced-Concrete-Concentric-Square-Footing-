"""
PDF Report Generator (ReportLab) for IS 456:2000 Square Footing ML Optimization.
Generates a clean downloadable engineering calculation & ML comparison report.
"""

from io import BytesIO
from typing import Dict
from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle

from src.is456_footing import FootingInput, FootingAnalysisResult


def generate_pdf_report(
    inp: FootingInput,
    clear_cover_mm: float,
    manual_res: FootingAnalysisResult,
    opt_res: FootingAnalysisResult,
    ml_evals: Dict[str, FootingAnalysisResult],
    best_model_name: str,
) -> bytes:
    """Generate a PDF engineering report in memory and return bytes."""
    buf = BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, rightMargin=36, leftMargin=36, topMargin=36, bottomMargin=36)
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "TitleCustom", parent=styles["Title"], fontSize=15, textColor=colors.HexColor("#0F172A"), spaceAfter=8
    )
    h2_style = ParagraphStyle(
        "H2Custom", parent=styles["Heading2"], fontSize=11.5, textColor=colors.HexColor("#1E3A8A"), spaceBefore=10, spaceAfter=4
    )
    normal_style = styles["Normal"]

    elements = []
    elements.append(Paragraph("IS 456:2000 Concentric Square Footing — ML Optimization Report", title_style))
    elements.append(Paragraph(
        "Comparison of Artificial Neural Network (ANN), Random Forest (RF), and Decision Tree (DT) against Conventional Manual Design.",
        normal_style
    ))
    elements.append(Spacer(1, 10))

    # 1. Design Inputs
    elements.append(Paragraph("1. Design Input Parameters", h2_style))
    inp_data = [
        ["Parameter", "Value", "Unit / Standard"],
        ["Axial Service Load (P)", f"{inp.axial_load_kn:.1f}", "kN"],
        ["Square Column Size (bc)", f"{inp.col_width_mm:.0f} x {inp.col_width_mm:.0f}", "mm"],
        ["Safe Bearing Capacity (SBC)", f"{inp.sbc_kpa:.1f}", "kN/m² (Fixed)"],
        ["Concrete Grade (fck)", f"M{int(inp.fck_mpa)} ({inp.fck_mpa:.0f} MPa)", "IS 456:2000"],
        ["Steel Grade (fy)", f"Fe {int(inp.fy_mpa)} ({inp.fy_mpa:.0f} MPa)", "IS 456:2000"],
        ["Clear Cover", f"{clear_cover_mm:.0f}", "mm"],
    ]
    t_inp = Table(inp_data, colWidths=[210, 150, 140])
    t_inp.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1E293B")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("PADDING", (0, 0), (-1, -1), 5),
    ]))
    elements.append(t_inp)

    # 2. Comparison Table
    elements.append(Paragraph("2. Comparison: Manual vs Optimizer vs ML Algorithms (Evaluated per IS 456:2000)", h2_style))
    comp_data = [[
        "Method / Algorithm", "Dimension (m×m×mm)", "Ast (mm²)",
        "Vol Con (m³)", "Vol St (m³)", "Wt St (kg)", "Cost (INR)", "Status"
    ]]

    rows = [("Conventional Manual", manual_res), ("IS 456 Exact Optimizer", opt_res)]
    for m_name, m_res in ml_evals.items():
        short = m_name.split("(")[0].strip()
        if m_name == best_model_name:
            short += " *"
        rows.append((short, m_res))

    for label, r in rows:
        comp_data.append([
            label,
            f"{r.width_m:.2f}x{r.width_m:.2f}x{int(r.depth_overall_mm)}",
            f"{r.ast_provided_mm2:.0f}",
            f"{r.concrete_volume_m3:.3f}",
            f"{r.steel_volume_m3:.5f}",
            f"{r.steel_weight_kg:.1f}",
            f"{r.total_cost:,.0f}",
            "SAFE" if r.is_safe else "CHECK",
        ])

    t_comp = Table(comp_data, colWidths=[112, 84, 48, 52, 54, 48, 54, 48])
    t_comp.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1E3A8A")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
        ("FONTSIZE", (0, 0), (-1, -1), 8),
        ("ALIGN", (1, 1), (-1, -1), "CENTER"),
        ("PADDING", (0, 0), (-1, -1), 4),
    ]))
    elements.append(t_comp)

    # 3. IS 456:2000 Check Ratios for Best ML Model
    best_res = ml_evals[best_model_name]
    elements.append(Paragraph(f"3. IS 456:2000 Structural Verification — {best_model_name}", h2_style))
    chk_data = [
        ["IS 456 Check", "Calculated Value", "Permissible Limit", "Ratio (<= 1.0)", "Status"],
        ["1. Bearing Pressure", f"{best_res.gross_bearing_pressure_kpa:.2f} kN/m²", f"{inp.sbc_kpa:.1f} kN/m²", f"{best_res.bearing_ratio:.3f}", "SAFE" if best_res.bearing_ratio <= 1.0 else "FAIL"],
        ["2. One-Way Shear (at d)", f"{best_res.tau_v1_mpa:.3f} MPa", f"{best_res.tau_c_mpa:.3f} MPa", f"{best_res.one_way_shear_ratio:.3f}", "SAFE" if best_res.one_way_shear_ratio <= 1.0 else "FAIL"],
        ["3. Two-Way Shear (at d/2)", f"{best_res.tau_v2_mpa:.3f} MPa", f"{best_res.tau_p_mpa:.3f} MPa", f"{best_res.two_way_shear_ratio:.3f}", "SAFE" if best_res.two_way_shear_ratio <= 1.0 else "FAIL"],
        ["4. Flexural Moment", f"{best_res.bending_moment_knm:.2f} kNm", f"{best_res.mu_lim_knm:.2f} kNm (lim)", f"{best_res.flexure_ratio:.3f}", "SAFE" if best_res.flexure_ratio <= 1.0 else "FAIL"],
        ["5. Development Length (Ld)", f"{best_res.ld_required_mm:.0f} mm req", f"{best_res.ld_available_mm:.0f} mm avail", "-", "SAFE" if best_res.ld_ok else "FAIL"],
    ]
    t_chk = Table(chk_data, colWidths=[135, 105, 110, 75, 75])
    t_chk.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0F766E")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
        ("FONTSIZE", (0, 0), (-1, -1), 8.5),
        ("ALIGN", (1, 1), (-1, -1), "CENTER"),
        ("PADDING", (0, 0), (-1, -1), 5),
    ]))
    elements.append(t_chk)

    # Material savings note
    conc_save = (1.0 - best_res.concrete_volume_m3 / manual_res.concrete_volume_m3) * 100.0
    steel_save = (1.0 - best_res.steel_weight_kg / manual_res.steel_weight_kg) * 100.0
    cost_save = (1.0 - best_res.total_cost / manual_res.total_cost) * 100.0
    elements.append(Spacer(1, 8))
    elements.append(Paragraph(
        f"<b>Optimization Summary vs Conventional Manual Design:</b> Concrete Savings: <b>{conc_save:.1f}%</b> | "
        f"Steel Savings: <b>{steel_save:.1f}%</b> | Cost Savings: <b>{cost_save:.1f}%</b>.",
        normal_style
    ))

    doc.build(elements)
    return buf.getvalue()

"""
IS 456:2000 Analysis, Design Checks, and Cost Evaluation for
Reinforced Concrete Concentric Square Footing under Axial Loading.
"""

from dataclasses import dataclass, asdict
import math
from typing import Dict, Any


# Permissible bond stress (MPa) for plain bars in tension (IS 456 Cl. 26.2.1.1)
TAU_BD_PLAIN = {
    20: 1.2,
    25: 1.4,
    30: 1.5,
    35: 1.7,
    40: 1.9,
}

# Maximum xu/d ratios (IS 456 Cl. 38.1)
XU_MAX_RATIO = {
    415: 0.48,
    500: 0.46,
    550: 0.44,
}


@dataclass
class CostRates:
    """Unit cost rates for footing optimization (current market rates in INR)."""
    concrete_per_m3: float = 5750.0      # Concrete rate (₹5,000 – ₹6,500 /m³)
    steel_per_kg: float = 68.0           # Reinforcement steel rate (₹58 – ₹78 /kg)
    excavation_per_m3: float = 265.0     # Earthwork excavation rate (₹177 – ₹350 /m³)
    formwork_per_m2: float = 500.0       # Side shuttering/formwork rate (₹323 – ₹700 /m²)
    depth_of_foundation_m: float = 1.5   # Foundation depth below GL (m)


def compute_foundation_depth_m(
    axial_load_kn: float,
    col_width_mm: float,
    sbc_kpa: float = 200.0,
    footing_width_m: float | None = None,
    footing_depth_mm: float | None = None,
) -> float:
    """
    Determine practical foundation depth Df (m) below ground level based on
    column size (bc) and footing dimensions (B, D).
    Returns Df rounded to 0.1 m within [1.2 m, 2.5 m].
    """
    b_est = (
        footing_width_m
        if footing_width_m is not None
        else math.sqrt((1.08 * axial_load_kn) / max(50.0, sbc_kpa))
    )
    d_m = (
        (footing_depth_mm / 1000.0)
        if footing_depth_mm is not None
        else (0.30 + 0.00018 * axial_load_kn)
    )
    soil_cover_m = 0.55 + 0.40 * (col_width_mm / 1000.0) + 0.18 * b_est
    df_m = d_m + 0.10 + soil_cover_m
    return round(max(1.2, min(2.5, df_m)) * 10.0) / 10.0


@dataclass
class FootingInput:
    """Input parameters for concentric square footing design."""
    axial_load_kn: float       # Service axial load P (kN)
    sbc_kpa: float             # Safe bearing capacity of soil (kN/m²)
    col_width_mm: float        # Square column width b_c (mm)
    fck_mpa: float             # Concrete grade f_ck (MPa): 20, 25, 30, 35, 40
    fy_mpa: float              # Steel grade f_y (MPa): 415, 500, 550


@dataclass
class FootingAnalysisResult:
    """Complete IS 456:2000 structural analysis & cost breakdown."""
    # Geometry & Reinforcement
    width_m: float
    depth_overall_mm: float
    effective_depth_mm: float
    ast_provided_mm2: float
    ast_required_mm2: float
    ast_min_mm2: float
    bar_dia_mm: int
    bar_spacing_mm: float
    num_bars_each_way: int

    # Stresses & Forces
    factored_load_kn: float
    net_upward_pressure_kpa: float
    gross_bearing_pressure_kpa: float
    bending_moment_knm: float
    mu_lim_knm: float

    # Shear checks
    one_way_shear_kn: float
    tau_v1_mpa: float
    tau_c_mpa: float
    two_way_shear_kn: float
    tau_v2_mpa: float
    tau_p_mpa: float

    # Bond / Development length
    ld_required_mm: float
    ld_available_mm: float

    # Safety Ratios (Demand / Capacity <= 1.0 means SAFE)
    bearing_ratio: float
    flexure_ratio: float
    one_way_shear_ratio: float
    two_way_shear_ratio: float
    steel_ratio_ok: bool
    ld_ok: bool
    is_safe: bool

    # Quantities & Cost
    concrete_volume_m3: float
    steel_volume_m3: float
    steel_weight_kg: float
    excavation_volume_m3: float
    formwork_area_m2: float
    concrete_cost: float
    steel_cost: float
    excavation_cost: float
    formwork_cost: float
    total_cost: float

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def get_tau_c(fck_mpa: float, pt_percent: float) -> float:
    """
    Calculate design shear strength of concrete tau_c (MPa) per IS 456 Table 19.
    """
    pt = max(0.15, min(3.0, pt_percent))
    beta = max(1.0, (0.8 * fck_mpa) / (6.89 * pt))
    tau_c = (0.85 * math.sqrt(0.8 * fck_mpa) * (math.sqrt(1.0 + 5.0 * beta) - 1.0)) / (6.0 * beta)
    return tau_c


def get_tau_bd_deformed(fck_mpa: float) -> float:
    """
    Design bond stress tau_bd (MPa) for HYSD deformed bars in tension (IS 456 Cl. 26.2.1.1).
    Increased by 60% for deformed bars.
    """
    closest_fck = min(TAU_BD_PLAIN.keys(), key=lambda k: abs(k - fck_mpa))
    return TAU_BD_PLAIN[closest_fck] * 1.6


def calculate_required_ast(
    mu_knm: float,
    width_mm: float,
    d_mm: float,
    fck_mpa: float,
    fy_mpa: float,
) -> tuple[float, float]:
    """
    Compute required flexural steel area Ast (mm²) and limiting moment Mu_lim (kNm)
    per IS 456 Annex G-1.1.
    """
    xu_d_max = XU_MAX_RATIO.get(int(round(fy_mpa)), 0.48)
    mu_lim_nmm = 0.36 * xu_d_max * (1.0 - 0.42 * xu_d_max) * fck_mpa * width_mm * (d_mm ** 2)
    mu_lim_knm = mu_lim_nmm / 1e6

    mu_nmm = mu_knm * 1e6
    if mu_nmm <= 0:
        return 0.0, mu_lim_knm

    term = 1.0 - (4.6 * mu_nmm) / (fck_mpa * width_mm * (d_mm ** 2))
    if term < 0:
        # Over-reinforced section (exceeds Mu_lim)
        return float("inf"), mu_lim_knm

    ast_req = (0.5 * fck_mpa / fy_mpa) * (1.0 - math.sqrt(term)) * width_mm * d_mm
    return ast_req, mu_lim_knm


def analyze_footing(
    inp: FootingInput,
    width_m: float,
    depth_overall_mm: float,
    ast_provided_mm2: float | None = None,
    clear_cover_mm: float = 30.0,
    bar_dia_mm: int = 12,
    rates: CostRates | None = None,
) -> FootingAnalysisResult:
    """
    Perform full IS 456:2000 structural analysis and cost calculation for a given
    square footing geometry (width_m, depth_overall_mm) and optional Ast.
    If ast_provided_mm2 is None, computes the minimum code-compliant Ast.
    """
    if rates is None:
        rates = CostRates()

    width_mm = width_m * 1000.0
    # Average effective depth for two-way mesh
    d_mm = max(50.0, depth_overall_mm - clear_cover_mm - bar_dia_mm)

    # 1. Bearing pressure check (Service state)
    concrete_vol_m3 = (width_m ** 2) * (depth_overall_mm / 1000.0)
    self_weight_kn = concrete_vol_m3 * 25.0
    # Backfill soil weight above footing (unit weight ~ 18 kN/m³)
    soil_depth_m = max(0.0, rates.depth_of_foundation_m - depth_overall_mm / 1000.0)
    backfill_weight_kn = max(0.0, (width_m ** 2 - (inp.col_width_mm / 1000.0) ** 2)) * soil_depth_m * 18.0
    total_service_load_kn = inp.axial_load_kn + self_weight_kn + backfill_weight_kn
    gross_bearing_kpa = total_service_load_kn / (width_m ** 2)
    bearing_ratio = gross_bearing_kpa / inp.sbc_kpa

    # 2. Factored upward soil pressure (Ultimate limit state)
    pu_kn = 1.5 * inp.axial_load_kn
    qu_kpa = pu_kn / (width_m ** 2)  # kN/m²

    # 3. Bending moment at face of column (IS 456 Cl. 34.2.3.1)
    cantilever_m = max(0.0, (width_m - inp.col_width_mm / 1000.0) / 2.0)
    mu_knm = qu_kpa * width_m * (cantilever_m ** 2) / 2.0

    # 4. Flexural Reinforcement
    ast_req_flex, mu_lim_knm = calculate_required_ast(
        mu_knm, width_mm, d_mm, inp.fck_mpa, inp.fy_mpa
    )
    ast_min = 0.0012 * width_mm * depth_overall_mm
    is_over_reinforced = math.isinf(ast_req_flex)
    ast_required = ast_min if is_over_reinforced else max(ast_req_flex, ast_min)

    if ast_provided_mm2 is None:
        ast_provided = ast_required
    else:
        ast_provided = ast_provided_mm2

    # Bar detailing
    area_one_bar = math.pi * (bar_dia_mm ** 2) / 4.0
    num_bars = max(2, math.ceil(ast_provided / area_one_bar))
    # Actual spacing between bars (center-to-center)
    effective_width_bars = max(100.0, width_mm - 2.0 * clear_cover_mm - bar_dia_mm)
    spacing_mm = effective_width_bars / max(1, num_bars - 1)
    # Check max spacing (IS 456 Cl. 26.3.3: min(3d, 300 mm))
    max_spacing = min(3.0 * d_mm, 300.0)
    if spacing_mm > max_spacing:
        num_bars = math.ceil(effective_width_bars / max_spacing) + 1
        spacing_mm = effective_width_bars / max(1, num_bars - 1)
        if ast_provided_mm2 is None:
            ast_provided = max(ast_provided, num_bars * area_one_bar)

    # Flexure ratio
    if ast_req_flex == float("inf") or mu_lim_knm <= 0:
        flexure_ratio = 999.0
    else:
        # Moment capacity with provided Ast
        if ast_provided <= 0:
            flexure_ratio = 999.0
        else:
            mu_cap_nmm = 0.87 * inp.fy_mpa * ast_provided * d_mm * (
                1.0 - min(0.95, (ast_provided * inp.fy_mpa) / (width_mm * d_mm * inp.fck_mpa))
            )
            mu_cap_knm = min(mu_lim_knm, mu_cap_nmm / 1e6)
            flexure_ratio = (mu_knm / mu_cap_knm) if mu_cap_knm > 0 else 999.0

    steel_ratio_ok = ast_provided >= ast_min * 0.999

    # 5. One-Way Shear Check at distance d from column face (IS 456 Cl. 34.2.4.1a)
    lv_mm = max(0.0, (width_mm - inp.col_width_mm) / 2.0 - d_mm)
    lv_m = lv_mm / 1000.0
    v_u1_kn = qu_kpa * width_m * lv_m
    tau_v1_mpa = (v_u1_kn * 1000.0) / (width_mm * d_mm)
    pt_percent = (100.0 * ast_provided) / (width_mm * d_mm)
    tau_c_mpa = get_tau_c(inp.fck_mpa, pt_percent)
    one_way_shear_ratio = tau_v1_mpa / tau_c_mpa if tau_c_mpa > 0 else 999.0

    # 6. Two-Way (Punching) Shear Check at distance d/2 from column face (IS 456 Cl. 31.6)
    crit_side_m = (inp.col_width_mm + d_mm) / 1000.0
    if crit_side_m >= width_m:
        v_u2_kn = 0.0
    else:
        v_u2_kn = qu_kpa * ((width_m ** 2) - (crit_side_m ** 2))
    b0_mm = 4.0 * (inp.col_width_mm + d_mm)
    tau_v2_mpa = (v_u2_kn * 1000.0) / (b0_mm * d_mm)
    # ks = min(1.0, 0.5 + beta_c); for square column beta_c = 1.0 -> ks = 1.0
    tau_p_mpa = 0.25 * math.sqrt(inp.fck_mpa)
    two_way_shear_ratio = tau_v2_mpa / tau_p_mpa if tau_p_mpa > 0 else 999.0

    # 7. Development Length Check (IS 456 Cl. 26.2.1)
    tau_bd = get_tau_bd_deformed(inp.fck_mpa)
    ld_req_mm = (bar_dia_mm * 0.87 * inp.fy_mpa) / (4.0 * tau_bd)
    ld_avail_mm = max(0.0, (width_mm - inp.col_width_mm) / 2.0 - clear_cover_mm)
    ld_ok = ld_avail_mm >= ld_req_mm

    # Overall safety check (allow tiny numerical tolerance 1e-4)
    is_safe = (
        bearing_ratio <= 1.0001
        and flexure_ratio <= 1.0001
        and one_way_shear_ratio <= 1.0001
        and two_way_shear_ratio <= 1.0001
        and steel_ratio_ok
        and ld_ok
        and ast_req_flex != float("inf")
    )

    # 8. Quantities & Cost Breakdown
    # Steel weight: 2 orthogonal layers, length = B - 2*cover + hooks (~10*phi)
    bar_length_m = max(0.2, width_m - 2.0 * (clear_cover_mm / 1000.0))
    steel_vol_m3 = 2.0 * (ast_provided / 1e6) * bar_length_m
    steel_weight_kg = steel_vol_m3 * 7850.0

    # Excavation (with 0.3m working clearance on each side)
    exc_width_m = width_m + 0.6
    excavation_vol_m3 = (exc_width_m ** 2) * rates.depth_of_foundation_m
    formwork_area_m2 = 4.0 * width_m * (depth_overall_mm / 1000.0)

    concrete_cost = concrete_vol_m3 * rates.concrete_per_m3
    steel_cost = steel_weight_kg * rates.steel_per_kg
    excavation_cost = excavation_vol_m3 * rates.excavation_per_m3
    formwork_cost = formwork_area_m2 * rates.formwork_per_m2
    total_cost = concrete_cost + steel_cost + excavation_cost + formwork_cost

    return FootingAnalysisResult(
        width_m=round(width_m, 4),
        depth_overall_mm=round(depth_overall_mm, 2),
        effective_depth_mm=round(d_mm, 2),
        ast_provided_mm2=round(ast_provided, 2),
        ast_required_mm2=round(ast_required, 2) if ast_required != float("inf") else 999999.0,
        ast_min_mm2=round(ast_min, 2),
        bar_dia_mm=bar_dia_mm,
        bar_spacing_mm=round(spacing_mm, 1),
        num_bars_each_way=num_bars,
        factored_load_kn=round(pu_kn, 2),
        net_upward_pressure_kpa=round(qu_kpa, 2),
        gross_bearing_pressure_kpa=round(gross_bearing_kpa, 2),
        bending_moment_knm=round(mu_knm, 2),
        mu_lim_knm=round(mu_lim_knm, 2),
        one_way_shear_kn=round(v_u1_kn, 2),
        tau_v1_mpa=round(tau_v1_mpa, 4),
        tau_c_mpa=round(tau_c_mpa, 4),
        two_way_shear_kn=round(v_u2_kn, 2),
        tau_v2_mpa=round(tau_v2_mpa, 4),
        tau_p_mpa=round(tau_p_mpa, 4),
        ld_required_mm=round(ld_req_mm, 1),
        ld_available_mm=round(ld_avail_mm, 1),
        bearing_ratio=round(bearing_ratio, 4),
        flexure_ratio=round(flexure_ratio, 4),
        one_way_shear_ratio=round(one_way_shear_ratio, 4),
        two_way_shear_ratio=round(two_way_shear_ratio, 4),
        steel_ratio_ok=steel_ratio_ok,
        ld_ok=ld_ok,
        is_safe=is_safe,
        concrete_volume_m3=round(concrete_vol_m3, 4),
        steel_volume_m3=round(steel_vol_m3, 6),
        steel_weight_kg=round(steel_weight_kg, 2),
        excavation_volume_m3=round(excavation_vol_m3, 4),
        formwork_area_m2=round(formwork_area_m2, 4),
        concrete_cost=round(concrete_cost, 2),
        steel_cost=round(steel_cost, 2),
        excavation_cost=round(excavation_cost, 2),
        formwork_cost=round(formwork_cost, 2),
        total_cost=round(total_cost, 2),
    )

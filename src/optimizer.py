"""
Deterministic Cost Optimizer for Concentric Square Footing per IS 456:2000.
Finds the minimum-cost footing dimensions (B, D, Ast) satisfying all structural checks.
"""

import math
from typing import Optional
from src.is456_footing import (
    FootingInput,
    CostRates,
    FootingAnalysisResult,
    analyze_footing,
    get_tau_bd_deformed,
)


def _round_up(val: float, step: float) -> float:
    return math.ceil(val / step) * step


def optimize_footing(
    inp: FootingInput,
    rates: Optional[CostRates] = None,
    width_step_m: float = 0.05,
    depth_step_mm: float = 25.0,
    clear_cover_mm: float = 30.0,
    bar_dia_mm: int = 12,
) -> FootingAnalysisResult:
    """
    Find the minimum-cost, 100% IS 456:2000 compliant square footing design.
    Searches practical increments of width B (50 mm) and overall depth D (25 mm).
    """
    if rates is None:
        rates = CostRates()

    # Lower bound on B from service load bearing & development length
    b_bearing_est = math.sqrt((1.05 * inp.axial_load_kn) / inp.sbc_kpa)
    tau_bd = get_tau_bd_deformed(inp.fck_mpa)
    ld_req = (bar_dia_mm * 0.87 * inp.fy_mpa) / (4.0 * tau_bd)
    b_ld_min = (inp.col_width_mm + 2.0 * (ld_req + clear_cover_mm)) / 1000.0
    b_col_min = (inp.col_width_mm + 200.0) / 1000.0

    b_start = _round_up(max(0.8, b_bearing_est * 0.95, b_ld_min, b_col_min), width_step_m)
    b_end = _round_up(max(b_start + 0.6, b_bearing_est * 1.35), width_step_m)

    best_result: Optional[FootingAnalysisResult] = None

    b = b_start
    while b <= b_end + 1e-9:
        # Find minimum safe depth D for this width B
        found_safe_for_b = False
        d = 200.0
        max_d = 1800.0

        # Coarse jump first for speed if D is large
        while d <= max_d:
            res = analyze_footing(
                inp=inp,
                width_m=b,
                depth_overall_mm=d,
                ast_provided_mm2=None,
                clear_cover_mm=clear_cover_mm,
                bar_dia_mm=bar_dia_mm,
                rates=rates,
            )
            if res.is_safe:
                found_safe_for_b = True
                if best_result is None or res.total_cost < best_result.total_cost:
                    best_result = res
                # Check slightly deeper sections (up to +150mm) in case steel savings outweigh concrete cost
                for extra_d in (25.0, 50.0, 75.0, 100.0, 125.0, 150.0):
                    res_extra = analyze_footing(
                        inp=inp,
                        width_m=b,
                        depth_overall_mm=d + extra_d,
                        ast_provided_mm2=None,
                        clear_cover_mm=clear_cover_mm,
                        bar_dia_mm=bar_dia_mm,
                        rates=rates,
                    )
                    if res_extra.is_safe and res_extra.total_cost < best_result.total_cost:
                        best_result = res_extra
                break
            d += depth_step_mm

        # If bearing check itself failed, no need to test smaller B; if B is already much wider than best, stop
        if best_result is not None and not found_safe_for_b and b > b_start + 0.3:
            break
        if best_result is not None and b > best_result.width_m + 0.35:
            break

        b = round(b + width_step_m, 4)

    if best_result is None:
        # Fallback to a large safe footing if extreme load
        return analyze_footing(
            inp=inp,
            width_m=b_end,
            depth_overall_mm=1500.0,
            ast_provided_mm2=None,
            clear_cover_mm=clear_cover_mm,
            bar_dia_mm=bar_dia_mm,
            rates=rates,
        )

    return best_result


def conventional_manual_design(
    inp: FootingInput,
    rates: Optional[CostRates] = None,
    clear_cover_mm: float = 30.0,
    bar_dia_mm: int = 12,
) -> FootingAnalysisResult:
    """
    Simulate a standard conservative manual/conventional IS 456:2000 design:
    - Adds 10% self-weight allowance for footing area and rounds B up to nearest 0.10 m (100 mm).
    - Uses conservative depth (next 50 mm increment above minimum safe depth + 50 mm margin).
    """
    if rates is None:
        rates = CostRates()

    b_manual = _round_up(math.sqrt((1.10 * inp.axial_load_kn) / inp.sbc_kpa), 0.10)
    b_manual = max(b_manual, _round_up((inp.col_width_mm + 300.0) / 1000.0, 0.10))

    while b_manual <= 15.0:
        d = 250.0
        while d <= 1800.0:
            res = analyze_footing(
                inp=inp,
                width_m=b_manual,
                depth_overall_mm=d,
                ast_provided_mm2=None,
                clear_cover_mm=clear_cover_mm,
                bar_dia_mm=bar_dia_mm,
                rates=rates,
            )
            if res.is_safe:
                # Conventional engineers typically add a 50 mm practical safety margin rounded to 50 mm
                d_manual = _round_up(d + 50.0, 50.0)
                res_final = analyze_footing(
                    inp=inp,
                    width_m=b_manual,
                    depth_overall_mm=d_manual,
                    ast_provided_mm2=None,
                    clear_cover_mm=clear_cover_mm,
                    bar_dia_mm=bar_dia_mm,
                    rates=rates,
                )
                if res_final.is_safe:
                    return res_final
            d += 50.0
        b_manual = round(b_manual + 0.10, 4)

    return analyze_footing(
        inp=inp,
        width_m=b_manual,
        depth_overall_mm=1500.0,
        ast_provided_mm2=None,
        clear_cover_mm=clear_cover_mm,
        bar_dia_mm=bar_dia_mm,
        rates=rates,
    )

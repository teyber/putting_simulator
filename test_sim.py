"""
Trust-the-simulator gate. Run:  python test_sim.py
Checks:
  1. Flat green -> putt goes dead straight.
  2. Constant-slope sim agrees with the closed-form roll-out.
  3. Cross-slope makes the ball break the correct direction (toward downhill).
  4. ConstantField reproduces a known single-plane result.
"""
import numpy as np
from putt import build_putt, to_slope, FT, IN, g
from green import SlopeField, ConstantField, slope_from_readings
from sim import simulate, rollout_sim, rollout_closed_form, R_hole


def approx(a, b, tol):
    return abs(a - b) <= tol


def test_flat_straight():
    P = build_putt(dict(stimp_ft=10, hole_distance_ft=12,
                        aim_inches=0, equiv_flat_ft=13))
    field = ConstantField(0.0, 0.0)
    r = simulate(P, field)
    max_y = np.max(np.abs(r['ys']))
    ok = max_y < 1e-6
    print(f"[1] flat straight   : max |y| = {max_y:.2e} m  -> "
          f"{'PASS' if ok else 'FAIL'}")
    return ok


def test_closed_form_agreement():
    # constant downhill-ish slope along x; compare sim roll-out vs formula
    P = build_putt(dict(stimp_ft=10, hole_distance_ft=10,
                        aim_inches=0, equiv_flat_ft=10))
    sx = to_slope(1.0)           # 1% uphill along +x
    field = ConstantField(sx, 0.0)
    start = (0.0, 0.0)
    speed = 1.0                  # m/s
    d_sim = rollout_sim(P, field, start, (1.0, 0.0), speed)
    d_cf = rollout_closed_form(P, field, start, (1.0, 0.0), speed)
    ok = approx(d_sim, d_cf, 0.05)   # within ~0.05 ft
    print(f"[2] sim vs closed   : sim={d_sim:.3f} ft  cf={d_cf:.3f} ft  -> "
          f"{'PASS' if ok else 'FAIL'}")
    return ok


def test_break_direction():
    # sy > 0 means height rises toward +y (gradient convention).
    # Downhill is toward -y, so ball aimed straight should drift -y.
    P = build_putt(dict(stimp_ft=10, hole_distance_ft=15,
                        aim_inches=0, equiv_flat_ft=16))
    field = ConstantField(0.0, to_slope(2.0))   # sy > 0: rises toward +y
    r = simulate(P, field)
    final_y = r['ys'][-1]
    ok = final_y < -0.01    # broke toward -y (downhill)
    print(f"[3] break direction : final y = {final_y/IN:+.1f} in (expect -) -> "
          f"{'PASS' if ok else 'FAIL'}")
    return ok


def test_field_matches_constant():
    # A SlopeField with identical nodes everywhere == ConstantField.
    sx, sy = to_slope(0.0), to_slope(2.0)
    nodes = [(0, -2), (0, 2), (8, -2), (8, 2), (16, -2), (16, 2)]
    slopes = [(sx, sy)] * len(nodes)
    f_field = SlopeField(nodes, slopes, method='idw')
    f_const = ConstantField(sx, sy)
    P = build_putt(dict(stimp_ft=10, hole_distance_ft=15,
                        aim_inches=0, equiv_flat_ft=16))
    r1 = simulate(P, f_field)
    r2 = simulate(P, f_const)
    diff = np.max(np.abs(r1['ys'][:min(len(r1['ys']), len(r2['ys']))]
                         - r2['ys'][:min(len(r1['ys']), len(r2['ys']))]))
    ok = diff < 1e-3
    print(f"[4] field==constant : max path diff = {diff:.2e} m -> "
          f"{'PASS' if ok else 'FAIL'}")
    return ok


def test_reading_conversion():
    # sanity: 2% uphill along line, 0 cross -> slope vector points +line
    line = (1.0, 0.0)
    v = slope_from_readings(2.0, 0.0, line, slope_as_percent=True)
    ok = approx(v[0], 0.02, 1e-9) and approx(v[1], 0.0, 1e-9)
    print(f"[5] reading->vector : {v}  -> {'PASS' if ok else 'FAIL'}")
    return ok


if __name__ == '__main__':
    print("Running simulator trust checks...\n")
    results = [
        test_flat_straight(),
        test_closed_form_agreement(),
        test_break_direction(),
        test_field_matches_constant(),
        test_reading_conversion(),
    ]
    print(f"\n{sum(results)}/{len(results)} passed.")
    if all(results):
        print("All good -- the simulator is trustworthy. Next: optimizer, then Streamlit.")
    else:
        print("Something failed -- fix before moving on.")
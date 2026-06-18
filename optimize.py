"""
Putting optimizer: find aim and speed to hole a putt with a target rollout.
Uses 2D Nelder-Mead on a combined cost (miss² + rollout_error²).
"""
import numpy as np
from scipy.optimize import minimize

from putt import build_putt, FT, IN, g
from green import (SlopeField, ConstantField, slope_from_readings,
                   make_grid, input_readings,
                   save_green, load_green, list_greens)
from sim import simulate, rollout_sim, R_hole


def _eval_putt(aim_inches, equiv_flat_ft, stimp_ft, hole_distance_ft, field):
    """Simulate a putt, return (min_dist_in, rollout_in, made, sim_result, P)."""
    P = build_putt(dict(stimp_ft=stimp_ft, hole_distance_ft=hole_distance_ft,
                        aim_inches=aim_inches, equiv_flat_ft=equiv_flat_ft))
    r = simulate(P, field, stop_at_hole=False)

    i = r['i_min']
    speed_at_min = r['speed_at_min']
    dx = r['xs'][min(i + 1, len(r['xs']) - 1)] - r['xs'][max(i - 1, 0)]
    dy = r['ys'][min(i + 1, len(r['ys']) - 1)] - r['ys'][max(i - 1, 0)]
    hole_xy = (P['x_hole'], P['y_hole'])
    ro_ft = rollout_sim(P, field, hole_xy, (dx, dy), speed_at_min)

    return r['min_dist'] / IN, ro_ft * 12, r['made'], r, P


def optimize_putt(stimp_ft, hole_distance_ft, field,
                  rollout_target_in=18):
    """Find aim and speed to hole the putt with a target rollout.

    Parameters
    ----------
    stimp_ft         : green speed (Stimpmeter feet)
    hole_distance_ft : straight-line distance to hole (feet)
    field            : slope field (ConstantField or SlopeField)
    rollout_target_in: desired rollout past hole (inches, default 18)

    Returns
    -------
    dict with: aim_inches, equiv_flat_ft, rollout_in, miss_inches,
               made, trajectory, P, converged
    """
    dist = hole_distance_ft

    # Get initial aim guess from a straight putt's break direction
    _, _, _, r0, _ = _eval_putt(0, dist + rollout_target_in / 12.0,
                                stimp_ft, dist, field)
    x_sim, y_sim = r0['xs'], r0['ys']
    D_m = dist * FT
    cross = np.diff(np.sign(x_sim - D_m))
    idxs = np.flatnonzero(cross)
    if len(idxs) > 0:
        j = idxs[0]
        frac = (D_m - x_sim[j]) / (x_sim[j + 1] - x_sim[j] + 1e-30)
        y_miss_0 = y_sim[j] + frac * (y_sim[j + 1] - y_sim[j])
        aim_guess = -y_miss_0 / IN
    else:
        aim_guess = 0.0

    speed_guess = dist + rollout_target_in / 12.0

    def cost(params):
        aim_in, equiv_ft = params
        if equiv_ft < 0.5:
            return 1e8
        miss_in, ro_in, made, r, _ = _eval_putt(
            aim_in, equiv_ft, stimp_ft, dist, field)
        ro_err = ro_in - rollout_target_in
        return (miss_in * 10) ** 2 + ro_err ** 2

    simplex = np.array([
        [aim_guess, speed_guess],
        [aim_guess + 12, speed_guess],
        [aim_guess, speed_guess * 1.4],
    ])

    result = minimize(cost, [aim_guess, speed_guess], method='Nelder-Mead',
                      options=dict(initial_simplex=simplex,
                                   xatol=0.05, fatol=0.01,
                                   maxiter=500, adaptive=True))

    aim_opt, equiv_opt = result.x
    miss_in, ro_in, _, traj, P = _eval_putt(
        aim_opt, equiv_opt, stimp_ft, dist, field)

    P_check = build_putt(dict(stimp_ft=stimp_ft, hole_distance_ft=dist,
                              aim_inches=aim_opt, equiv_flat_ft=equiv_opt))
    r_check = simulate(P_check, field, stop_at_hole=True)

    return dict(
        aim_inches=aim_opt,
        equiv_flat_ft=equiv_opt,
        rollout_in=ro_in,
        miss_inches=miss_in,
        made=r_check['made'],
        trajectory=traj,
        P=P,
        converged=result.success,
    )


def field_from_readings(readings, hole_distance_ft, method='idw'):
    """Build a SlopeField from handheld digital level measurements.

    readings : list of dicts, each with:
        x_ft, y_ft  : position in feet (ball at origin, hole at +x)
        s_par       : parallel reading (+ = uphill toward hole), degrees
        s_perp      : perpendicular reading (+ = falls left), degrees
    hole_distance_ft : distance to hole (defines the ball->hole unit vector)
    method : 'idw' or 'linear'
    """
    line_unit = (1.0, 0.0)
    nodes_xy = []
    slopes_xy = []
    for r in readings:
        pos = np.array([r['x_ft'] * FT, r['y_ft'] * FT])
        sv = slope_from_readings(r['s_par'], r['s_perp'], line_unit,
                                 slope_as_percent=False)
        nodes_xy.append(pos)
        slopes_xy.append(sv)
    return SlopeField(np.array(nodes_xy), np.array(slopes_xy), method=method)


def _run_demo():
    """Sanity checks + constant-slope demo."""
    from viz import plot_optimized

    print('=== Putting Optimizer Demo ===\n')
    stimp = 10
    dist = 15

    print('--- Sanity checks ---')
    flat_field = ConstantField(0.0, 0.0)
    flat = optimize_putt(stimp, dist, flat_field)
    print(f'  Flat:      aim={flat["aim_inches"]:+.2f}" '
          f'speed={flat["equiv_flat_ft"]:.1f} ft  '
          f'rollout={flat["rollout_in"]:.1f}"  made={flat["made"]}')

    up_field = ConstantField(np.tan(np.radians(1.0)), 0.0)
    up = optimize_putt(stimp, dist, up_field)
    print(f'  Uphill 1°: aim={up["aim_inches"]:+.2f}" '
          f'speed={up["equiv_flat_ft"]:.1f} ft  '
          f'rollout={up["rollout_in"]:.1f}"  made={up["made"]}')

    dn_field = ConstantField(np.tan(np.radians(-1.0)), 0.0)
    dn = optimize_putt(stimp, dist, dn_field)
    print(f'  Downhill:  aim={dn["aim_inches"]:+.2f}" '
          f'speed={dn["equiv_flat_ft"]:.1f} ft  '
          f'rollout={dn["rollout_in"]:.1f}"  made={dn["made"]}')

    ok = up['equiv_flat_ft'] > flat['equiv_flat_ft'] > dn['equiv_flat_ft']
    print(f'\n  Speed order: uphill {up["equiv_flat_ft"]:.1f} > '
          f'flat {flat["equiv_flat_ft"]:.1f} > '
          f'downhill {dn["equiv_flat_ft"]:.1f}  '
          f'{"PASS" if ok else "FAIL"}')

    slope_deg = 1.0
    sx = np.tan(np.radians(-slope_deg))
    sy = np.tan(np.radians(slope_deg))
    field = ConstantField(sx, sy)
    print(f'\n--- Main: {dist} ft, {slope_deg}° downhill + '
          f'{slope_deg}° cross-slope ---')
    result = optimize_putt(stimp, dist, field)
    side = 'left' if result['aim_inches'] > 0 else 'right'
    print(f'  Aim:      {abs(result["aim_inches"]):.1f}" {side}')
    print(f'  Hit like: {result["equiv_flat_ft"]:.1f} ft flat putt')
    print(f'  Rollout:  {result["rollout_in"]:.1f}" past hole')
    print(f'  Made:     {result["made"]}')
    plot_optimized(result, field,
                   title=f'Optimized: {dist} ft, {slope_deg}° downhill + cross')


def _prompt(msg, default=None, cast=float):
    """Prompt with optional default. Returns cast value."""
    suffix = f' [{default}]' if default is not None else ''
    raw = input(f'  {msg}{suffix}: ').strip()
    if not raw and default is not None:
        return cast(default) if cast else default
    return cast(raw) if cast else raw


def _offer_save(data):
    """Ask user if they want to save the green."""
    raw = input('\n  Save this green? (name, or Enter to skip): ').strip()
    if raw:
        path = save_green(raw, data)
        print(f'  Saved to {path}')


def _choose_green():
    """Interactive menu to create or load a green. Returns (field, dist_ft_or_None, label)."""
    print('\n  Green setup:')
    print('    1. Constant slope')
    print('    2. Load saved green')
    print('    3. Measure new green (3×3 grid)')

    saved = list_greens()
    choice = input('\n  Choice [1/2/3]: ').strip()

    if choice == '1':
        print('\n  Constant slope (degrees):')
        s_par = _prompt('s_par  (+ = uphill toward hole)', 0)
        s_perp = _prompt('s_perp (+ = falls left)', 0)
        line_unit = (1.0, 0.0)
        from green import slope_from_readings
        sv = slope_from_readings(s_par, s_perp, line_unit, slope_as_percent=False)
        field = ConstantField(sv[0], sv[1])
        _offer_save(dict(type='constant', s_par_deg=s_par, s_perp_deg=s_perp))
        label = f'{s_par:+.1f}° par, {s_perp:+.1f}° perp'
        return field, None, label

    elif choice == '2':
        if not saved:
            print('  No saved greens found. Falling back to constant slope.')
            return _choose_green()
        print('\n  Saved greens:')
        for i, name in enumerate(saved, 1):
            print(f'    {i}. {name}')
        idx = int(input(f'  Pick [1-{len(saved)}]: ').strip()) - 1
        name = saved[idx]
        field, meta = load_green(name)
        dist = meta.get('hole_distance_ft')
        print(f'  Loaded "{name}" (type={meta["type"]})')
        if dist:
            print(f'  Hole distance from file: {dist} ft')
        return field, dist, name

    elif choice == '3':
        dist = _prompt('Hole distance (ft)', 15)
        cross = _prompt('Cross offset (ft)', 2)
        grid, field = input_readings(dist, cross_ft=cross)

        from viz import plot_slope_field
        print('\n  Visualizing slope field...')
        plot_slope_field(field, dist, readings=grid,
                         title=f'Measured green — {dist} ft')

        save_data = dict(type='measured', hole_distance_ft=dist,
                         cross_ft=cross, readings=grid)
        _offer_save(save_data)
        return field, dist, 'measured'

    else:
        print('  Invalid choice.')
        return _choose_green()


def _run_interactive():
    """Menu-driven optimizer: choose green, set putt params, optimize, plot."""
    from viz import plot_optimized, plot_slope_field

    print('=== Putting Optimizer ===')

    field, loaded_dist, green_label = _choose_green()

    print('\n  Putt parameters:')
    if loaded_dist:
        dist = _prompt('Hole distance (ft)', loaded_dist)
    else:
        dist = _prompt('Hole distance (ft)', 15)
    stimp = _prompt('Stimp (ft)', 10)
    rollout = _prompt('Rollout target (in)', 18)

    print(f'\n  Optimizing ({green_label})...')
    result = optimize_putt(stimp, dist, field, rollout_target_in=rollout)
    side = 'left' if result['aim_inches'] > 0 else 'right'

    print(f'\n  === RESULT ===')
    print(f'  Aim:      {abs(result["aim_inches"]):.1f}" {side}')
    print(f'  Hit like: {result["equiv_flat_ft"]:.1f} ft flat putt')
    print(f'  Rollout:  {result["rollout_in"]:.1f}"')
    print(f'  Made:     {result["made"]}')

    plot_optimized(result, field,
                   title=f'Optimized putt — {dist:.0f} ft ({green_label})')


if __name__ == '__main__':
    import sys

    if '--demo' in sys.argv:
        _run_demo()
    else:
        _run_interactive()

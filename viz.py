"""
Force decomposition visualization for putting analysis.
Shows gravity, friction, and net acceleration decomposed into
along-line and cross-line components over time.
"""
import numpy as np
import matplotlib.pyplot as plt
from sim import rk4_step, _local_g_par_mag, R_hole

FT = 0.3048
IN = 0.0254
g = 9.81


def simulate_detailed(P, field):
    """Like simulate() but records per-timestep force components."""
    state = P['state0'].copy()
    xh, yh = P['x_hole'], P['y_hole']
    dt, t_max, v_stop = P['dt'], P['t_max'], P['v_stop']

    ts, xs, ys, speeds = [], [], [], []
    grav_x, grav_y = [], []
    fric_x, fric_y = [], []

    t = 0.0
    made = False

    while True:
        x, y, vx, vy = state
        speed = np.hypot(vx, vy)

        sx, sy = field(x, y)
        gx_acc, gy_acc = -g * sx, -g * sy
        inv = 1.0 / np.sqrt(speed ** 2 + P['eps'] ** 2)
        fx_acc = -P['mu_r'] * g * vx * inv
        fy_acc = -P['mu_r'] * g * vy * inv

        ts.append(t)
        xs.append(x); ys.append(y)
        speeds.append(speed)
        grav_x.append(gx_acc); grav_y.append(gy_acc)
        fric_x.append(fx_acc); fric_y.append(fy_acc)

        if speed < v_stop and _local_g_par_mag(state, field) < P['mu_s'] * g:
            break
        if t >= t_max:
            break

        d = np.hypot(x - xh, y - yh)
        if d <= R_hole:
            made = True
            break

        state = rk4_step(state, dt, P, field)
        t += dt

    ts = np.array(ts)
    xs, ys, speeds = np.array(xs), np.array(ys), np.array(speeds)
    grav_x, grav_y = np.array(grav_x), np.array(grav_y)
    fric_x, fric_y = np.array(fric_x), np.array(fric_y)
    net_x, net_y = grav_x + fric_x, grav_y + fric_y

    return dict(
        ts=ts, xs=xs, ys=ys, speeds=speeds,
        grav_along=grav_x, grav_cross=grav_y,
        fric_along=fric_x, fric_cross=fric_y,
        net_along=net_x, net_cross=net_y,
        made=made,
    )


def plot_forces(details, labels=None, title=None):
    """4-panel force decomposition. `details` is a list of simulate_detailed results."""
    if not isinstance(details, list):
        details = [details]
    if labels is None:
        labels = [f'putt {i+1}' for i in range(len(details))]

    fig, axes = plt.subplots(4, 1, figsize=(10, 12), sharex=True)
    colors = plt.cm.tab10(np.linspace(0, 1, max(len(details), 3)))

    for d, lbl, c in zip(details, labels, colors):
        t = d['ts']

        axes[0].plot(t, d['speeds'], color=c, lw=2, label=lbl)

        axes[1].plot(t, d['grav_along'], color=c, lw=1.5, ls='-',
                     label=f'{lbl} gravity')
        axes[1].plot(t, d['fric_along'], color=c, lw=1.5, ls='--',
                     label=f'{lbl} friction')
        axes[1].plot(t, d['net_along'], color=c, lw=2, ls=':',
                     label=f'{lbl} net')

        axes[2].plot(t, d['grav_cross'], color=c, lw=1.5, ls='-',
                     label=f'{lbl} gravity')
        axes[2].plot(t, d['fric_cross'], color=c, lw=1.5, ls='--',
                     label=f'{lbl} friction')
        axes[2].plot(t, d['net_cross'], color=c, lw=2, ls=':',
                     label=f'{lbl} net')

        axes[3].plot(t, d['ys'] / IN, color=c, lw=2, label=lbl)

    axes[0].set_ylabel('speed (m/s)')
    axes[0].set_title('Ball speed')
    axes[0].legend(fontsize=8)
    axes[0].grid(True, alpha=0.3)

    axes[1].set_ylabel('accel (m/s²)')
    axes[1].set_title('Along-line forces  (solid=gravity, dash=friction, dot=net)')
    axes[1].legend(fontsize=7, ncol=2)
    axes[1].grid(True, alpha=0.3)

    axes[2].set_ylabel('accel (m/s²)')
    axes[2].set_title('Cross-line forces  (the "break" force)')
    axes[2].legend(fontsize=7, ncol=2)
    axes[2].grid(True, alpha=0.3)

    axes[3].set_ylabel('break (inches)')
    axes[3].set_xlabel('time (s)')
    axes[3].set_title('Cumulative lateral displacement')
    axes[3].legend(fontsize=8)
    axes[3].grid(True, alpha=0.3)

    if title:
        fig.suptitle(title, fontsize=13, y=1.01)
    fig.tight_layout()
    return fig, axes


def plot_interactive(detail, hole_xy_ft=None, field=None, title=None):
    """Interactive 2D path with force arrows and a time slider.

    detail     : dict from simulate_detailed()
    hole_xy_ft : (xh, yh) in feet, draws the hole if provided
    field      : slope field callable, draws a background streamplot if provided
    """
    from matplotlib.widgets import Slider

    ts = detail['ts']
    xs_ft = detail['xs'] / FT
    ys_ft = detail['ys'] / FT
    speeds = detail['speeds']
    N = len(ts)

    grav_x, grav_y = detail['grav_along'], detail['grav_cross']
    fric_x, fric_y = detail['fric_along'], detail['fric_cross']
    net_x, net_y = detail['net_along'], detail['net_cross']

    x_span = xs_ft.max() - xs_ft.min()
    y_span = ys_ft.max() - ys_ft.min()
    diag = max(np.hypot(x_span, y_span), 1.0)

    all_mags = np.concatenate([
        np.hypot(grav_x, grav_y),
        np.hypot(fric_x, fric_y),
        np.hypot(net_x, net_y),
    ])
    max_force = max(all_mags.max(), 1e-6)
    arrow_scale = 0.20 * diag / max_force

    fig, ax = plt.subplots(figsize=(10, 8))
    plt.subplots_adjust(bottom=0.15)

    pad = max(diag * 0.15, 0.5)
    x_lo, x_hi = xs_ft.min() - pad, xs_ft.max() + pad
    y_lo, y_hi = ys_ft.min() - pad, ys_ft.max() + pad

    if field is not None:
        nx, ny = 24, 24
        gx = np.linspace(x_lo, x_hi, nx)
        gy = np.linspace(y_lo, y_hi, ny)
        GX, GY = np.meshgrid(gx, gy)
        U = np.zeros_like(GX)
        V = np.zeros_like(GY)
        for i in range(ny):
            for j in range(nx):
                sx, sy = field(GX[i, j] * FT, GY[i, j] * FT)
                U[i, j] = -sx
                V[i, j] = -sy
        mag = np.sqrt(U**2 + V**2)
        if mag.max() > 1e-12:
            ax.streamplot(gx, gy, U, V, color=mag, cmap='Blues',
                          linewidth=0.7, density=1.2, arrowsize=0.8,
                          zorder=0)

    ax.plot(xs_ft, ys_ft, '-', color='gray', alpha=0.5, lw=2, zorder=1)
    ax.plot(xs_ft[0], ys_ft[0], 'D', color='gray', ms=6, zorder=2)

    if hole_xy_ft is not None:
        ax.add_patch(plt.Circle(hole_xy_ft, R_hole / FT,
                                color='black', zorder=5))

    ball, = ax.plot([], [], 'o', color='white', ms=12,
                    markeredgecolor='black', markeredgewidth=2, zorder=10)

    qkw = dict(angles='xy', scale_units='xy', scale=1, zorder=8,
               width=0.003 * diag)
    q_slope = ax.quiver(0, 0, 0, 0, color='royalblue', alpha=0.9,
                        label='slope (in-plane gravity)', **qkw)
    q_fric  = ax.quiver(0, 0, 0, 0, color='crimson', alpha=0.9,
                        label='friction', **qkw)
    q_net   = ax.quiver(0, 0, 0, 0, color='seagreen', alpha=0.9,
                        label='net', **qkw)

    info = ax.text(0.02, 0.98, '', transform=ax.transAxes, fontsize=10,
                   verticalalignment='top', family='monospace',
                   bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.85))
    ax.text(0.98, 0.02,
            f'arrow: {1/arrow_scale:.2f} m/s² per ft',
            transform=ax.transAxes, fontsize=8, ha='right',
            bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.7))

    ax.set_xlim(x_lo, x_hi)
    ax.set_ylim(y_lo, y_hi)
    ax.set_aspect('equal')
    ax.set_xlabel('down-line (ft)')
    ax.set_ylabel('cross-line (ft)')
    ax.legend(loc='upper right', fontsize=9)
    ax.grid(True, alpha=0.3)
    if title:
        ax.set_title(title, fontsize=12)

    ax_slider = fig.add_axes([0.15, 0.04, 0.7, 0.025])
    slider = Slider(ax_slider, 'Time (s)',
                    ts[0], ts[-1], valinit=ts[0], valfmt='%.2f s')

    def update(val):
        i = int(np.argmin(np.abs(ts - slider.val)))
        bx, by = xs_ft[i], ys_ft[i]

        ball.set_data([bx], [by])

        off = np.array([[bx, by]])
        q_slope.set_offsets(off)
        q_slope.set_UVC(grav_x[i] * arrow_scale, grav_y[i] * arrow_scale)
        q_fric.set_offsets(off)
        q_fric.set_UVC(fric_x[i] * arrow_scale, fric_y[i] * arrow_scale)
        q_net.set_offsets(off)
        q_net.set_UVC(net_x[i] * arrow_scale, net_y[i] * arrow_scale)

        info.set_text(
            f't     = {ts[i]:.3f} s\n'
            f'speed = {speeds[i]:.2f} m/s\n'
            f'break = {ys_ft[i] * 12:+.1f} in')
        fig.canvas.draw_idle()

    slider.on_changed(update)
    update(ts[0])
    plt.show()
    return fig, ax


def compare_uphill_downhill():
    """Demo: same cross-slope putt, uphill vs downhill vs flat."""
    from putt import build_putt, to_slope
    from green import ConstantField

    cross = to_slope(2.0)   # 2% cross-slope (sy > 0: rises toward +y, ball breaks -y)

    specs = [
        dict(stimp_ft=10, hole_distance_ft=15, aim_inches=0,
             equiv_flat_ft=16, slope_x=1.0, slope_y=2.0),
        dict(stimp_ft=10, hole_distance_ft=15, aim_inches=0,
             equiv_flat_ft=16, slope_x=0.0, slope_y=2.0),
        dict(stimp_ft=10, hole_distance_ft=15, aim_inches=0,
             equiv_flat_ft=16, slope_x=-1.0, slope_y=2.0),
    ]
    labels = ['uphill (1%)', 'flat along line', 'downhill (1%)']

    details = []
    for s in specs:
        P = build_putt(s)
        field = ConstantField(to_slope(s['slope_x']), cross)
        details.append(simulate_detailed(P, field))

    plot_forces(details, labels,
                title='Uphill vs Downhill: why downhill putts break more')
    plt.show()

    for d, lbl in zip(details, labels):
        print(f"  {lbl:20s}  duration={d['ts'][-1]:.2f}s  "
              f"break={d['ys'][-1]/IN:+.1f}in  "
              f"{'MADE' if d['made'] else 'missed'}")


def plot_slope_sweep(stimp_ft=10, hole_distance_ft=15,
                     slopes_deg=None, speed_offsets_ft=None,
                     n_angles=24, title=None):
    """Starburst view: putts from every direction into a central hole.

    Precomputes all combos of slope / speed / approach angle.
    Three sliders select the active approach angle, slope, and speed.
    """
    from putt import build_putt
    from green import ConstantField
    from sim import simulate
    from matplotlib.widgets import Slider

    if slopes_deg is None:
        slopes_deg = [round(x, 1) for x in np.arange(0, 2.5, 0.5).tolist()]
    if speed_offsets_ft is None:
        speed_offsets_ft = list(range(-2, 5))
    slopes_deg = list(slopes_deg)
    speed_offsets_ft = list(speed_offsets_ft)
    angles_deg = np.linspace(0, 360, n_angles, endpoint=False)
    D_ft = hole_distance_ft
    D_m = D_ft * FT

    print(f'Precomputing {len(slopes_deg)} slopes × {len(speed_offsets_ft)} '
          f'speeds × {n_angles} angles = '
          f'{len(slopes_deg)*len(speed_offsets_ft)*n_angles} sims...',
          end=' ', flush=True)

    # data[(si,vi)] = list of (x_ft, y_ft, break_inches, x_at_hole_ft, y_at_hole_ft)
    data = {}
    for si, sdeg in enumerate(slopes_deg):
        mag = np.tan(np.radians(sdeg))
        sx_world, sy_world = mag, 0.0
        for vi, spd_off in enumerate(speed_offsets_ft):
            equiv = D_ft + spd_off
            runs = []
            for deg in angles_deg:
                alpha = np.radians(deg)
                ca, sa = np.cos(alpha), np.sin(alpha)
                sx_local = -sx_world * ca - sy_world * sa
                sy_local =  sx_world * sa - sy_world * ca
                field = ConstantField(sx_local, sy_local)
                P = build_putt(dict(stimp_ft=stimp_ft,
                                    hole_distance_ft=D_ft,
                                    aim_inches=0, equiv_flat_ft=equiv))
                r = simulate(P, field, stop_at_hole=False)
                x_sim, y_sim = r['xs'], r['ys']

                cross = np.diff(np.sign(x_sim - D_m))
                idxs = np.flatnonzero(cross)
                if len(idxs) > 0:
                    j = idxs[0]
                    frac = (D_m - x_sim[j]) / (x_sim[j+1] - x_sim[j] + 1e-30)
                    y_at_hole = y_sim[j] + frac * (y_sim[j+1] - y_sim[j])
                    x_at_hole_sim = D_m
                else:
                    nearest = np.argmin(np.abs(x_sim - D_m))
                    y_at_hole = y_sim[nearest]
                    x_at_hole_sim = x_sim[nearest]

                xw = (D_m - x_sim) * ca + y_sim * sa
                yw = (D_m - x_sim) * sa - y_sim * ca

                xh_w = (D_m - x_at_hole_sim) * ca + y_at_hole * sa
                yh_w = (D_m - x_at_hole_sim) * sa - y_at_hole * ca

                runs.append((xw / FT, yw / FT, y_at_hole / IN,
                              xh_w / FT, yh_w / FT))
            data[(si, vi)] = runs
    print('done.')

    # Build figure
    fig, ax = plt.subplots(figsize=(10, 10))
    plt.subplots_adjust(bottom=0.22)

    ax.add_patch(plt.Circle((0, 0), R_hole / FT, color='black', zorder=5))

    # Downhill arrow — always toward -x
    ax.annotate('', xy=(0.04, 0.04), xytext=(0.12, 0.04),
                xycoords='axes fraction', textcoords='axes fraction',
                arrowprops=dict(arrowstyle='->', color='steelblue',
                                lw=2.5, alpha=0.7))
    slope_label = ax.text(0.13, 0.04, '', fontsize=9,
                          color='steelblue', fontweight='bold',
                          transform=ax.transAxes, va='center')

    colors = [plt.cm.jet(i / n_angles) for i in range(n_angles)]
    lines = []
    dots_start = []
    for i in range(n_angles):
        line, = ax.plot([], [], '-', color=colors[i], lw=1.2, alpha=0.15, zorder=2)
        dot, = ax.plot([], [], 'o', color=colors[i], ms=4, alpha=0.15, zorder=3)
        lines.append(line)
        dots_start.append(dot)

    break_line, = ax.plot([], [], ':', color='gray', lw=1.5, alpha=0.7, zorder=3)

    info = ax.text(0.98, 0.98, '', transform=ax.transAxes, fontsize=11,
                   ha='right', va='top', family='monospace',
                   bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.85))

    pad = D_ft * 0.25
    lim = D_ft + pad
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect('equal')
    ax.set_xlabel('x (ft)')
    ax.set_ylabel('y (ft)')
    ax.grid(True, alpha=0.3)
    ax.set_title(title or
                 f'Putt traces from every direction ({D_ft} ft, stimp {stimp_ft})',
                 fontsize=12)

    ax_ang = fig.add_axes([0.15, 0.12, 0.7, 0.02])
    ax_slp = fig.add_axes([0.15, 0.07, 0.7, 0.02])
    ax_spd = fig.add_axes([0.15, 0.02, 0.7, 0.02])

    sl_ang = Slider(ax_ang, 'Approach', 0, n_angles - 1,
                    valinit=0, valstep=1, valfmt='%.0f')
    sl_slp = Slider(ax_slp, 'Slope', 0, len(slopes_deg) - 1,
                    valinit=min(2, len(slopes_deg) - 1), valstep=1,
                    valfmt='%.0f')
    sl_spd = Slider(ax_spd, 'Speed', 0, len(speed_offsets_ft) - 1,
                    valinit=speed_offsets_ft.index(0) if 0 in speed_offsets_ft else 0,
                    valstep=1, valfmt='%.0f')

    def update(_=None):
        si = int(sl_slp.val)
        vi = int(sl_spd.val)
        sel = int(sl_ang.val)
        runs = data[(si, vi)]

        for i, (line, dot) in enumerate(zip(lines, dots_start)):
            xf, yf = runs[i][0], runs[i][1]
            line.set_data(xf, yf)
            dot.set_data([xf[0]], [yf[0]])
            if i == sel:
                line.set_alpha(1.0)
                line.set_linewidth(3.0)
                line.set_zorder(4)
                dot.set_alpha(1.0)
                dot.set_markersize(7)
                dot.set_zorder(5)
            else:
                line.set_alpha(0.15)
                line.set_linewidth(1.2)
                line.set_zorder(2)
                dot.set_alpha(0.15)
                dot.set_markersize(4)
                dot.set_zorder(3)

        _, _, brk, bx, by = runs[sel]
        break_line.set_data([0, bx], [0, by])

        side = 'left' if brk > 0 else 'right'
        spd_off = speed_offsets_ft[vi]
        if spd_off == 0:
            spd_str = f'{D_ft} ft'
        elif spd_off > 0:
            spd_str = f'{D_ft}+{spd_off} ft'
        else:
            spd_str = f'{D_ft}{spd_off} ft'
        info.set_text(
            f'approach:  {angles_deg[sel]:5.0f}°\n'
            f'slope:     {slopes_deg[si]:.1f}°\n'
            f'hit like:  {spd_str} flat\n'
            f'break:     {abs(brk):.1f}\" {side}')
        slope_label.set_text(f'  downhill ({slopes_deg[si]:.1f}°)')
        fig.canvas.draw_idle()

    sl_ang.on_changed(update)
    sl_slp.on_changed(update)
    sl_spd.on_changed(update)
    update()

    plt.show()
    return fig, ax


def plot_optimized(result, field, title=None):
    """Static 2D plot of optimized putt: speed-colored path + dotted aim line.

    result : dict from optimize_putt()
    field  : slope field used in optimization
    """
    from matplotlib.collections import LineCollection

    P = result['P']
    traj = result['trajectory']

    xs_ft = traj['xs'] / FT
    ys_ft = traj['ys'] / FT
    speeds = traj['speeds']
    xh_ft = P['x_hole'] / FT
    yh_ft = P['y_hole'] / FT

    aim_angle = P['aim_angle']
    aim_len = P['x_hole'] / np.cos(aim_angle) / FT
    aim_x = aim_len * np.cos(aim_angle)
    aim_y = aim_len * np.sin(aim_angle)

    # Axis limits — equal scaling, wide figure
    x_all = np.concatenate([xs_ft, [0, xh_ft]])
    y_all = np.concatenate([ys_ft, [0, yh_ft, aim_y]])
    x_pad = max((x_all.max() - x_all.min()) * 0.15, 1.0)
    y_pad = max((y_all.max() - y_all.min()) * 0.4, 1.5)
    x_lo, x_hi = x_all.min() - x_pad, x_all.max() + x_pad
    y_lo, y_hi = y_all.min() - y_pad, y_all.max() + y_pad

    fig, ax = plt.subplots(figsize=(14, 6))

    # Streamplot background
    if field is not None:
        nx, ny = 24, 24
        gx = np.linspace(x_lo, x_hi, nx)
        gy = np.linspace(y_lo, y_hi, ny)
        GX, GY = np.meshgrid(gx, gy)
        U = np.zeros_like(GX)
        V = np.zeros_like(GY)
        for i in range(ny):
            for j in range(nx):
                sx, sy = field(GX[i, j] * FT, GY[i, j] * FT)
                U[i, j] = -sx
                V[i, j] = -sy
        mag_f = np.sqrt(U**2 + V**2)
        if mag_f.max() > 1e-12:
            ax.streamplot(gx, gy, U, V, color=mag_f, cmap='Blues',
                          linewidth=0.7, density=1.2, arrowsize=0.8,
                          zorder=0)

    # Straight ball-to-hole line
    ax.plot([0, xh_ft], [0, yh_ft], ':', color='gray', lw=1.5,
            label='ball → hole', zorder=2)

    # Dotted aim line (ball → aim point at hole distance)
    ax.plot([0, aim_x], [0, aim_y], ':', color='red', lw=2,
            label='aim line', zorder=3)
    ax.plot(aim_x, aim_y, 'x', color='red', ms=10, mew=3, zorder=6)

    # Break measurement line (aim point → hole) with arrow
    side = 'left' if result['aim_inches'] > 0 else 'right'
    ax.annotate('', xy=(xh_ft, yh_ft), xytext=(aim_x, aim_y),
                arrowprops=dict(arrowstyle='->', color='orange',
                                lw=2, ls='--'),
                zorder=3)
    break_mid_x = (aim_x + xh_ft) / 2
    break_mid_y = (aim_y + yh_ft) / 2
    ax.annotate(f'{abs(result["aim_inches"]):.1f}" {side}',
                xy=(break_mid_x, break_mid_y), fontsize=10,
                color='darkorange', fontweight='bold',
                ha='center', va='bottom', zorder=7)

    # Speed-colored ball path (jet: red=fast, blue=slow)
    points = np.column_stack([xs_ft, ys_ft]).reshape(-1, 1, 2)
    segments = np.concatenate([points[:-1], points[1:]], axis=1)
    lc = LineCollection(segments, cmap='jet', zorder=4)
    lc.set_array(speeds[:-1])
    lc.set_linewidth(3)
    ax.add_collection(lc)
    cbar = fig.colorbar(lc, ax=ax, shrink=0.6, pad=0.02)
    cbar.set_label('speed (m/s)', fontsize=10)

    # Ball start
    ax.plot(0, 0, 'D', color='green', ms=8, zorder=6, label='ball')

    # Hole
    ax.add_patch(plt.Circle((xh_ft, yh_ft), R_hole / FT,
                             color='black', zorder=5))
    ax.add_patch(plt.Circle((xh_ft, yh_ft), R_hole / FT * 1.5,
                             fill=False, edgecolor='gray', lw=1, zorder=5))

    # Annotation
    aim_abs = abs(result['aim_inches'])
    info_text = (
        f'aim:      {aim_abs:.1f}" {side}\n'
        f'hit like: {result["equiv_flat_ft"]:.1f} ft flat\n'
        f'rollout:  {result["rollout_in"]:.1f}"\n'
        f'made:     {result["made"]}'
    )
    ax.text(0.02, 0.98, info_text, transform=ax.transAxes, fontsize=11,
            va='top', family='monospace',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.85))

    ax.set_xlim(x_lo, x_hi)
    ax.set_ylim(y_lo, y_hi)
    ax.set_aspect('equal')
    ax.set_xlabel('distance (ft)')
    ax.set_ylabel('cross (ft)')
    ax.legend(loc='upper right', fontsize=10)
    ax.grid(True, alpha=0.3)
    if title:
        ax.set_title(title, fontsize=12)
    fig.tight_layout()
    plt.show()
    return fig, ax


def plot_slope_field(field, hole_distance_ft, readings=None,
                     width_ft=8, title=None):
    """Visualize a slope field: streamplot + arrows at measurement nodes.

    field            : SlopeField or ConstantField
    hole_distance_ft : distance to hole (for axis range)
    readings         : list of dicts with x_ft, y_ft, s_par, s_perp (optional,
                       shows measurement locations as dots)
    width_ft         : width of the viewing area
    """
    D = hole_distance_ft
    pad = 2
    x_lo, x_hi = -pad, D + pad
    y_lo, y_hi = -width_ft / 2 - pad, width_ft / 2 + pad

    fig, ax = plt.subplots(figsize=(14, 6))

    nx, ny = 30, 20
    gx = np.linspace(x_lo, x_hi, nx)
    gy = np.linspace(y_lo, y_hi, ny)
    GX, GY = np.meshgrid(gx, gy)
    U = np.zeros_like(GX)
    V = np.zeros_like(GY)
    slope_mag = np.zeros_like(GX)
    for i in range(ny):
        for j in range(nx):
            sx, sy = field(GX[i, j] * FT, GY[i, j] * FT)
            U[i, j] = -sx
            V[i, j] = -sy
            slope_mag[i, j] = np.degrees(np.arctan(np.hypot(sx, sy)))

    contour = ax.contourf(gx, gy, slope_mag, levels=12, cmap='YlOrRd',
                          alpha=0.4, zorder=0)
    cbar = fig.colorbar(contour, ax=ax, shrink=0.7, pad=0.02)
    cbar.set_label('slope magnitude (deg)', fontsize=10)

    mag = np.sqrt(U**2 + V**2)
    if mag.max() > 1e-12:
        ax.streamplot(gx, gy, U, V, color='steelblue',
                      linewidth=0.8, density=1.5, arrowsize=0.8,
                      zorder=1)

    if readings is not None:
        for r in readings:
            ax.plot(r['x_ft'], r['y_ft'], 's', color='black', ms=6, zorder=5)
            sx, sy = field(r['x_ft'] * FT, r['y_ft'] * FT)
            scale = D * 0.08 / max(mag.max(), 1e-6)
            ax.annotate('', xy=(r['x_ft'] - sx * scale, r['y_ft'] - sy * scale),
                        xytext=(r['x_ft'], r['y_ft']),
                        arrowprops=dict(arrowstyle='->', color='black', lw=1.5),
                        zorder=5)

    ax.plot(0, 0, 'D', color='green', ms=10, zorder=6, label='ball')
    ax.add_patch(plt.Circle((D, 0), R_hole / FT, color='black', zorder=6))
    ax.plot([0, D], [0, 0], ':', color='gray', lw=1, zorder=2)

    ax.set_xlim(x_lo, x_hi)
    ax.set_ylim(y_lo, y_hi)
    ax.set_aspect('equal')
    ax.set_xlabel('distance (ft)')
    ax.set_ylabel('cross (ft)')
    ax.legend(loc='upper right', fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.set_title(title or 'Slope field', fontsize=12)
    fig.tight_layout()
    plt.show()
    return fig, ax


def demo_interactive():
    """Demo: interactive force-arrow view on a single downhill breaking putt."""
    from putt import build_putt, to_slope
    from green import ConstantField

    P = build_putt(dict(stimp_ft=10, hole_distance_ft=15,
                        aim_inches=0, equiv_flat_ft=16))
    field = ConstantField(to_slope(-1.0), to_slope(2.0))
    d = simulate_detailed(P, field)

    plot_interactive(d,
                     hole_xy_ft=(P['x_hole'] / FT, P['y_hole'] / FT),
                     field=field,
                     title='Downhill breaking putt — force arrows')


if __name__ == '__main__':
    import sys
    if '--sweep' in sys.argv or '-s' in sys.argv:
        plot_slope_sweep()
    elif '--interactive' in sys.argv or '-i' in sys.argv:
        demo_interactive()
    else:
        compare_uphill_downhill()
        demo_interactive()

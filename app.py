"""
Streamlit app — Around-the-clock putting visualizer.
Run with: streamlit run app.py
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
import streamlit as st

from putt import build_putt, FT, IN
from green import ConstantField
from sim import simulate, R_hole
from optimize import optimize_putt
import base64
import os


@st.cache_data(show_spinner='Running simulations...')
def precompute(stimp_ft, hole_distance_ft, slopes_deg, speed_offsets_ft, n_angles):
    """Simulate all combos of slope × speed × approach angle.

    Returns a nested dict: data[(si, vi)] = list of n_angles tuples,
    each (xs_ft, ys_ft, break_in, xh_ft, yh_ft).
    """
    angles_deg = np.linspace(0, 360, n_angles, endpoint=False)
    D_ft = hole_distance_ft
    D_m = D_ft * FT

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
                sy_local = sx_world * sa - sy_world * ca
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
                    frac = (D_m - x_sim[j]) / (x_sim[j + 1] - x_sim[j] + 1e-30)
                    y_at_hole = y_sim[j] + frac * (y_sim[j + 1] - y_sim[j])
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

    return data, list(angles_deg)


def _to_golfer_coords(xw, yw, alpha_rad, D_ft):
    """Transform starburst world coords to golfer's-eye view.

    Golfer view: ball at (0,0) bottom, hole at (0, D_ft) top.
    +x = golfer's right, +y = toward hole.
    """
    ca, sa = np.cos(alpha_rad), np.sin(alpha_rad)
    xp = xw - D_ft * ca
    yp = yw - D_ft * sa
    x_g = -xp * sa + yp * ca
    y_g = -xp * ca - yp * sa
    return x_g, y_g


@st.cache_data(show_spinner='Optimizing...')
def compute_optimal(stimp_ft, hole_distance_ft, slope_deg, approach_deg,
                    rollout_target_in=18):
    """Run optimizer for a single putt configuration."""
    mag = np.tan(np.radians(slope_deg))
    alpha = np.radians(approach_deg)
    ca, sa = np.cos(alpha), np.sin(alpha)
    field = ConstantField(-mag * ca, mag * sa)
    result = optimize_putt(stimp_ft, hole_distance_ft, field,
                           rollout_target_in=rollout_target_in)
    return dict(
        aim_inches=result['aim_inches'],
        equiv_flat_ft=result['equiv_flat_ft'],
        rollout_in=result['rollout_in'],
        made=result['made'],
        traj_xs=result['trajectory']['xs'],
        traj_ys=result['trajectory']['ys'],
        traj_speeds=result['trajectory']['speeds'],
    )


def draw_starburst(data, angles_deg, slopes_deg, speed_offsets_ft,
                   hole_distance_ft, stimp_ft, si, vi, sel):
    """Render the starburst plot for given slider values. Returns a figure."""
    n_angles = len(angles_deg)
    D_ft = hole_distance_ft
    runs = data[(si, vi)]

    fig, ax = plt.subplots(figsize=(7, 7))

    ax.add_patch(plt.Circle((0, 0), R_hole / FT, color='black', zorder=5))

    colors = [plt.cm.jet(i / n_angles) for i in range(n_angles)]

    for i in range(n_angles):
        xf, yf = runs[i][0], runs[i][1]
        if i == sel:
            ax.plot(xf, yf, '-', color=colors[i], lw=3, alpha=1.0, zorder=4)
            ax.plot(xf[0], yf[0], 'o', color=colors[i], ms=7, zorder=5)
        else:
            ax.plot(xf, yf, '-', color=colors[i], lw=1.2, alpha=0.15, zorder=2)
            ax.plot(xf[0], yf[0], 'o', color=colors[i], ms=4, alpha=0.15, zorder=3)

    _, _, brk, bx, by = runs[sel]
    ax.plot([0, bx], [0, by], ':', color='gray', lw=1.5, alpha=0.7, zorder=3)

    ax.annotate('', xy=(0.04, 0.04), xytext=(0.12, 0.04),
                xycoords='axes fraction', textcoords='axes fraction',
                arrowprops=dict(arrowstyle='->', color='steelblue',
                                lw=2.5, alpha=0.7))
    ax.text(0.13, 0.04, f'  downhill ({slopes_deg[si]:.1f}°)',
            fontsize=9, color='steelblue', fontweight='bold',
            transform=ax.transAxes, va='center')

    side = 'left' if brk > 0 else 'right'
    spd_off = speed_offsets_ft[vi]
    if spd_off == 0:
        spd_str = f'{D_ft} ft'
    elif spd_off > 0:
        spd_str = f'{D_ft}+{spd_off} ft'
    else:
        spd_str = f'{D_ft}{spd_off} ft'

    ax.text(0.98, 0.98,
            f'approach:  {angles_deg[sel]:5.0f}°\n'
            f'slope:     {slopes_deg[si]:.1f}°\n'
            f'hit like:  {spd_str} flat\n'
            f'break:     {abs(brk):.1f}" {side}',
            transform=ax.transAxes, fontsize=11,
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
    ax.set_title(f'Putt traces — {D_ft} ft, stimp {stimp_ft}',
                 fontsize=12)
    fig.tight_layout()
    return fig


def draw_golfer_view(hole_distance_ft, stimp_ft, slope_deg, direction_deg,
                     opt_result):
    """Golfer's-eye view with optimized putt path."""
    D_ft = hole_distance_ft
    alpha = np.radians(direction_deg)
    ca, sa = np.cos(alpha), np.sin(alpha)

    fig, ax = plt.subplots(figsize=(7, 5))

    # Hole at top
    ax.add_patch(plt.Circle((0, D_ft), R_hole / FT,
                             color='black', zorder=5))
    ax.add_patch(plt.Circle((0, D_ft), R_hole / FT * 1.5,
                             fill=False, edgecolor='gray', lw=1, zorder=5))

    # Ball start
    ax.plot(0, 0, 'D', color='green', ms=10, zorder=6)

    # Downhill arrow in golfer coords
    dh_x, dh_y = sa, ca
    arrow_len = D_ft * 0.12
    cx, cy = -D_ft * 0.38, D_ft * 0.08
    ax.annotate('', xy=(cx + dh_x * arrow_len, cy + dh_y * arrow_len),
                xytext=(cx, cy),
                arrowprops=dict(arrowstyle='->', color='steelblue',
                                lw=2.5, alpha=0.7),
                zorder=7)
    ax.text(cx - arrow_len * 0.3, cy - arrow_len * 0.6,
            f'downhill\n({slope_deg:.1f}°)',
            fontsize=8, color='steelblue', fontweight='bold',
            ha='center', zorder=7)

    # Fall line
    if slope_deg > 0:
        fall_len = D_ft * 0.55
        mid_y = D_ft / 2
        ax.plot([-dh_x * fall_len, dh_x * fall_len],
                [mid_y - dh_y * fall_len, mid_y + dh_y * fall_len],
                '-', color='lightgray', lw=1.5, alpha=0.5, zorder=1)

    # Optimized putt path — speed-colored
    D_m = D_ft * FT
    opt_xw = ((D_m - opt_result['traj_xs']) * ca
              + opt_result['traj_ys'] * sa) / FT
    opt_yw = ((D_m - opt_result['traj_xs']) * sa
              - opt_result['traj_ys'] * ca) / FT
    opt_xg, opt_yg = _to_golfer_coords(opt_xw, opt_yw, alpha, D_ft)
    points = np.column_stack([opt_xg, opt_yg]).reshape(-1, 1, 2)
    segments = np.concatenate([points[:-1], points[1:]], axis=1)
    lc = LineCollection(segments, cmap='jet', zorder=4)
    lc.set_array(opt_result['traj_speeds'][:-1])
    lc.set_linewidth(3)
    ax.add_collection(lc)
    fig.colorbar(lc, ax=ax, shrink=0.3, pad=0.02, label='m/s')

    aim_ft = opt_result['aim_inches'] * IN / FT
    equiv_ft = opt_result['equiv_flat_ft']
    dir_len = np.hypot(aim_ft, D_ft)
    target_x = -aim_ft * equiv_ft / dir_len
    target_y = D_ft * equiv_ft / dir_len

    # Aim line from ball to "where to aim" target
    ax.plot([0, target_x], [0, target_y], '--', color='gray',
            lw=1.5, alpha=0.6, zorder=3)
    # Target marker — aim here, hit with this speed
    ax.plot(target_x, target_y, 'o', color='limegreen', ms=8,
            markeredgecolor='black', markeredgewidth=1.5, zorder=6)
    # Lateral offset at hole plane (where the aim ray crosses y=D_ft)
    cross_x = target_x * D_ft / target_y if abs(target_y) > 1e-6 else 0
    ax.plot(cross_x, D_ft, '+', color='gray', ms=8, mew=2,
            alpha=0.5, zorder=5)

    pad_x = D_ft * 0.5
    pad_y = D_ft * 0.15
    ax.set_xlim(-pad_x, pad_x)
    ax.set_ylim(-pad_y, D_ft + pad_y)
    ax.set_aspect('equal')
    ax.set_xlabel('left / right (ft)')
    ax.set_ylabel('toward hole (ft)')
    ax.grid(True, alpha=0.3)
    ax.set_title(f"Golfer's view — {D_ft} ft, stimp {stimp_ft}",
                 fontsize=12)
    fig.tight_layout()
    return fig


# --- Streamlit layout ---

st.set_page_config(page_title='Putting Simulator', layout='wide')
st.title('Putting Visualizer')

with st.sidebar:
    st.header('Green parameters')
    stimp = st.slider('Stimp (ft)', 6, 14, 10, key='stimp')
    dist = st.slider('Hole distance (ft)', 5, 40, 15)
    n_angles = st.select_slider('Angle increments',
                                options=[12, 15, 18, 24, 36],
                                value=24)

slopes_deg = [round(x, 1) for x in np.arange(0, 2.5, 0.5)]
speed_offsets_ft = list(range(-2, 5))

data, angles_deg = precompute(stimp, dist,
                              tuple(slopes_deg), tuple(speed_offsets_ft),
                              n_angles)

tab_golfer, tab_starburst, tab_theory = st.tabs(
    ["Golfer's View", 'Around the Clock', 'Theory'])

# --- Golfer's View tab ---
with tab_golfer:
    col_plot, col_controls = st.columns([3, 1])

    with col_controls:
        g_slope = st.slider('Slope (°)', 0.0, 3.0, 1.0, step=0.1,
                            key='g_slope')
        g_dir = st.slider('Slope direction (°)', 0, 359, 0,
                          key='g_dir',
                          help='0°=downhill, 90°=breaks left, '
                               '180°=uphill, 270°=breaks right')
        g_rollout = st.slider('Rollout past hole (in)', 6, 36, 18,
                              key='g_rollout')

        opt = compute_optimal(stimp, dist, g_slope, float(g_dir),
                              rollout_target_in=g_rollout)

        # Slope info
        _alpha = np.radians(float(g_dir))
        _ca, _sa = np.cos(_alpha), np.sin(_alpha)
        if abs(_ca) > abs(_sa):
            _slope_desc = 'Downhill' if _ca > 0 else 'Uphill'
        else:
            _slope_desc = 'Right-to-left' if _sa > 0 else 'Left-to-right'
        _off_fall = (np.degrees(np.arccos(min(abs(_ca), 1.0)))
                     if g_slope > 0 else 0)

        st.markdown('---')
        st.markdown(f'**{_slope_desc}** · {_off_fall:.0f}° off fall line')

        aim_abs = abs(opt['aim_inches'])
        aim_side = 'left' if opt['aim_inches'] > 0 else 'right'
        st.metric('Aim', f'{aim_abs:.1f}" {aim_side}')
        st.metric('Hit like', f'{opt["equiv_flat_ft"]:.1f} ft flat')
        st.metric('Rollout', f'{opt["rollout_in"]:.0f}"')

    with col_plot:
        fig = draw_golfer_view(dist, stimp, g_slope, float(g_dir), opt)
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

# --- Starburst tab ---
with tab_starburst:
    col_plot2, col_controls2 = st.columns([3, 1])

    with col_controls2:
        slope_val = st.select_slider('Slope (°)',
                                     options=slopes_deg,
                                     value=1.0,
                                     key='s_slope')
        si = slopes_deg.index(slope_val)

        speed_val = st.select_slider('Speed offset (ft)',
                                     options=speed_offsets_ft,
                                     value=0,
                                     key='s_speed')
        vi = speed_offsets_ft.index(speed_val)

        angle_options = [f'{a:.0f}°' for a in angles_deg]
        sel_label = st.select_slider('Approach angle',
                                     options=angle_options,
                                     value=angle_options[0],
                                     key='s_angle')
        sel = angle_options.index(sel_label)

        runs = data[(si, vi)]
        _, _, brk, _, _ = runs[sel]
        side = 'left' if brk > 0 else 'right'
        st.metric('Break at hole', f'{abs(brk):.1f}" {side}')

    with col_plot2:
        fig = draw_starburst(data, angles_deg, slopes_deg, speed_offsets_ft,
                             dist, stimp, si, vi, sel)
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

# --- Theory tab ---
with tab_theory:
    pdf_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            'putting_simulator.pdf')
    if os.path.exists(pdf_path):
        with open(pdf_path, 'rb') as f:
            b64 = base64.b64encode(f.read()).decode()
        st.markdown(
            f'<iframe src="data:application/pdf;base64,{b64}" '
            f'width="100%" height="800" type="application/pdf"></iframe>',
            unsafe_allow_html=True)
    else:
        st.warning('Theory document (putting_simulator.pdf) not found.')

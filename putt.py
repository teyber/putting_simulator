"""Golfer-friendly putt spec -> SI simulation params (your build_putt)."""
import numpy as np

FT = 0.3048
IN = 0.0254
g = 9.81


def to_slope(val, slope_as_percent=True):
    return val / 100.0 if slope_as_percent else np.tan(np.radians(val))


def build_putt(p, dt=0.001, t_max=30.0, v_stop=0.02, eps=1e-4):
    """p: dict with stimp_ft, hole_distance_ft, aim_inches, equiv_flat_ft.
    (slope_x/slope_y are NOT used for dynamics anymore -- the SlopeField
     supplies slope. They're kept only for building a ConstantField.)"""
    mu_r = 1.83 ** 2 / (2 * g * p['stimp_ft'] * FT)
    mu_s = mu_r * 1.2

    D = p['hole_distance_ft'] * FT
    x_hole, y_hole = D, 0.0

    aim_offset = p['aim_inches'] * IN
    aim_angle = np.arctan2(aim_offset, D)

    speed0 = np.sqrt(2 * mu_r * g * p['equiv_flat_ft'] * FT)
    vx0 = speed0 * np.cos(aim_angle)
    vy0 = speed0 * np.sin(aim_angle)

    return dict(
        mu_r=mu_r, mu_s=mu_s,
        x_hole=x_hole, y_hole=y_hole, aim_offset=aim_offset,
        state0=np.array([0.0, 0.0, vx0, vy0]),
        speed0=speed0, aim_angle=aim_angle,
        dt=dt, t_max=t_max, v_stop=v_stop, eps=eps,
        spec=p,
    )
"""
Putting dynamics with a spatially-varying slope field.
Mirrors your original deriv/rk4/simulate but reads gravity from field(x,y).
"""
import numpy as np

FT = 0.3048
IN = 0.0254
g = 9.81
R_hole = 4.25 * IN / 2.0


def deriv(state, P, field):
    x, y, vx, vy = state
    sx, sy = field(x, y)                  # slope vector at ball position
    gx, gy = -g * sx, -g * sy            # gravity-parallel accel
    speed = np.hypot(vx, vy)
    inv = 1.0 / np.sqrt(speed ** 2 + P['eps'] ** 2)
    ax = gx - P['mu_r'] * g * vx * inv
    ay = gy - P['mu_r'] * g * vy * inv
    return np.array([vx, vy, ax, ay])


def rk4_step(state, dt, P, field):
    k1 = deriv(state, P, field)
    k2 = deriv(state + 0.5 * dt * k1, P, field)
    k3 = deriv(state + 0.5 * dt * k2, P, field)
    k4 = deriv(state + dt * k3, P, field)
    return state + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)


def _local_g_par_mag(state, field):
    sx, sy = field(state[0], state[1])
    return np.hypot(-g * sx, -g * sy)


def simulate(P, field, stop_at_hole=True):
    state = P['state0'].copy()
    xh, yh = P['x_hole'], P['y_hole']
    dt, t_max, v_stop = P['dt'], P['t_max'], P['v_stop']
    t = 0.0
    xs, ys = [state[0]], [state[1]]
    speeds = [np.hypot(state[2], state[3])]
    min_dist = np.hypot(state[0] - xh, state[1] - yh)
    i_min = 0
    made = min_dist <= R_hole

    while t < t_max:
        speed = np.hypot(state[2], state[3])
        if speed < v_stop and _local_g_par_mag(state, field) < P['mu_s'] * g:
            break
        state = rk4_step(state, dt, P, field)
        t += dt
        xs.append(state[0]); ys.append(state[1])
        speeds.append(np.hypot(state[2], state[3]))
        d = np.hypot(state[0] - xh, state[1] - yh)
        if d < min_dist:
            min_dist = d
            i_min = len(xs) - 1
        if d <= R_hole:
            made = True
            if stop_at_hole:
                break

    xs, ys, speeds = np.array(xs), np.array(ys), np.array(speeds)
    return dict(xs=xs, ys=ys, speeds=speeds, made=made,
                min_dist=min_dist, i_min=i_min,
                speed_at_min=speeds[i_min])


def rollout_sim(P, field, start_xy, direction_xy, speed):
    """Roll a ball from start_xy in direction_xy at `speed`; return stop
    distance in FEET. Used to check how far past the hole a putt would go."""
    vhat = np.asarray(direction_xy, float)
    n = np.hypot(*vhat)
    if n < 1e-12:
        return 0.0
    vhat /= n
    state = np.array([start_xy[0], start_xy[1], speed * vhat[0], speed * vhat[1]])
    dt, t_max, v_stop = P['dt'], P['t_max'], P['v_stop']
    t = 0.0
    while t < t_max:
        spd = np.hypot(state[2], state[3])
        if spd < v_stop and _local_g_par_mag(state, field) < P['mu_s'] * g:
            break
        state = rk4_step(state, dt, P, field)
        t += dt
    return np.hypot(state[0] - start_xy[0], state[1] - start_xy[1]) / FT


def rollout_closed_form(P, field, at_xy, direction_xy, speed):
    """Constant-slope closed form, evaluated with the LOCAL slope at at_xy.
    Returns feet, or np.inf if the ball would run away downhill."""
    sx, sy = field(at_xy[0], at_xy[1])
    gx, gy = -g * sx, -g * sy
    vhat = np.asarray(direction_xy, float)
    vhat /= (np.hypot(*vhat) + 1e-12)
    g_along = -(gx * vhat[0] + gy * vhat[1])     # + = uphill, decelerating
    decel = P['mu_r'] * g + g_along
    if decel <= 1e-4:
        return np.inf
    return speed ** 2 / (2 * decel) / FT
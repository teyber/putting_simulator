"""
Slope field for a putting green built from digital-level measurements.
Each node has a slope VECTOR (sx, sy) = rise/run in green-plane (x,y).
Supports inverse-distance and linear-ish interpolation, and lets you
leave nodes out (missing) so it interpolates from neighbors.
"""
import json
import os
import numpy as np

FT = 0.3048
_GREENS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'greens')


def slope_from_readings(s_par, s_perp, line_unit,
                        slope_as_percent=True):
    """Convert one node's two level readings into a slope vector (sx, sy).

    s_par  : reading with level pointing ALONG the line, ball->hole.
             + = uphill toward the hole (slows ball).
    s_perp : reading with level pointing ACROSS the line (rotated +90).
             + = green falls toward the LEFT of the travel direction.
    line_unit : (ux, uy) unit vector pointing ball->hole in green (x,y).
    slope_as_percent : True if readings are % grade, False if degrees.
    """
    def to_slope(v):
        return v / 100.0 if slope_as_percent else np.tan(np.radians(v))
    ux, uy = line_unit
    fwd = np.array([ux, uy])
    perp = np.array([-uy, ux])           # +90 deg = left of travel
    return to_slope(s_par) * fwd + to_slope(s_perp) * perp


class SlopeField:
    """Interpolates a slope vector to any (x,y) in FEET from scattered nodes.

    nodes_xy   : (N,2) positions in feet, green plane.
    slopes_xy  : (N,2) slope vectors (rise/run). Use np.nan for a missing
                 node you skipped measuring -- it gets dropped.
    method     : 'idw' (inverse distance) or 'linear' (LinearNDInterpolator,
                 falls back to nearest outside the hull).
    """
    def __init__(self, nodes_xy, slopes_xy, method='idw',
                 power=2.0, smooth=1e-6):
        nodes_xy = np.asarray(nodes_xy, float)
        slopes_xy = np.asarray(slopes_xy, float)
        # drop missing nodes (any nan in the slope vector)
        keep = ~np.isnan(slopes_xy).any(axis=1)
        self.nodes = nodes_xy[keep]
        self.slopes = slopes_xy[keep]
        if len(self.nodes) == 0:
            raise ValueError("No valid nodes after dropping missing ones.")
        self.method = method
        self.power = power
        self.smooth = smooth
        self._lin = None
        if method == 'linear' and len(self.nodes) >= 3:
            from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator
            self._lin = LinearNDInterpolator(self.nodes, self.slopes)
            self._near = NearestNDInterpolator(self.nodes, self.slopes)

    def __call__(self, x, y):
        """Return slope vector (sx, sy) at position (x, y) in feet."""
        if self.method == 'linear' and self._lin is not None:
            out = self._lin(x, y)
            if np.any(np.isnan(out)):            # outside hull -> nearest
                out = self._near(x, y)
            return np.asarray(out, float).reshape(2)
        # inverse-distance weighting
        d2 = (self.nodes[:, 0] - x) ** 2 + (self.nodes[:, 1] - y) ** 2 + self.smooth
        w = 1.0 / d2 ** (self.power / 2.0)
        w /= w.sum()
        return np.array([w @ self.slopes[:, 0], w @ self.slopes[:, 1]])


def make_grid(hole_distance_ft, cross_ft=2.0):
    """Generate a 3x3 measurement grid between ball and hole.

    Layout (looking from ball toward hole):
        at ball, halfway, at hole  ×  left, center, right

    hole_distance_ft : distance from ball to hole
    cross_ft         : distance left/right of putt line (default 2 ft)

    Returns list of 9 dicts with x_ft, y_ft, s_par=0, s_perp=0.
    Ordered row-by-row from ball to hole, left to right within each row.
    """
    D = hole_distance_ft
    positions = [
        (0.0,   +cross_ft, 'ball-left'),
        (0.0,    0.0,      'ball-center'),
        (0.0,   -cross_ft, 'ball-right'),
        (D / 2, +cross_ft, 'mid-left'),
        (D / 2,  0.0,      'mid-center'),
        (D / 2, -cross_ft, 'mid-right'),
        (D,     +cross_ft, 'hole-left'),
        (D,      0.0,      'hole-center'),
        (D,     -cross_ft, 'hole-right'),
    ]
    grid = []
    for x, y, label in positions:
        grid.append(dict(x_ft=round(x, 1), y_ft=round(y, 1),
                         s_par=0.0, s_perp=0.0, label=label))
    return grid


def input_readings(hole_distance_ft, stimp_ft=10, cross_ft=2.0):
    """Interactive CLI: prompt the user to enter slope readings at each grid point.

    Walks through the 3x3 grid from ball to hole. At each position,
    asks for s_par (+ = uphill toward hole) and s_perp (+ = falls left).
    Readings are in degrees (matching most digital levels).

    Returns (grid, field) ready for optimize_putt().
    """
    grid = make_grid(hole_distance_ft, cross_ft=cross_ft)

    row_labels = {0.0: 'AT BALL', round(hole_distance_ft / 2, 1): 'HALFWAY',
                  round(hole_distance_ft, 1): 'AT HOLE'}

    print(f'\n  Enter slope readings in DEGREES.')
    print(f'  s_par:  + = uphill toward hole')
    print(f'  s_perp: + = falls left (standing behind ball, looking at hole)')
    print(f'  Press Enter for 0.0, or type "skip" to leave a point out.\n')

    last_x = None
    for i, pt in enumerate(grid):
        if pt['x_ft'] != last_x:
            row = row_labels.get(pt['x_ft'], f'{pt["x_ft"]} ft')
            print(f'  --- {row} ({pt["x_ft"]} ft from ball) ---')
            last_x = pt['x_ft']

        prompt_label = pt['label'].split('-')[1].upper()
        prefix = f'    {prompt_label:6s} ({pt["x_ft"]:.0f}, {pt["y_ft"]:+.0f}) ft'

        raw_par = input(f'{prefix}  s_par: ').strip()
        if raw_par.lower() == 'skip':
            pt['s_par'] = float('nan')
            pt['s_perp'] = float('nan')
            print(f'           (skipped)')
            continue
        pt['s_par'] = float(raw_par) if raw_par else 0.0

        raw_perp = input(f'{"":>{len(prefix)}}  s_perp: ').strip()
        pt['s_perp'] = float(raw_perp) if raw_perp else 0.0

    line_unit = (1.0, 0.0)
    nodes_xy, slopes_xy = [], []
    for pt in grid:
        if np.isnan(pt['s_par']):
            continue
        pos = np.array([pt['x_ft'] * FT, pt['y_ft'] * FT])
        sv = slope_from_readings(pt['s_par'], pt['s_perp'], line_unit,
                                 slope_as_percent=False)
        nodes_xy.append(pos)
        slopes_xy.append(sv)

    field = SlopeField(np.array(nodes_xy), np.array(slopes_xy), method='idw')
    return grid, field


class ConstantField:
    """A slope field that returns the same slope everywhere."""
    def __init__(self, slope_x, slope_y):
        self._const = np.array([slope_x, slope_y], float)

    def __call__(self, x, y):
        return self._const


# --- Green persistence (greens/ directory) ---

def list_greens():
    """Return sorted list of saved green names."""
    if not os.path.isdir(_GREENS_DIR):
        return []
    return sorted(os.path.splitext(f)[0]
                  for f in os.listdir(_GREENS_DIR) if f.endswith('.json'))


def save_green(name, data):
    """Save a green definition to greens/{name}.json."""
    os.makedirs(_GREENS_DIR, exist_ok=True)
    path = os.path.join(_GREENS_DIR, f'{name}.json')
    data['name'] = name
    with open(path, 'w') as f:
        json.dump(data, f, indent=2)
    return path


def load_green(name):
    """Load a saved green by name. Returns (field, metadata dict).

    For 'measured' greens: builds a SlopeField from stored readings.
    For 'constant' greens: builds a ConstantField.
    """
    path = os.path.join(_GREENS_DIR, f'{name}.json')
    with open(path) as f:
        data = json.load(f)

    if data['type'] == 'constant':
        sx = np.tan(np.radians(data['s_par_deg']))
        sy_raw = np.tan(np.radians(data['s_perp_deg']))
        line_unit = (1.0, 0.0)
        sv = slope_from_readings(data['s_par_deg'], data['s_perp_deg'],
                                 line_unit, slope_as_percent=False)
        field = ConstantField(sv[0], sv[1])
        return field, data

    # measured
    readings = data['readings']
    line_unit = (1.0, 0.0)
    nodes_xy, slopes_xy = [], []
    for r in readings:
        if np.isnan(r.get('s_par', 0)):
            continue
        pos = np.array([r['x_ft'] * FT, r['y_ft'] * FT])
        sv = slope_from_readings(r['s_par'], r['s_perp'], line_unit,
                                 slope_as_percent=False)
        nodes_xy.append(pos)
        slopes_xy.append(sv)
    field = SlopeField(np.array(nodes_xy), np.array(slopes_xy), method='idw')
    return field, data
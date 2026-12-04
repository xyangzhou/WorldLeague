"""Triangle intersections used by template preparation and WorldLeague tray scoring. Run worldleague generate --help."""

import numpy as np


def height_on_triangles(triangles, xy):
    """Intersections of a vertical line with triangles, in the same frame."""
    a, b, c = triangles[:, 0], triangles[:, 1], triangles[:, 2]
    e1, e2 = b - a, c - a
    offset = xy - a[:, :2]
    det = e1[:, 0] * e2[:, 1] - e2[:, 0] * e1[:, 1]
    safe = np.where(np.abs(det) > 1e-10, det, 1.)
    v = (offset[:, 0] * e2[:, 1] - offset[:, 1] * e2[:, 0]) / safe
    w = (e1[:, 0] * offset[:, 1] - e1[:, 1] * offset[:, 0]) / safe
    hit = (np.abs(det) > 1e-10) & (v >= -1e-6) & (w >= -1e-6) & (v + w <= 1 + 1e-6)
    return hit, a[:, 2] + v * e1[:, 2] + w * e2[:, 2]

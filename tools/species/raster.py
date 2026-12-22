"""Triangle rasteriser shared by the texture baker and the preview renderer."""
import numpy as np


def triangle(xy, width, height):
    """Pixels whose centres a triangle covers: rows, columns and barycentric weights (n, 3)."""
    xy = np.asarray(xy, float)
    area = (xy[1, 0] - xy[0, 0]) * (xy[2, 1] - xy[0, 1]) - (xy[1, 1] - xy[0, 1]) * (xy[2, 0] - xy[0, 0])
    if abs(area) < 1e-9:
        return None
    x0, y0 = np.floor(xy.min(axis=0)).astype(int)
    x1, y1 = np.ceil(xy.max(axis=0)).astype(int)
    x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, width), min(y1, height)
    if x1 <= x0 or y1 <= y0:
        return None
    ys, xs = np.mgrid[y0:y1, x0:x1]
    px, py = xs + 0.5, ys + 0.5
    w0 = ((xy[1, 0] - px) * (xy[2, 1] - py) - (xy[1, 1] - py) * (xy[2, 0] - px)) / area
    w1 = ((xy[2, 0] - px) * (xy[0, 1] - py) - (xy[2, 1] - py) * (xy[0, 0] - px)) / area
    w2 = 1.0 - w0 - w1
    inside = (w0 >= -1e-6) & (w1 >= -1e-6) & (w2 >= -1e-6)
    if not inside.any():
        return None
    return ys[inside], xs[inside], np.stack([w0[inside], w1[inside], w2[inside]], axis=1)


def fan(count):
    """Triangles of a convex polygon, as the game splits a quad."""
    return [(0, i, i + 1) for i in range(1, count - 1)]

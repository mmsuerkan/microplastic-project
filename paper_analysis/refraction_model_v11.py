#!/usr/bin/env python3
"""
Refraction by the water-filled cylindrical column: what a side camera records.

Geometry (horizontal plane): column axis at the origin, inner radius R, water index N; a camera on the
-depth axis at distance L from the column axis looks along +depth. A particle sits at lateral position
x and depth y (y > 0 = farther from the camera). The thin plexiglass wall is neglected.

The tracking pipeline converts pixels to centimetres with the VERTICAL scale of the same recording
(the particle's own 28.5 cm fall). Vertically the cylinder has no curvature and acts as a flat slab, so a
height h at the particle subtends h / rho, with rho = d_air + s / N (air path + reduced water path).
Horizontally the ray is refracted at the curved wall. The apparent lateral coordinate that the pipeline
reports is therefore
        x_app = rho * sin(theta),
where theta is the horizontal angle at which the refracted ray reaches the camera.
On the axis this gives x_app ~ 1.29 x for R = 15 cm, L = 1.3 m, N = 1.333.

apparent(x, y)       -> x_app             (vectorised; ray found by bisection on the entry point)
build_inverse()      -> function (xa, ya, sign) -> true (x, y) from the two orthogonal cameras
"""
import numpy as np
from scipy.interpolate import RegularGridInterpolator

R, L, N = 15.0, 130.0, 1.333          # cm, cm, -


def _miss(alpha, x, y):
    """signed miss distance of the refracted ray (entering at angle alpha on the wall) from the particle"""
    px, py = R * np.sin(alpha), -R * np.cos(alpha)             # entry point; camera at (0, -L)
    ux, uy = px, py + L
    nrm = np.hypot(ux, uy)
    ux, uy = ux / nrm, uy / nrm
    nx, ny = -np.sin(alpha), np.cos(alpha)                      # inward normal
    cosi = ux * nx + uy * ny
    eta = 1.0 / N
    k = np.sqrt(np.clip(1 - eta ** 2 * (1 - cosi ** 2), 0, None))
    tx, ty = eta * ux + (k - eta * cosi) * nx, eta * uy + (k - eta * cosi) * ny
    return (x - px) * ty - (y - py) * tx, (px, py, nrm, tx, ty)


def apparent(x, y):
    x, y = np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float))
    amax = np.arccos(R / L) * 0.999
    lo, hi = np.full(x.shape, -amax), np.full(x.shape, amax)
    flo, _ = _miss(lo, x, y)
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        fm, _ = _miss(mid, x, y)
        same = np.sign(fm) == np.sign(flo)
        lo, hi = np.where(same, mid, lo), np.where(same, hi, mid)
        flo = np.where(same, fm, flo)
    a = 0.5 * (lo + hi)
    _, (px, py, d_air, tx, ty) = _miss(a, x, y)
    s = np.hypot(x - px, y - py)
    theta = np.arctan2(px, py + L)
    return (d_air + s / N) * np.sin(theta)


def local_magnification(x, y, h=0.05):
    return (apparent(x + h, y) - apparent(x - h, y)) / (2 * h)


def build_inverse(half=12.5, step=0.25):
    g = np.arange(-half, half + step / 2, step)
    X, Y = np.meshgrid(g, g, indexing='ij')
    inside = np.hypot(X, Y) < R - 0.5
    F = np.where(inside, apparent(np.where(inside, X, 0), np.where(inside, Y, 0)), np.nan)
    # fill the corners outside the column with the on-axis slope so that the interpolator stays finite
    F = np.where(np.isnan(F), 1.29 * X, F)
    f = RegularGridInterpolator((g, g), F, bounds_error=False, fill_value=None)

    def invert(xa, ya, sx=-1, sy=+1, iters=25):
        """xa: apparent lateral coordinate seen by camera MAK, whose depth coordinate is sx * y;
           ya: apparent lateral coordinate seen by camera ANG, whose depth coordinate is sy * x.
           The signs sx = -1, sy = +1 follow from the sphere recordings: the width-to-height ratio of a
           sphere in MAK falls with its ANG position (-0.020 per cm, r = -0.95, 9.1 mm spheres) and the
           ratio in ANG rises with its MAK position (+0.017 to +0.023 per cm); the model predicts 0.023."""
        xa, ya = np.asarray(xa, float), np.asarray(ya, float)
        x, y = xa / 1.29, ya / 1.29
        for _ in range(iters):
            x = x + (xa - f(np.column_stack([x, sx * y]))) / 1.3
            y = y + (ya - f(np.column_stack([y, sy * x]))) / 1.3
            x, y = np.clip(x, -half, half), np.clip(y, -half, half)
        return x, y
    return invert


if __name__ == '__main__':
    print('on-axis magnification x_app/x      :', round(float(local_magnification(0.0, 0.0)), 3))
    for yy in (-5, 0, 5):
        print(f'depth {yy:+d} cm (negative = towards the camera): m =', [round(float(local_magnification(xx, yy)), 3) for xx in (0, 3, 6)], ' at x = 0, 3, 6 cm')
    inv = build_inverse()
    xt, yt = np.array([2.0, -4.0, 5.0]), np.array([1.0, 3.0, -2.0])
    xr, yr = inv(apparent(xt, -yt), apparent(yt, xt))
    print('round-trip error (cm):', np.abs(xr - xt).max().round(4), np.abs(yr - yt).max().round(4))

"""
3D trajectory reconstruction from MAK + ANG camera pairs.

MAK camera sees the X-Z plane (pixel X = world x, pixel Y = world z).
ANG camera sees the Y-Z plane (pixel X = world y, pixel Y = world z).
Both cameras share the vertical axis (z) through their pixel-Y coordinate.

Since the two cameras may have different frame counts, trajectories are
aligned by normalised z-position (0 to 1), interpolated onto a common
grid, and the z values are averaged (Lofty method).

Usage
-----
    df = reconstruct_trajectory_3d(mak_csv, ang_csv)
    # df columns: time, x_cm, y_cm, z_cm, vx, vy, vz
"""
import sys
import os

sys.stdout.reconfigure(encoding="utf-8")

import numpy as np
import pandas as pd
from scipy.interpolate import interp1d

# Allow both direct execution and package import
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(_THIS_DIR)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from analysis_3d.calibration import PixelCalibrator

# Calibration mode (2026-12), overridable with the environment variable CAL_MODE:
#   "per_track"  : old behaviour, each track's own vertical span = 28.5 cm, cameras
#                  aligned on normalised z (reproduces the v30 manuscript numbers)
#   "fixed"      : one scale per camera setup (date, view) from scale_reference.csv;
#                  cameras aligned on absolute z inside the marked 28.5-cm window
#   "short_only" : "fixed" only for pairs where a camera's span is < SHORT_REL x the
#                  setup reference, "per_track" otherwise
CAL_MODE = os.environ.get("CAL_MODE", "per_track")
SHORT_REL = 0.9


# ------------------------------------------------------------------
# Helper: read a tracking CSV and return calibrated cm arrays
# ------------------------------------------------------------------

def _read_and_calibrate(csv_path: str, column_height_cm: float = 28.5):
    """Read a tracking CSV and convert pixels to centimeters.

    Parameters
    ----------
    csv_path : str
        Path to ``auto_tracking_results.csv`` with columns
        Frame, X, Y, dX, dY, Magnitude.
    column_height_cm : float
        Physical height of the visible calibration region (cm).

    Returns
    -------
    horiz_cm : np.ndarray
        Horizontal position in cm, *relative* to the first frame
        (starts at 0).
    z_cm : np.ndarray
        Vertical (downward) position in cm, relative to the first
        frame (starts at 0, increases as the particle falls).
    n_frames : int
        Number of data rows (frames).
    """
    df = pd.read_csv(csv_path)

    x_px = df["X"].values.astype(float)
    y_px = df["Y"].values.astype(float)

    # Vertical pixel range for calibration
    vertical_pixels = y_px.max() - y_px.min()

    cal = PixelCalibrator(column_height_cm=column_height_cm)
    cal.calibrate_from_vertical_pixels(vertical_pixels)

    # Convert every point; use first Y pixel as ref so z starts at 0
    ref_y = y_px[0]
    horiz_cm = np.empty(len(x_px))
    z_cm = np.empty(len(x_px))
    for i in range(len(x_px)):
        h, z = cal.pixel_to_cm(x_px[i], y_px[i], ref_y=ref_y)
        horiz_cm[i] = h
        z_cm[i] = z

    # Make horizontal relative to start (subtract initial)
    horiz_cm = horiz_cm - horiz_cm[0]

    return horiz_cm, z_cm, len(df)


# ------------------------------------------------------------------
# Main reconstruction function
# ------------------------------------------------------------------

def _setup_of(csv_path: str):
    """(date, view) from .../success/<date>/<view>/<repeat>/<category>/<code>/auto_tracking_results.csv"""
    parts = os.path.normpath(csv_path).split(os.sep)
    i = len(parts) - 1 - parts[::-1].index("success")
    return parts[i + 1], parts[i + 2]


def _fixed_track(csv_path, ref):
    df = pd.read_csv(csv_path)
    x_px = df["X"].values.astype(float)
    y_px = df["Y"].values.astype(float)
    k = ref["cm_per_px"]
    z_abs = (y_px - ref["y_top_px"]) * k          # cm below the upper mark
    h = (x_px - x_px[0]) * k
    return h, z_abs, np.arange(len(df), dtype=float), float(y_px.max() - y_px.min())


def _interp_on_z(z, values):
    """Interpolator values(z) after dropping non-increasing z samples (tracking jitter)."""
    keep = z > np.maximum.accumulate(np.r_[-np.inf, z[:-1]])
    zc, vc = z[keep], values[keep]
    if len(zc) < 2:
        raise ValueError("Not enough monotonic z points for interpolation")
    return interp1d(zc, vc, kind="linear", bounds_error=False, fill_value=np.nan)


def _reconstruct_fixed(mak, ang, column_height_cm, fps, n_grid):
    """Fixed-scale reconstruction: absolute z, overlap of both cameras inside [0, column_height_cm]."""
    x_m, z_m, f_m, _ = mak
    y_a, z_a, f_a, _ = ang
    z0 = max(0.0, z_m[0], z_a[0])          # first samples are always kept by _interp_on_z
    z1 = min(column_height_cm, np.nanmax(z_m), np.nanmax(z_a))
    if z1 - z0 < 1.0:
        raise ValueError(f"camera overlap inside the marked window too small ({z1 - z0:.2f} cm)")
    ix, ifm = _interp_on_z(z_m, x_m), _interp_on_z(z_m, f_m)
    iy, ifa = _interp_on_z(z_a, y_a), _interp_on_z(z_a, f_a)
    if n_grid is None:
        n_grid = int(round(((ifm(z1) - ifm(z0)) + (ifa(z1) - ifa(z0))) / 2)) + 1
        n_grid = max(n_grid, 10)
    z = np.linspace(z0, z1, n_grid)
    x, y, fm, fa = ix(z), iy(z), ifm(z), ifa(z)
    time = ((fm - fm[0]) + (fa - fa[0])) / 2.0 / fps
    good = np.isfinite(x) & np.isfinite(y) & np.isfinite(time)
    good &= np.r_[True, np.diff(time) > 0]
    z, x, y, time = z[good], x[good], y[good], time[good]
    x, y, z = x - x[0], y - y[0], z - z[0]
    return pd.DataFrame({"time": time, "x_cm": x, "y_cm": y, "z_cm": z,
                         "vx": np.gradient(x, time), "vy": np.gradient(y, time), "vz": np.gradient(z, time)})


def reconstruct_trajectory_3d(
    mak_csv_path: str,
    ang_csv_path: str,
    column_height_cm: float = 28.5,
    fps: int = 50,
    n_grid: int | None = None,
    mode: str | None = None,
) -> pd.DataFrame:
    """Reconstruct a 3D trajectory from MAK and ANG tracking CSVs.

    Parameters
    ----------
    mak_csv_path : str
        Path to the MAK camera tracking CSV.
    ang_csv_path : str
        Path to the ANG camera tracking CSV.
    column_height_cm : float
        Calibration column height in cm (default 28.5).
    fps : int
        Camera frame rate (default 50).
    n_grid : int or None
        Number of points in the common z grid.  If *None*, the average
        frame count of the two cameras is used.

    Returns
    -------
    pd.DataFrame
        Columns: ``time``, ``x_cm``, ``y_cm``, ``z_cm``,
        ``vx``, ``vy``, ``vz``.
        ``z_cm`` starts at 0 and increases downward.
        ``x_cm`` and ``y_cm`` are relative to the starting position.
    """
    mode = mode or CAL_MODE
    if mode in ("fixed", "short_only"):
        from analysis_3d.scale_reference import load_reference
        ref = load_reference()
        mak = _fixed_track(mak_csv_path, ref[_setup_of(mak_csv_path)])
        ang = _fixed_track(ang_csv_path, ref[_setup_of(ang_csv_path)])
        short = (mak[3] < SHORT_REL * ref[_setup_of(mak_csv_path)]["span_ref_px"]
                 or ang[3] < SHORT_REL * ref[_setup_of(ang_csv_path)]["span_ref_px"])
        if mode == "fixed" or short:
            return _reconstruct_fixed(mak, ang, column_height_cm, fps, n_grid)
    elif mode != "per_track":
        raise ValueError(f"unknown calibration mode {mode!r}")

    # 1. Read & calibrate each camera independently
    x_mak, z_mak, n_mak = _read_and_calibrate(mak_csv_path, column_height_cm)
    y_ang, z_ang, n_ang = _read_and_calibrate(ang_csv_path, column_height_cm)

    # 2. Normalise z to [0, 1] for alignment.
    #    Both cameras observe the same vertical settling event, so
    #    normalised z serves as a common "progress" variable that is
    #    independent of each camera's frame count.
    z_mak_norm = z_mak / z_mak[-1] if z_mak[-1] != 0 else z_mak
    z_ang_norm = z_ang / z_ang[-1] if z_ang[-1] != 0 else z_ang

    # 3. Build interpolators parameterised by normalised z.
    #    z_norm must be strictly increasing for interp1d; tracking jitter
    #    can cause tiny reversals so we enforce monotonicity.
    def _monotonic_interp(z_norm, values):
        """Return interp1d after enforcing strict monotonicity in z_norm."""
        mask = np.ones(len(z_norm), dtype=bool)
        for i in range(1, len(z_norm)):
            if z_norm[i] <= z_norm[i - 1]:
                mask[i] = False
        z_clean = z_norm[mask]
        v_clean = values[mask]
        if len(z_clean) < 2:
            raise ValueError("Not enough monotonic z points for interpolation")
        return interp1d(z_clean, v_clean, kind="linear", fill_value="extrapolate")

    # MAK gives x(z_norm), z_mak(z_norm), and frame_index_mak(z_norm)
    mak_frames = np.arange(n_mak, dtype=float)
    interp_x = _monotonic_interp(z_mak_norm, x_mak)
    interp_z_mak = _monotonic_interp(z_mak_norm, z_mak)
    interp_frame_mak = _monotonic_interp(z_mak_norm, mak_frames)

    # ANG gives y(z_norm), z_ang(z_norm), and frame_index_ang(z_norm)
    ang_frames = np.arange(n_ang, dtype=float)
    interp_y = _monotonic_interp(z_ang_norm, y_ang)
    interp_z_ang = _monotonic_interp(z_ang_norm, z_ang)
    interp_frame_ang = _monotonic_interp(z_ang_norm, ang_frames)

    # 4. Common normalised-z grid
    if n_grid is None:
        n_grid = int(round((n_mak + n_ang) / 2))
    z_common = np.linspace(0, 1, n_grid)

    # 5. Interpolate all quantities onto the common grid
    x_cm = interp_x(z_common)
    y_cm = interp_y(z_common)
    z_from_mak = interp_z_mak(z_common)
    z_from_ang = interp_z_ang(z_common)

    # 6. Average z from both cameras (Lofty method)
    z_cm = (z_from_mak + z_from_ang) / 2.0

    # 7. Estimate time from FPS and average frame count.
    #    Each grid point corresponds to a specific "progress" through the
    #    settling event.  We map that progress back to physical time by
    #    averaging the frame-index from both cameras and dividing by FPS.
    frame_mak = interp_frame_mak(z_common)
    frame_ang = interp_frame_ang(z_common)
    avg_frame = (frame_mak + frame_ang) / 2.0
    time = avg_frame / fps

    # 8. Calculate velocities using np.gradient (cm/s)
    vx = np.gradient(x_cm, time)
    vy = np.gradient(y_cm, time)
    vz = np.gradient(z_cm, time)

    # 9. Build output DataFrame
    result = pd.DataFrame({
        "time": time,
        "x_cm": x_cm,
        "y_cm": y_cm,
        "z_cm": z_cm,
        "vx": vx,
        "vy": vy,
        "vz": vz,
    })

    return result


# ------------------------------------------------------------------
# CLI demo
# ------------------------------------------------------------------

if __name__ == "__main__":
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    mak_csv = os.path.join(
        project_root,
        "processed_results", "success", "01.11.23", "MAK", "SECOND",
        "BSP", "BSP-1", "auto_tracking_results.csv",
    )
    ang_csv = os.path.join(
        project_root,
        "processed_results", "success", "01.11.23", "ANG", "SECOND",
        "BSP", "BSP-1", "auto_tracking_results.csv",
    )

    df = reconstruct_trajectory_3d(mak_csv, ang_csv)
    print(f"Satir sayisi: {len(df)}")
    print(f"Sutunlar: {list(df.columns)}")
    print(f"\nIlk 5 satir:")
    print(df.head().to_string(index=False))
    print(f"\nSon 5 satir:")
    print(df.tail().to_string(index=False))
    print(f"\nz_cm aralik: {df['z_cm'].min():.2f} - {df['z_cm'].max():.2f} cm")
    print(f"vz ortalama: {df['vz'].mean():.2f} cm/s")
    print(f"vz aralik: {df['vz'].min():.2f} - {df['vz'].max():.2f} cm/s")

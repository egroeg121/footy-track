"""Ball height from one PTZ camera: a ballistic-flight fit through the camera rays.

A broadcast camera that pans / tilts / zooms about a fixed centre ``C`` (:mod:`footy_track.calibration.ptz`) gives, for
every ball detection, a **ray** from ``C`` through the ball. The homography only intersects that ray with the ground
plane (``z = 0``), which is right for a ball on the grass and wrong, by metres, for a ball in the air (the ray hits the
ground *behind* the ball as seen from the camera). One ray cannot give the height: every point of the ray is a valid
(x, y, z).

What does pin it is physics. Between kicks and bounces the ball flies on a parabola, with a constant horizontal
velocity and the known gravity ``g`` in the vertical (drag and spin are ignored), so six numbers (position and velocity
at one instant) describe a whole flight, and every frame contributes two measurements (the pixel of the ball). The
camera centre does not move, so there is no parallax: the height is recovered from the *curvature* of the image track
(gravity sets the scale), which is why it is only as good as the flight is long and curved, and why this module is
conservative about saying "airborne".

For every window of consecutive ball frames it fits two models and keeps the simpler one unless the data demand more:

* ``ground``: the ball rolls on the grass (``z`` fixed at the ball radius, constant horizontal acceleration);
* ``flight``: the parabola above.

Per frame the result is one of three states (:data:`GROUND`, :data:`AIRBORNE`, :data:`UNRESOLVED`):

``airborne``
    the flight model explains the pixels clearly better than the ground model, is physically valid (the ball stays
    above the ground) and its height uncertainty is at most ``MAX_Z_SIGMA_M``. ``z_m`` / ``z_sigma_m`` are set.
``ground``
    a ball on the ground explains the pixels about as well as anything: height is the ball radius, but this does not
    *prove* the ball is on the ground, only that nothing in the pixels says otherwise.
``unresolved``
    too few frames, a bad fit (a kick or bounce inside the window, a wrong detection), no camera, or the flight
    height is too uncertain. **No height is reported**: ``z_m`` is ``None``, never a made-up number.

The pixel uncertainty comes from the residual scatter (at least ``MIN_SIGMA_PX``), the height uncertainty from the
Gauss-Newton covariance of the flight fit. Both are approximations (linearised, Gaussian), and the camera model itself
is only as good as the calibration, so treat ``z_sigma_m`` as a lower bound.
"""

from __future__ import annotations

import contextlib
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import least_squares

from footy_track.calibration import ptz

G = 9.81  # m/s^2
BALL_RADIUS_M = 0.11
GROUND, AIRBORNE, UNRESOLVED = "ground", "airborne", "unresolved"

MIN_WINDOW = 10  # frames in a window we are willing to call anything but unresolved
MAX_WINDOW_S = (
    2.8  # a longer flight is split (drag / spin make a long one a bad parabola)
)
MIN_SIGMA_PX = 2.0  # canonical px (1920 wide): detection noise floor
FIT_TOL_PX = 6.0  # a window whose rms residual (canonical px) exceeds this is not one ballistic flight
MAX_Z_SIGMA_M = (
    1.5  # an airborne height uncertain by more than this is reported as unresolved
)
MIN_DELTA_CHI2 = 25.0  # flight must beat ground by this much (chi-square, 2 extra parameters) to be believed
MIN_Z_FLOOR_M = (
    -0.25
)  # the flight may not dip below the grass by more than this anywhere in the window
MAX_Z_M = 45.0
MAX_SPEED_MS = 45.0  # nothing in football is kicked faster than ~40 m/s


def camera_of(state, rig_vec) -> ptz.Camera:
    """``ptz.Camera`` from a solved ``(pan, tilt, logf)`` and the rig vector ``(Cx, Cy, Cz, roll, k1)``."""
    return ptz.Camera(
        float(state[0]),
        float(state[1]),
        float(state[2]),
        float(rig_vec[3]),
        np.asarray(rig_vec[:3], float),
        float(rig_vec[4]),
    )


def project_points(cam: ptz.Camera, P: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """World points ``(N, 3)`` (metres, ``z`` up) -> observed normalised image coordinates ``(N, 2)`` and validity."""
    Xc = (np.atleast_2d(P) - cam.C) @ cam.R.T
    z = Xc[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        uv = cam.f * Xc[:, :2] / z[:, None] + ptz.CENTRE
    uv = ptz.distort_px(uv, cam.k1)
    return uv / ptz.CANON, (z > 1e-6) & np.all(np.isfinite(uv), axis=1)


def ray_to_plane(cam: ptz.Camera, uv_norm, z: float) -> tuple[np.ndarray, np.ndarray]:
    """Where the ray through observed normalised pixel(s) meets the horizontal plane at height ``z`` -> ``(x, y)``
    ``(N, 2)`` and a validity mask (the plane is hit ahead of the camera)."""
    uv = ptz.undistort_px(np.atleast_2d(uv_norm) * ptz.CANON, cam.k1)
    d = (
        np.column_stack([(uv - ptz.CENTRE) / cam.f, np.ones(len(uv))]) @ cam.R
    )  # R^T d: world direction
    dz = d[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        lam = (z - cam.C[2]) / dz
    ok = np.isfinite(lam) & (lam > 0) & (np.abs(dz) > 1e-9)
    return cam.C[:2] + lam[:, None] * d[:, :2], ok


class _Batch:
    """Per-frame cameras as arrays, so a window projects in one vectorised call. ``k1`` is taken from the first camera
    (one rig, one lens)."""

    def __init__(self, cams: list[ptz.Camera]):
        self.R = np.stack([c.R for c in cams])
        self.C = np.stack([np.asarray(c.C, float) for c in cams])
        self.f = np.array([c.f for c in cams])
        self.k1 = cams[0].k1

    def project(self, P: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """World points ``(N, 3)``, one per camera -> observed canonical px ``(N, 2)`` and validity."""
        Xc = np.einsum("nij,nj->ni", self.R, P - self.C)
        z = Xc[:, 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            uv = self.f[:, None] * Xc[:, :2] / z[:, None] + ptz.CENTRE
        uv = ptz.distort_px(uv, self.k1)
        return uv, (z > 1e-6) & np.all(np.isfinite(uv), axis=1)

    def plane(self, uv_norm: np.ndarray, z: float) -> tuple[np.ndarray, np.ndarray]:
        """Per-frame ray through ``uv_norm[k]`` meets the plane at height ``z`` -> ``(x, y)`` and validity."""
        uv = ptz.undistort_px(np.asarray(uv_norm, float) * ptz.CANON, self.k1)
        d = np.einsum(
            "nij,ni->nj",
            self.R,
            np.column_stack([(uv - ptz.CENTRE) / self.f[:, None], np.ones(len(uv))]),
        )
        with np.errstate(divide="ignore", invalid="ignore"):
            lam = (z - self.C[:, 2]) / d[:, 2]
        ok = np.isfinite(lam) & (lam > 0) & (np.abs(d[:, 2]) > 1e-9)
        return self.C[:, :2] + lam[:, None] * d[:, :2], ok


def _traj(theta: np.ndarray, tau: np.ndarray, flight: bool) -> np.ndarray:
    """Positions ``(N, 3)`` at times ``tau`` (s from the window centre). ``flight``: theta = (x, y, z, vx, vy, vz) and
    gravity; ground: theta = (x, y, vx, vy, ax, ay) at ``z = BALL_RADIUS_M`` (constant horizontal acceleration: a rolling
    ball slows down, and a pass is not exactly constant velocity). Both models have six parameters."""
    if flight:
        x, y, z, vx, vy, vz = theta
        return np.column_stack(
            [x + vx * tau, y + vy * tau, z + vz * tau - 0.5 * G * tau**2]
        )
    x, y, vx, vy, ax, ay = theta
    return np.column_stack(
        [
            x + vx * tau + 0.5 * ax * tau**2,
            y + vy * tau + 0.5 * ay * tau**2,
            np.full_like(tau, BALL_RADIUS_M),
        ]
    )


BELOW_GROUND_PX_PER_M = 80.0  # penalty (px) per metre the flight dips below the grass: keeps the fit physical


@dataclass
class FlightFit:
    theta: np.ndarray
    flight: bool
    rss: float  # sum of squared pixel residuals (canonical px^2), without the physical penalty
    rms_px: float
    n: int
    cov: (
        np.ndarray | None
    )  # parameter covariance (px noise scaled), None when the Jacobian is singular
    ok: bool
    z_min: float = float("nan")


def _fit(
    cams: _Batch, uv_px, tau, flight: bool, start: np.ndarray, sigma_px: float
) -> FlightFit | None:
    """Robust (soft-L1) fit of one model to the pixels. ``uv_px``: observed canonical px ``(N, 2)``. The flight model
    carries a penalty for going below the ground, so a free-depth fit cannot "explain" noise with an absurd trajectory."""

    def img(th):
        uv, ok = cams.project(_traj(th, tau, flight))
        return np.where(ok[:, None], uv - uv_px, 1e4).ravel()

    def resid(th):
        r = img(th)
        if not flight:
            return r
        below = np.maximum(0.0, -(_traj(th, tau, True)[:, 2] - 0.0))
        return np.concatenate([r, BELOW_GROUND_PX_PER_M * below])

    try:
        sol = least_squares(
            resid,
            start,
            loss="soft_l1",
            f_scale=2.5 * sigma_px,
            max_nfev=80,
            x_scale="jac",
        )
    except (ValueError, np.linalg.LinAlgError):
        return None
    r = img(sol.x)
    rss = float(r @ r)
    n = len(tau)
    J = sol.jac
    cov = None
    with contextlib.suppress(np.linalg.LinAlgError):
        cov = np.linalg.inv(J.T @ J) * sigma_px**2
    P = _traj(sol.x, tau, flight)
    return FlightFit(
        sol.x,
        flight,
        rss,
        float(np.sqrt(rss / max(2 * n, 1))),
        n,
        cov,
        bool(sol.success),
        float(P[:, 2].min()),
    )


def _starts(cams: _Batch, uv_norm, tau):
    """Starting guesses: the ground-plane track for the ground model; flight guesses at several heights, each from the
    ray track at that height (a bad start can land in the wrong depth basin, hence several)."""
    gxy, ok = cams.plane(uv_norm, BALL_RADIUS_M)
    if not ok.all():
        return None, []
    A = np.column_stack([np.ones_like(tau), tau])
    cx, *_ = np.linalg.lstsq(A, gxy[:, 0], rcond=None)
    cy, *_ = np.linalg.lstsq(A, gxy[:, 1], rcond=None)
    ground = np.array([cx[0], cy[0], cx[1], cy[1], 0.0, 0.0])
    flights = []
    for z0 in (0.5, 2.0, 5.0, 9.0):
        xy, okz = cams.plane(uv_norm, z0)
        if not okz.all():
            continue
        px, *_ = np.linalg.lstsq(A, xy[:, 0], rcond=None)
        py, *_ = np.linalg.lstsq(A, xy[:, 1], rcond=None)
        flights.append(np.array([px[0], py[0], z0, px[1], py[1], 1.0]))
    return ground, flights


def ray_to_plane_multi(cams, uv_norm, z: float):
    """Per-frame cameras: :func:`ray_to_plane` for one pixel per camera."""
    return (cams if isinstance(cams, _Batch) else _Batch(cams)).plane(
        np.asarray(uv_norm, float), z
    )


@dataclass
class WindowResult:
    state: str
    reason: str
    z_m: np.ndarray  # (N,) height per frame, NaN when unresolved
    z_sigma_m: np.ndarray
    xy_m: np.ndarray  # (N, 2) position at the estimated height (ground plane for ``ground`` / ``unresolved``: h = 0)
    rms_px: float
    delta_chi2: float | None
    speed_ms: float | None = None
    detail: dict = field(default_factory=dict)
    broken: bool = False  # neither model fits: a kick, a bounce or a wrong detection is inside this window


def _unresolved(
    n, reason, rms=float("nan"), d=None, xy=None, broken=False
) -> WindowResult:
    return WindowResult(
        UNRESOLVED,
        reason,
        np.full(n, np.nan),
        np.full(n, np.nan),
        np.full((n, 2), np.nan) if xy is None else xy,
        rms,
        d,
        broken=broken,
    )


def analyse_window(  # noqa: PLR0911
    cams: list[ptz.Camera], uv_norm: np.ndarray, t_s: np.ndarray
) -> WindowResult:
    """Ground-vs-flight analysis of one window of consecutive ball detections.

    ``cams``: the camera of each frame, ``uv_norm`` ``(N, 2)``: ball centre (observed normalised image coordinates),
    ``t_s``: times in seconds.
    """
    n = len(t_s)
    cams = _Batch(cams)
    gxy0, okg = ray_to_plane_multi(
        cams, uv_norm, 0.0
    )  # the homography answer, always available as a fallback
    xy_ground_plane = np.where(okg[:, None], gxy0, np.nan)
    if n < MIN_WINDOW:
        return _unresolved(
            n, f"only {n} consecutive ball frames (< {MIN_WINDOW})", xy=xy_ground_plane
        )
    tau = np.asarray(t_s, float) - float(np.mean(t_s))
    uv_px = np.asarray(uv_norm, float) * ptz.CANON
    ground0, flights0 = _starts(cams, np.asarray(uv_norm, float), tau)
    if ground0 is None:
        return _unresolved(n, "ball ray misses the ground", xy=xy_ground_plane)
    fg = _fit(cams, uv_px, tau, False, ground0, MIN_SIGMA_PX)
    if fg is None:
        return _unresolved(n, "ground fit failed", xy=xy_ground_plane)
    best: FlightFit | None = None
    for s0 in flights0:
        f = _fit(cams, uv_px, tau, True, s0, MIN_SIGMA_PX)
        if f is not None and (best is None or f.rss < best.rss):
            best = f
    # the pixel noise is what the better model leaves behind (never below the detection floor)
    sigma = max(MIN_SIGMA_PX, min(fg.rms_px, best.rms_px) if best else fg.rms_px)
    detail = {
        "rms_ground_px": round(fg.rms_px, 2),
        "rms_flight_px": None if best is None else round(best.rms_px, 2),
    }
    d = None if best is None else float((fg.rss - best.rss) / sigma**2)
    # ground explains it: stop here, nothing demands a flight
    if fg.rms_px <= FIT_TOL_PX and (best is None or d < MIN_DELTA_CHI2):
        xy, _ = ray_to_plane_multi(cams, uv_norm, BALL_RADIUS_M)
        sp = float(np.hypot(fg.theta[2], fg.theta[3]))
        return WindowResult(
            GROUND,
            "a ball on the ground explains the pixels; flight not required",
            np.full(n, BALL_RADIUS_M),
            np.full(n, np.nan),
            xy,
            fg.rms_px,
            d,
            sp,
            detail,
        )
    if best is None or best.rms_px > FIT_TOL_PX:
        return _unresolved(
            n,
            "neither a ground roll nor one flight fits (kick, bounce or a wrong detection inside)",
            min(fg.rms_px, best.rms_px if best else 1e9),
            d,
            xy_ground_plane,
            broken=True,
        )
    if best.z_min < MIN_Z_FLOOR_M or best.theta[2] > MAX_Z_M:
        return _unresolved(
            n,
            f"flight fit goes below the ground ({best.z_min:.1f} m): not a valid flight",
            best.rms_px,
            d,
            xy_ground_plane,
        )
    speed = float(np.linalg.norm(best.theta[3:6]))
    if speed > MAX_SPEED_MS:
        return _unresolved(
            n,
            f"flight fit needs {speed:.0f} m/s: not physical",
            best.rms_px,
            d,
            xy_ground_plane,
        )
    if best.cov is None:
        return _unresolved(
            n,
            "flight height is unconstrained (singular fit)",
            best.rms_px,
            d,
            xy_ground_plane,
        )
    sigma_f = max(MIN_SIGMA_PX, best.rms_px)
    cov = best.cov * (sigma_f / MIN_SIGMA_PX) ** 2
    P = _traj(best.theta, tau, True)
    # d z(t) / d theta = [0, 0, 1, 0, 0, tau]  (z = z0 + vz tau - g tau^2 / 2)
    Gz = np.column_stack(
        [np.zeros(n), np.zeros(n), np.ones(n), np.zeros(n), np.zeros(n), tau]
    )
    zs = np.sqrt(np.maximum(np.einsum("ij,jk,ik->i", Gz, cov, Gz), 0.0))
    detail["flight_theta"] = [float(x) for x in best.theta]
    if float(np.median(zs)) > MAX_Z_SIGMA_M:
        return WindowResult(
            UNRESOLVED,
            f"flight preferred but the height is uncertain (median sigma {np.median(zs):.1f} m)",
            np.full(n, np.nan),
            zs,
            xy_ground_plane,
            best.rms_px,
            d,
            speed,
            detail,
        )
    return WindowResult(
        AIRBORNE,
        "flight clearly beats a ground roll; physically valid",
        P[:, 2],
        zs,
        P[:, :2],
        best.rms_px,
        d,
        speed,
        detail,
    )


@dataclass
class BallSample:
    """One frame of the ball track as the height estimator wants it."""

    frame: int
    t_s: float
    uv: tuple[float, float] | None  # observed normalised centre, None = no ball
    cam: ptz.Camera | None  # None = no usable calibration on this frame
    detected: bool = (
        True  # False for an interpolated point (still used, never trusted alone)
    )


@dataclass
class FrameHeight:
    frame: int
    state: str
    reason: str
    z_m: float | None
    z_sigma_m: float | None
    x_m: (
        float | None
    )  # position at the estimated height (the shadow point); h = 0 plane when unresolved
    y_m: float | None
    window: int | None  # index of the window this frame belongs to
    rms_px: float | None = None


def estimate_track(
    samples: list[BallSample],
    *,
    max_gap: int = 2,
    step: int = 1,
    min_window: int = MIN_WINDOW,
    fps: float = 25.0,
) -> list[FrameHeight]:
    """Height state of every frame of a ball track.

    The usable frames (a ball and a camera) form runs separated by gaps longer than ``max_gap`` frames (``step`` is the
    spacing of consecutive frames, the stride; ``fps`` the frame rate of the samples). Each run is
    cut greedily into windows: a window grows while one ballistic flight (or a ground roll) still explains its pixels
    and is closed at the first frame that breaks it (a kick or bounce) or at ``MAX_WINDOW_S``. Windows shorter than
    ``min_window`` are ``unresolved``.
    """
    out: dict[int, FrameHeight] = {}
    usable = [s for s in samples if s.uv is not None and s.cam is not None]
    for s in samples:
        reason = "no ball" if s.uv is None else "no calibration on this frame"
        out[s.frame] = FrameHeight(
            s.frame, UNRESOLVED, reason, None, None, None, None, None
        )
    runs: list[list[BallSample]] = []
    for s in usable:
        if runs and s.frame - runs[-1][-1].frame <= max_gap + step:
            runs[-1].append(s)
        else:
            runs.append([s])
    max_len = int(MAX_WINDOW_S * fps)
    widx = 0
    for run in runs:
        i = 0
        while i < len(run):
            j = min(i + min_window, len(run))
            best_j = None
            while j <= min(i + max_len, len(run)):
                win = run[i:j]
                r = analyse_window(
                    [s.cam for s in win],
                    np.array([s.uv for s in win]),
                    np.array([s.t_s for s in win]),
                )
                if r.broken:
                    break
                best_j = j
                if j == len(run) or j - i >= max_len:
                    break
                j = min(j + 3, len(run))
            if (
                best_j is None
            ):  # even the shortest window breaks: skip one frame and try again
                win = run[i : i + 1]
                _fill(
                    out,
                    win,
                    analyse_window(
                        [s.cam for s in run[i : i + 1]],
                        np.array([run[i].uv]),
                        np.array([run[i].t_s]),
                    ),
                    widx,
                )
                i += 1
                widx += 1
                continue
            win = run[i:best_j]
            r = analyse_window(
                [s.cam for s in win],
                np.array([s.uv for s in win]),
                np.array([s.t_s for s in win]),
            )
            _fill(out, win, r, widx)
            widx += 1
            i = best_j
    return [out[s.frame] for s in samples]


def _fill(
    out: dict[int, FrameHeight], win: list[BallSample], r: WindowResult, widx: int
) -> None:
    for k, s in enumerate(win):
        z = None if np.isnan(r.z_m[k]) else float(r.z_m[k])
        zs = None if np.isnan(r.z_sigma_m[k]) else float(r.z_sigma_m[k])
        xy = r.xy_m[k]
        out[s.frame] = FrameHeight(
            s.frame,
            r.state,
            r.reason,
            z,
            zs,
            None if np.isnan(xy[0]) else float(xy[0]),
            None if np.isnan(xy[1]) else float(xy[1]),
            widx,
            None if np.isnan(r.rms_px) else float(r.rms_px),
        )

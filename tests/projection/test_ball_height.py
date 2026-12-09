"""Ball height from a PTZ camera: synthetic flights through known cameras (no video, no solver)."""

from __future__ import annotations

import numpy as np
import pytest

from footy_track.calibration import ptz
from footy_track.projection import ball_height as bh

C = np.array([0.1, -66.5, 15.7])  # an Emirates-like gantry camera
K1 = 0.0147


def _cams_following(P: np.ndarray, f: float = 3500.0) -> list[ptz.Camera]:
    """A camera that pans / tilts to keep looking at the ground point under the ball (as the broadcast operator does)."""
    out = []
    for p in P:
        dx, dy = p[0] - C[0], p[1] - C[1]
        out.append(
            ptz.Camera(
                np.arctan2(dy, dx),
                np.arctan2(C[2], np.hypot(dx, dy)),
                np.log(f),
                0.0,
                C,
                K1,
            )
        )
    return out


def _flight(v0, p0, dur, *, fps=25, noise_px=2.0, ground=False, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(0, dur, 1 / fps)
    z = (
        np.full_like(t, bh.BALL_RADIUS_M)
        if ground
        else p0[2] + v0[2] * t - 0.5 * bh.G * t**2
    )
    P = np.column_stack([p0[0] + v0[0] * t, p0[1] + v0[1] * t, z])
    cams = _cams_following(P)
    uv = np.array(
        [bh.project_points(c, P[k : k + 1])[0][0] for k, c in enumerate(cams)]
    )
    return t, P, cams, uv + rng.normal(0, noise_px / ptz.CANON_W, uv.shape)


def test_projection_roundtrip_matches_homography_on_the_ground():
    """Camera -> image -> ray at z=0 returns the pitch point; the same pixels at z>0 land farther from the camera."""
    P = np.array([[10.0, 5.0, 0.0], [-30.0, -20.0, 0.0], [40.0, 30.0, 0.0]])
    cam = ptz.Camera(np.radians(90), np.radians(14), np.log(3200.0), 0.0, C, K1)
    uv, ok = bh.project_points(cam, P)
    assert ok.all()
    xy, ok2 = bh.ray_to_plane(cam, uv, 0.0)
    assert ok2.all()
    assert np.abs(xy - P[:, :2]).max() < 1e-6
    # same answer as the camera's own homography path
    xy_h, _ = cam.image_to_pitch(uv)
    assert np.abs(xy_h - xy).max() < 1e-6
    # a ball at 5 m, seen at the same pixels, is *closer* to the camera than the ground intersection
    P5 = P.copy()
    P5[:, 2] = 5.0
    uv5, _ = bh.project_points(cam, P5)
    xy5, _ = bh.ray_to_plane(cam, uv5, 0.0)
    assert (
        np.linalg.norm(xy5 - C[:2], axis=1) > np.linalg.norm(P5[:, :2] - C[:2], axis=1)
    ).all()


def test_lob_height_is_recovered():
    t, P, cams, uv = _flight((12, 5, 13), (-20, 0, 0.11), 2.6)
    r = bh.analyse_window(cams, uv, t)
    assert r.state == bh.AIRBORNE
    assert np.abs(r.z_m - P[:, 2]).max() < 0.3
    assert np.abs(r.xy_m - P[:, :2]).max() < 1.0
    assert np.median(r.z_sigma_m) < 0.5  # and it knows it is that sure


def test_low_kick_is_recovered_with_a_larger_uncertainty():
    t, P, cams, uv = _flight((18, 6, 7), (-10, 0, 0.11), 1.4)
    r = bh.analyse_window(cams, uv, t)
    assert r.state == bh.AIRBORNE
    assert np.abs(r.z_m - P[:, 2]).max() < 1.0
    assert np.median(r.z_sigma_m) < bh.MAX_Z_SIGMA_M


def test_rolling_ball_is_ground_not_a_made_up_flight():
    t, P, cams, uv = _flight((8, 3, 0), (-10, 0, 0.11), 2.0, ground=True)
    r = bh.analyse_window(cams, uv, t)
    assert r.state == bh.GROUND
    assert np.allclose(r.z_m, bh.BALL_RADIUS_M)
    assert np.abs(r.xy_m - P[:, :2]).max() < 0.5


def test_too_short_a_window_gives_no_height():
    t, P, cams, uv = _flight((12, 5, 13), (-20, 0, 0.11), 2.6)
    r = bh.analyse_window(cams[:6], uv[:6], t[:6])
    assert r.state == bh.UNRESOLVED
    assert np.isnan(r.z_m).all()  # never a made-up number
    assert np.isfinite(r.xy_m).all()  # the ground-plane position is still there


def test_estimate_track_splits_at_a_kick_and_flags_no_camera():
    fps = 25.0
    t1, P1, c1, uv1 = _flight(
        (8, 3, 0), (-10, 0, 0.11), 1.2, ground=True, seed=1
    )  # rolling
    # then a lob from where it rolled to
    start = P1[-1].copy()
    t2, P2, c2, uv2 = _flight((10, 4, 12), (start[0], start[1], 0.11), 2.4, seed=2)
    t2 = t2 + t1[-1] + 1 / fps
    samples = [
        bh.BallSample(k, tk, tuple(u), c, True)
        for k, (tk, u, c) in enumerate(zip(t1, uv1, c1, strict=True))
    ]
    n1 = len(samples)
    samples += [
        bh.BallSample(n1 + k, tk, tuple(u), c, True)
        for k, (tk, u, c) in enumerate(zip(t2, uv2, c2, strict=True))
    ]
    # a frame with no camera in the middle of the lob
    mid = n1 + 30
    samples[mid] = bh.BallSample(
        samples[mid].frame, samples[mid].t_s, samples[mid].uv, None, True
    )
    res = bh.estimate_track(samples, fps=fps)
    assert res[5].state == bh.GROUND
    assert res[mid].state == bh.UNRESOLVED and "no calibration" in res[mid].reason
    flight = [r for r in res[n1 + 5 :] if r.state == bh.AIRBORNE]
    assert len(flight) > 20  # the lob is found
    errs = [abs(r.z_m - P2[r.frame - n1, 2]) for r in flight]
    assert max(errs) < 1.0


def test_no_ball_frames_are_unresolved():
    s = [bh.BallSample(i, i / 25, None, None, True) for i in range(5)]
    res = bh.estimate_track(s)
    assert all(r.state == bh.UNRESOLVED and r.z_m is None for r in res)


@pytest.mark.parametrize("noise", [8.0])
def test_noisy_detections_do_not_become_confident_heights(noise):
    """Heavy pixel noise on a straight roll must not invent an airborne state."""
    t, P, cams, uv = _flight(
        (8, 3, 0), (-10, 0, 0.11), 2.0, ground=True, noise_px=noise, seed=3
    )
    r = bh.analyse_window(cams, uv, t)
    assert r.state != bh.AIRBORNE

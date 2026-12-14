"""Checks against known truth. Run: python -m pytest -q"""
import numpy as np
import pytest

from fmcw import RadarConfig, Target, simulate_cube, range_doppler, cfar_2d, to_points
from fmcw import cluster_points, Tracker

CFG = RadarConfig()


def detect(targets, seed=0):
    rd = range_doppler(simulate_cube(CFG, targets, seed))
    det = cfar_2d(np.sum(np.abs(rd) ** 2, axis=0))
    return to_points(rd, det, CFG)


def test_derived_quantities():
    assert CFG.range_res == pytest.approx(299792458 / (2 * 30e12 * 256 / 10e6))
    assert CFG.max_vel == pytest.approx(CFG.wavelength / (4 * 2 * 60e-6))


@pytest.mark.parametrize("R,v,az", [(12.0, -4.0, 0.0), (30.0, 6.0, 20.0), (45.0, 0.0, -25.0)])
def test_single_target_estimates(R, v, az):
    pts = detect([Target(R, v, az, snr_db=25)])
    best = max(pts, key=lambda p: p["snr_db"])
    assert abs(best["range"] - R) <= CFG.range_res
    assert abs(best["vel"] - v) <= CFG.vel_res
    assert abs(best["az"] - az) <= 6.0


def test_two_targets_resolved_in_range():
    sep = 3 * CFG.range_res
    pts = detect([Target(20.0, 2.0, 0, 25), Target(20.0 + sep, 2.0, 0, 25)])
    strong = sorted(p["range"] for p in pts if p["snr_db"] > 20)
    assert len(strong) >= 2 and strong[-1] - strong[0] > 2 * CFG.range_res


def test_cfar_false_alarm_rate():
    # Pure noise, one channel, 10 frames. The Hann windows correlate neighbouring
    # cells, so the measured rate is only approximately the nominal one.
    fa = np.mean([cfar_2d(np.abs(range_doppler(simulate_cube(CFG, [], s))[0]) ** 2,
                          pfa=1e-3).mean() for s in range(10)])
    assert 0.5e-3 < fa < 2e-3


def test_tdm_motion_compensation_near_max_velocity():
    # 7 m/s is close to vmax (8.1 m/s); the TX-slot phase must be removed
    pts = detect([Target(25.0, 7.0, 15.0, 30)])
    best = max(pts, key=lambda p: p["snr_db"])
    assert abs(best["az"] - 15.0) <= 5.0


def test_velocity_beyond_vmax_aliases():
    v = 12.0                                  # above vmax = 8.1 m/s
    pts = detect([Target(25.0, v, 0.0, 30)])
    best = max(pts, key=lambda p: p["snr_db"])
    wrapped = (v + CFG.max_vel) % (2 * CFG.max_vel) - CFG.max_vel
    assert abs(best["vel"] - wrapped) <= CFG.vel_res


def test_tracker_follows_crossing_target():
    dt = 0.1
    trk = Tracker(dt)
    x0, y0, vx, vy = -6.0, 30.0, 3.0, -5.0
    rng = np.random.default_rng(1)
    for k in range(40):
        z = np.array([x0 + vx * k * dt, y0 + vy * k * dt]) + 0.3 * rng.standard_normal(2)
        conf = trk.step([z])
    s = conf[0]["s"]
    assert np.hypot(s[2] - vx, s[3] - vy) < 0.6


def test_clustering_merges_close_points():
    pts = [dict(x=0, y=10), dict(x=0.5, y=10.4), dict(x=8, y=20)]
    assert len(cluster_points(pts)) == 2

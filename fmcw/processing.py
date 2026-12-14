"""Range-Doppler processing, 2-D CA-CFAR, angle estimation, point cloud."""
import numpy as np
from scipy.ndimage import uniform_filter


def range_doppler(cube):
    """Windowed range FFT (fast time) then Doppler FFT (slow time).
    Returns complex RD cube [virt, doppler(shifted), range]."""
    nv, nc, ns = cube.shape
    x = cube * np.hanning(ns)[None, None, :]
    x = np.fft.fft(x, axis=2)
    x = x * np.hanning(nc)[None, :, None]
    return np.fft.fftshift(np.fft.fft(x, axis=1), axes=1)


def cfar_2d(power, guard=(2, 2), train=(4, 8), pfa=1e-5):
    """Cell-averaging CFAR on a power map [doppler, range].
    Threshold factor alpha = N (Pfa^(-1/N) - 1) for exponential noise."""
    gd, gr = guard
    td, tr = train
    big = uniform_filter(power, size=(2 * (gd + td) + 1, 2 * (gr + tr) + 1), mode="wrap")
    small = uniform_filter(power, size=(2 * gd + 1, 2 * gr + 1), mode="wrap")
    n_big = (2 * (gd + td) + 1) * (2 * (gr + tr) + 1)
    n_small = (2 * gd + 1) * (2 * gr + 1)
    n_train = n_big - n_small
    noise = (big * n_big - small * n_small) / n_train
    alpha = n_train * (pfa ** (-1 / n_train) - 1)
    det = power > alpha * noise
    # keep local maxima only
    pk = power == np.maximum.reduce([np.roll(np.roll(power, i, 0), j, 1)
                                     for i in (-1, 0, 1) for j in (-1, 0, 1)])
    return det & pk


def estimate_angles(rd, det, cfg, n_fft=64):
    """Angle FFT across the virtual array after TDM-MIMO motion compensation.
    For Doppler bin with frequency fd, TX slot tx has extra phase 2 pi fd tx tc."""
    nc = rd.shape[1]
    di, ri = np.nonzero(det)
    fd = (di - nc // 2) / (nc * cfg.n_tx * cfg.tc)
    out = []
    for d, r, f in zip(di, ri, fd):
        v = rd[:, d, r].copy()
        for tx in range(cfg.n_tx):
            v[tx * cfg.n_rx:(tx + 1) * cfg.n_rx] *= np.exp(-2j * np.pi * f * tx * cfg.tc)
        spec = np.abs(np.fft.fftshift(np.fft.fft(v, n_fft)))
        k = np.argmax(spec) - n_fft // 2
        out.append(np.degrees(np.arcsin(np.clip(2 * k / n_fft, -1, 1))))
    return di, ri, np.array(out)


def to_points(rd, det, cfg):
    """Detections -> list of dicts with range, velocity, azimuth, x, y, snr."""
    nc, ns = rd.shape[1], rd.shape[2]
    pwr = np.sum(np.abs(rd) ** 2, axis=0)
    di, ri, az = estimate_angles(rd, det, cfg)
    rng_m = ri * cfg.range_res * cfg.n_samples / ns
    vel = (di - nc // 2) * cfg.vel_res
    floor = np.median(pwr)
    pts = []
    for R, v, a, d, r in zip(rng_m, vel, az, di, ri):
        if r == 0:
            continue
        th = np.radians(a)
        pts.append(dict(range=R, vel=v, az=a, x=R * np.sin(th), y=R * np.cos(th),
                        snr_db=10 * np.log10(pwr[d, r] / floor)))
    return pts

"""Point targets to a raw ADC cube [virtual channel, chirp, sample].

Beat signal for a target at range R, radial velocity v, azimuth theta,
virtual element k (spacing lambda/2), chirp m (slow time), sample n (fast time):

    s = a * exp(j 2 pi [ f_b n/fs + f_d m T + k sin(theta)/2 ])
    f_b = 2 S R / c        f_d = 2 v / lambda        T = n_tx * tc

The TX slot offset inside each chirp group also rotates the phase by
f_d * tx_index * tc; simulate it so the motion-induced phase error of TDM-MIMO
is present and must be corrected before the angle FFT.
"""
from dataclasses import dataclass

import numpy as np

from .config import C, RadarConfig


@dataclass
class Target:
    range_m: float
    vel_mps: float          # positive = moving away
    az_deg: float
    snr_db: float = 20.0


def simulate_cube(cfg: RadarConfig, targets, rng=None):
    rng = np.random.default_rng(rng)
    n = np.arange(cfg.n_samples)
    m = np.arange(cfg.n_chirps)
    T = cfg.n_tx * cfg.tc
    cube = np.zeros((cfg.n_virtual, cfg.n_chirps, cfg.n_samples), complex)
    for t in targets:
        a = cfg.noise_std * 10 ** (t.snr_db / 20) / np.sqrt(cfg.n_samples * cfg.n_chirps)
        fb = 2 * cfg.slope * t.range_m / C
        fd = 2 * t.vel_mps / cfg.wavelength
        s_th = np.sin(np.radians(t.az_deg))
        for tx in range(cfg.n_tx):
            for rx in range(cfg.n_rx):
                k = tx * cfg.n_rx + rx
                ph = (2 * np.pi * fb * n / cfg.fs)[None, :] \
                    + (2 * np.pi * fd * (m * T + tx * cfg.tc))[:, None] \
                    + np.pi * k * s_th
                cube[k] += a * np.exp(1j * ph)
    noise = cfg.noise_std / np.sqrt(2) * (rng.standard_normal(cube.shape)
                                          + 1j * rng.standard_normal(cube.shape))
    return cube + noise

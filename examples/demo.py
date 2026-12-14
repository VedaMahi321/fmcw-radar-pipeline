"""Simulate one frame with three targets and plot the range-Doppler map,
the CFAR detections and the point cloud in x-y."""
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fmcw import RadarConfig, Target, simulate_cube, range_doppler, cfar_2d, to_points

cfg = RadarConfig()
targets = [Target(12, -4, -10, 25), Target(30, 6, 20, 22), Target(48, 0, 5, 20)]
rd = range_doppler(simulate_cube(cfg, targets, 0))
pwr = np.sum(np.abs(rd) ** 2, axis=0)
det = cfar_2d(pwr)
pts = to_points(rd, det, cfg)

ns, nc = cfg.n_samples, cfg.n_chirps
r_ax = np.arange(ns) * cfg.range_res
v_ax = (np.arange(nc) - nc // 2) * cfg.vel_res
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
ax[0].imshow(10 * np.log10(pwr), aspect="auto", origin="lower",
             extent=[0, r_ax[-1], v_ax[0], v_ax[-1]], cmap="viridis")
di, ri = np.nonzero(det)
ax[0].plot(ri * cfg.range_res, (di - nc // 2) * cfg.vel_res, "r+", ms=10, label="CFAR")
ax[0].set_xlabel("range (m)"); ax[0].set_ylabel("radial velocity (m/s)")
ax[0].set_title("Range-Doppler map (8 virtual channels summed)"); ax[0].legend()
ax[1].scatter([p["x"] for p in pts], [p["y"] for p in pts], c=[p["vel"] for p in pts],
              cmap="coolwarm", s=40, label="detections")
for t in targets:
    th = np.radians(t.az_deg)
    ax[1].plot(t.range_m * np.sin(th), t.range_m * np.cos(th), "kx", ms=12)
ax[1].set_xlabel("x (m)"); ax[1].set_ylabel("y (m)"); ax[1].set_xlim(-25, 25); ax[1].set_ylim(0, 50)
ax[1].set_title("Point cloud (x = truth)"); ax[1].grid(alpha=.3)
plt.tight_layout()
out = Path(__file__).resolve().parents[1] / "figures" / "demo.png"
plt.savefig(out, dpi=120)
print(f"{len(pts)} detections, figure saved to {out}")

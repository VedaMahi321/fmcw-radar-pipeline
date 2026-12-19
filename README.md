# FMCW radar pipeline

[![tests](https://github.com/VedaMahi321/fmcw-radar-pipeline/actions/workflows/tests.yml/badge.svg)](https://github.com/VedaMahi321/fmcw-radar-pipeline/actions/workflows/tests.yml) [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25416836.svg)](https://doi.org/10.5281/zenodo.25416836)

A 77 GHz TDM-MIMO FMCW radar signal chain, simulated end to end in Python:
targets in, tracked objects out. Every stage is checked against known truth.

![demo](figures/demo.png)

## Chain

1. **Scene to ADC cube** ([scene.py](fmcw/scene.py)): beat signal per virtual channel, chirp and sample, including the TX-slot phase that TDM-MIMO introduces for moving targets.
2. **Range-Doppler** ([processing.py](fmcw/processing.py)): Hann-windowed range FFT, then Doppler FFT.
3. **2-D CA-CFAR**: threshold factor alpha = N (Pfa^(-1/N) - 1), plus local-maximum picking.
4. **Angle**: TDM motion compensation (remove 2 pi f_d tx T_c per TX slot), then angle FFT across the virtual array.
5. **Point cloud**: range, radial velocity, azimuth, x, y, SNR.
6. **Clustering and tracking** ([tracking.py](fmcw/tracking.py)): single-link clustering, constant-velocity Kalman filter, Mahalanobis gating, confirm/delete logic.

## Default configuration

| Quantity | Value |
|---|---|
| Range resolution | 0.195 m |
| Max range | 50.0 m |
| Velocity resolution | 0.253 m/s |
| Max velocity | +/-8.11 m/s |
| Virtual array | 2 TX x 4 RX = 8 elements |

Derivations are in the docstring of [config.py](fmcw/config.py).

## Tests

```
pip install -r requirements.txt
python -m pytest -q
python examples/demo.py
```

| Test | What it checks |
|---|---|
| derived quantities | resolutions and limits match the closed-form expressions |
| single target | range, velocity and angle within one resolution cell (3 cases) |
| two targets | two targets 3 range cells apart are resolved |
| CFAR false alarms | measured rate within a factor 2 of nominal on pure noise (window correlation makes it approximate) |
| TDM compensation | angle correct for a target near the maximum velocity |
| velocity aliasing | a target beyond vmax appears at the wrapped velocity |
| tracker | velocity of a crossing target recovered to 0.6 m/s |
| clustering | nearby points merge, distant ones do not |

The same checks (all except tracker and clustering) are implemented again, independently, in base MATLAB with no
toolboxes: [matlab/check_fmcw.m](matlab/check_fmcw.m) (`cd matlab; check_fmcw`), run by CI as a second job.
Local MATLAB run: 12 m / -4 m/s / 0 deg read as 11.91 m / -4.06 m/s / 0.0 deg; 12 m/s aliases to -4.31 m/s
(expected -4.22, one velocity cell); CFAR false-alarm rate 1.01e-3 for nominal 1e-3.

## Limits

Point targets in free space, no multipath, clutter or antenna pattern; angle from an FFT, not a super-resolution method.

## References

- M. A. Richards, *Fundamentals of Radar Signal Processing*, 2nd ed., McGraw-Hill, 2014.
- H. Rohling, "Radar CFAR thresholding in clutter and multiple target situations," *IEEE Trans. AES*, 1983.
- Y. Bar-Shalom, X. R. Li, T. Kirubarajan, *Estimation with Applications to Tracking and Navigation*, Wiley, 2001.
- S. Rao, "Introduction to mmWave sensing: FMCW radars," Texas Instruments (public training material).

MIT licence.

"""Radar parameters and the quantities derived from them.

    range resolution      dR    = c / (2 B)            B = S * Tr (ramp bandwidth)
    max range (IF limit)  Rmax  = fs * c / (2 S)        (complex sampling)
    velocity resolution   dv    = lambda / (2 N_tx Nc Tc)
    max |velocity|        vmax  = lambda / (4 N_tx Tc)
    angle resolution      dth  ~ 2 / N_virt rad         (lambda/2 spacing, broadside)
"""
from dataclasses import dataclass

C = 299_792_458.0


@dataclass
class RadarConfig:
    fc: float = 77e9          # carrier (Hz)
    slope: float = 30e12      # chirp slope S (Hz/s)
    fs: float = 10e6          # ADC rate (complex samples/s)
    n_samples: int = 256      # samples per chirp
    n_chirps: int = 64        # chirps per TX per frame
    tc: float = 60e-6         # chirp repetition interval per TX slot (s)
    n_tx: int = 2             # TDM-MIMO transmitters
    n_rx: int = 4
    noise_std: float = 1.0

    @property
    def wavelength(self):
        return C / self.fc

    @property
    def bandwidth(self):
        return self.slope * self.n_samples / self.fs

    @property
    def range_res(self):
        return C / (2 * self.bandwidth)

    @property
    def max_range(self):
        return self.fs * C / (2 * self.slope)

    @property
    def vel_res(self):
        return self.wavelength / (2 * self.n_tx * self.n_chirps * self.tc)

    @property
    def max_vel(self):
        return self.wavelength / (4 * self.n_tx * self.tc)

    @property
    def n_virtual(self):
        return self.n_tx * self.n_rx

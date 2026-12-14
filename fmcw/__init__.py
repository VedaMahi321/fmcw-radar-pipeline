"""FMCW MIMO radar signal chain, simulated end to end."""
from .config import RadarConfig
from .scene import Target, simulate_cube
from .processing import range_doppler, cfar_2d, estimate_angles, to_points
from .tracking import cluster_points, Tracker

"""
utils/orbital.py
----------------
SGP4 propagation helpers shared across the pipeline.
"""

import math
from dataclasses import dataclass
from datetime import datetime, timezone, timedelta
from typing import Optional

import numpy as np
from sgp4.api import Satrec, jday
from scipy.stats import ncx2

MU_EARTH = 398600.4418  # km³/s²
R_EARTH  = 6371.0       # km


@dataclass
class StateVector:
    epoch:   datetime
    pos_km:  np.ndarray   # ECI (3,)
    vel_kms: np.ndarray   # ECI (3,)


@dataclass
class SatelliteRecord:
    name:        str
    norad_id:    int
    tle1:        str
    tle2:        str
    orbit_type:  str
    altitude_km: float
    inclination: float
    period_min:  float
    satrec:      object = None

    def __post_init__(self):
        if self.satrec is None:
            self.satrec = Satrec.twoline2rv(self.tle1, self.tle2)


def classify_orbit(tle2: str) -> dict:
    parts       = tle2.split()
    inc         = float(parts[2])
    mean_motion = float(parts[7])
    period_min  = 1440.0 / mean_motion
    semi_major  = (MU_EARTH * (period_min * 60 / (2 * math.pi)) ** 2) ** (1 / 3)
    alt_km      = round(semi_major - R_EARTH, 1)

    if alt_km > 35_000:
        orbit_type = "GEO"
    elif alt_km > 2_000:
        orbit_type = "MEO"
    elif inc > 75:
        orbit_type = "POLAR"
    else:
        orbit_type = "LEO"

    return {
        "orbit_type":  orbit_type,
        "altitude_km": alt_km,
        "inclination": round(inc, 4),
        "period_min":  round(period_min, 3),
    }


def parse_tles(text: str) -> list:
    lines = [l.strip() for l in text.strip().splitlines() if l.strip()]
    sats  = []
    i     = 0
    while i + 2 < len(lines):
        name = lines[i]
        tle1 = lines[i + 1]
        tle2 = lines[i + 2]
        if not (tle1.startswith('1 ') and tle2.startswith('2 ')):
            i += 1
            continue
        try:
            norad  = int(tle2[2:7])
            params = classify_orbit(tle2)
            sats.append(SatelliteRecord(name=name, norad_id=norad, tle1=tle1, tle2=tle2, **params))
        except Exception:
            pass
        i += 3
    return sats


def propagate(sat: SatelliteRecord, epoch: datetime) -> Optional[StateVector]:
    jd, fr = jday(epoch.year, epoch.month, epoch.day,
                   epoch.hour, epoch.minute,
                   epoch.second + epoch.microsecond / 1e6)
    e, r, v = sat.satrec.sgp4(jd, fr)
    if e != 0:
        return None
    return StateVector(epoch=epoch, pos_km=np.array(r), vel_kms=np.array(v))


def propagate_track(sat: SatelliteRecord, start: datetime,
                    duration_hours: float, step_sec: float = 60.0) -> list:
    states = []
    t      = start
    end    = start + timedelta(hours=duration_hours)
    dt     = timedelta(seconds=step_sec)
    while t <= end:
        sv = propagate(sat, t)
        if sv:
            states.append(sv)
        t += dt
    return states


def find_tca(track_a: list, track_b: list) -> Optional[dict]:
    n = min(len(track_a), len(track_b))
    if n == 0:
        return None
    distances = np.array([np.linalg.norm(track_a[i].pos_km - track_b[i].pos_km) for i in range(n)])
    idx      = int(np.argmin(distances))
    miss_vec = track_a[idx].pos_km  - track_b[idx].pos_km
    rel_vel  = track_a[idx].vel_kms - track_b[idx].vel_kms
    return {
        "tca":              track_a[idx].epoch,
        "miss_distance_km": float(distances[idx]),
        "rel_velocity_kms": float(np.linalg.norm(rel_vel)),
        "miss_vec":         miss_vec,
        "rel_vel_vec":      rel_vel,
    }


def chan_Pc(miss_vec: np.ndarray, rel_vel: np.ndarray,
            sigma1: float = 0.2, sigma2: float = 0.2,
            HBR: float = 0.010) -> float:
    """Chan 2D Gaussian collision probability."""
    sigma_c = math.sqrt(sigma1 ** 2 + sigma2 ** 2)
    if sigma_c < 1e-12:
        return 1.0 if np.linalg.norm(miss_vec) < HBR else 0.0

    speed = np.linalg.norm(rel_vel) + 1e-12
    v_hat = rel_vel / speed
    h     = np.cross(miss_vec, rel_vel)
    h_hat = h / (np.linalg.norm(h) + 1e-12)
    t_hat = np.cross(v_hat, h_hat)

    x   = float(np.dot(miss_vec, t_hat))
    y   = float(np.dot(miss_vec, h_hat))
    lam = (x ** 2 + y ** 2) / sigma_c ** 2
    a2  = (HBR / sigma_c) ** 2
    Pc  = float(ncx2.cdf(a2, df=2, nc=lam))
    return float(np.clip(Pc, 0.0, 1.0))

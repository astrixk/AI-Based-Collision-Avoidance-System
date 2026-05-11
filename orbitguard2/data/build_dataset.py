"""
data/build_dataset.py
----------------------
Fetches TLEs from Celestrak, screens all pairs for close approaches,
computes Chan Pc as the training label, and saves a CSV ready for RF training.

Usage:
    python data/build_dataset.py --hours 24 --output data/dataset.csv

This is the ONLY data script you need for the Celestrak-based prototype.
No Space-Track account required.

How it works:
    1. Fetch TLEs from Celestrak (active satellites + space stations)
    2. Propagate every satellite over the screening window
    3. For each pair that comes within SCREEN_KM, find TCA
    4. Extract features + compute Chan Pc as label
    5. Save to CSV
"""

import sys
import math
import logging
import argparse
import random
from datetime import datetime, timezone, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).parent.parent))
from utils.orbital import (
    parse_tles, propagate_track, find_tca, chan_Pc, SatelliteRecord
)

log = logging.getLogger("build_dataset")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

# ── Celestrak sources ──────────────────────────────────────────────────────────
CELESTRAK_SOURCES = {
    "stations": "https://celestrak.org/NORAD/elements/gp.php?GROUP=stations&FORMAT=tle",
    "active":   "https://celestrak.org/NORAD/elements/gp.php?GROUP=active&FORMAT=tle",
    "starlink": "https://celestrak.org/NORAD/elements/gp.php?GROUP=starlink&FORMAT=tle",
    "oneweb":   "https://celestrak.org/NORAD/elements/gp.php?GROUP=oneweb&FORMAT=tle",
    "debris":   "https://celestrak.org/NORAD/elements/gp.php?GROUP=last-30-days&FORMAT=tle",
    "gnss":     "https://celestrak.org/NORAD/elements/gp.php?GROUP=gnss&FORMAT=tle",
    "geo":      "https://celestrak.org/NORAD/elements/gp.php?GROUP=geo&FORMAT=tle",
}

# Screening radius — only pairs closer than this are included
SCREEN_KM = 50.0

# Positional 1-sigma uncertainty (km) — uniform assumption without covariance data
SIGMA_KM  = 0.2

# Hard body radius sum (km) — typical satellite size
HBR_KM    = 0.010

# Step sizes per orbit type
STEP_SEC = {"LEO": 30, "POLAR": 30, "MEO": 120, "GEO": 300}


def fetch_tles(sources: list[str]) -> list[SatelliteRecord]:
    """Fetch and combine TLEs from multiple Celestrak sources."""
    all_sats = []
    seen     = set()

    for source in sources:
        url = CELESTRAK_SOURCES.get(source)
        if not url:
            log.warning(f"Unknown source: {source}")
            continue

        log.info(f"Fetching {source} from Celestrak...")
        try:
            r = requests.get(url, timeout=20)
            r = requests.get(url, headers=headers, timeout=30)
            r.raise_for_status()
            sats = parse_tles(r.text)

            # Deduplicate by NORAD ID
            for s in sats:
                if s.norad_id not in seen:
                    seen.add(s.norad_id)
                    all_sats.append(s)

            log.info(f"  → {len(sats)} satellites from {source}")

        except requests.RequestException as e:
            log.error(f"Failed to fetch {source}: {e}")

    log.info(f"Total unique satellites: {len(all_sats)}")
    return all_sats


def extract_features(primary: SatelliteRecord,
                     secondary: SatelliteRecord,
                     tca_info: dict,
                     sigma1: float,
                     sigma2: float,
                     HBR: float,
                     Pc: float,
                     now: datetime) -> dict:
    """Extract the full feature vector from a conjunction event."""

    miss_vec = tca_info["miss_vec"]
    rel_vel  = tca_info["rel_vel_vec"]
    sigma_c  = math.sqrt(sigma1**2 + sigma2**2)
    miss_d   = tca_info["miss_distance_km"]

    # Encounter angle between miss vector and relative velocity
    mv_norm = np.linalg.norm(miss_vec)
    rv_norm = np.linalg.norm(rel_vel)
    if mv_norm > 0 and rv_norm > 0:
        cos_a = float(np.dot(miss_vec / mv_norm, rel_vel / rv_norm))
        encounter_angle = math.degrees(math.acos(np.clip(cos_a, -1, 1)))
    else:
        encounter_angle = 90.0

    # Time to TCA
    tca = tca_info["tca"]
    if tca.tzinfo is None:
        tca = tca.replace(tzinfo=timezone.utc)
    time_to_tca_hours = max(0.0, (tca - now).total_seconds() / 3600.0)

    # Orbit type encoding
    orbit_enc = {"LEO": 0, "MEO": 1, "GEO": 2, "POLAR": 3}

    return {
        # ── Core geometry ──
        "miss_distance_km":      round(miss_d, 4),
        "rel_velocity_kms":      round(tca_info["rel_velocity_kms"], 4),
        "time_to_tca_hours":     round(time_to_tca_hours, 3),

        # ── Uncertainty ──
        "sigma1_km":             round(sigma1, 4),
        "sigma2_km":             round(sigma2, 4),
        "sigma_combined_km":     round(sigma_c, 4),
        "Mahalanobis_distance":  round(miss_d / (sigma_c + 1e-9), 4),
        "HBR_km":                round(HBR, 4),

        # ── Miss vector components ──
        "miss_r_km":             round(float(miss_vec[0]), 4),
        "miss_t_km":             round(float(miss_vec[1]), 4),
        "miss_n_km":             round(float(miss_vec[2]), 4),

        # ── Geometry ──
        "encounter_angle_deg":   round(encounter_angle, 2),
        "log_miss_distance":     round(math.log1p(miss_d), 4),
        "log_rel_velocity":      round(math.log1p(tca_info["rel_velocity_kms"]), 4),
        "Pc_geometric":          round(min(1.0, (HBR / (miss_d + 1e-9)) ** 2), 8),
        "approach_rate":         round(tca_info["rel_velocity_kms"] / (miss_d + 1e-9), 4),

        # ── Orbital parameters ──
        "primary_alt_km":        primary.altitude_km,
        "secondary_alt_km":      secondary.altitude_km,
        "alt_difference_km":     round(abs(primary.altitude_km - secondary.altitude_km), 2),
        "primary_inclination":   primary.inclination,
        "secondary_inclination": secondary.inclination,
        "inc_difference_deg":    round(abs(primary.inclination - secondary.inclination), 2),
        "primary_period_min":    primary.period_min,
        "secondary_period_min":  secondary.period_min,
        "orbit_type_primary":    orbit_enc.get(primary.orbit_type, 0),
        "orbit_type_secondary":  orbit_enc.get(secondary.orbit_type, 0),
        "same_orbit_type":       int(primary.orbit_type == secondary.orbit_type),

        # ── Labels ──
        "Pc":                    round(Pc, 10),
        "risk_label":            int(Pc > 1e-4),
        "risk_class":            _risk_class(Pc),

        # ── Metadata ──
        "orbit_type_label":      primary.orbit_type,
        "primary_norad":         primary.norad_id,
        "secondary_norad":       secondary.norad_id,
        "primary_name":          primary.name,
        "secondary_name":        secondary.name,
    }


def _risk_class(Pc: float) -> int:
    if Pc < 1e-5: return 0   # Nominal
    if Pc < 1e-4: return 1   # Caution
    if Pc < 1e-3: return 2   # Warning
    return 3                  # Critical


def screen_catalog(catalog: list[SatelliteRecord],
                   hours: float = 24.0,
                   max_pairs: int = 5000) -> list[dict]:
    """
    Screen all satellite pairs for close approaches.

    For a catalog of N satellites this is O(N²) in the worst case.
    We apply an altitude pre-filter to keep it manageable.

    Parameters
    ----------
    catalog   : list of SatelliteRecord
    hours     : propagation window
    max_pairs : cap on pairs to screen (for speed on large catalogs)
    """
    now     = datetime.now(tz=timezone.utc)
    records = []

    # Sort by altitude so the pre-filter is fast
    catalog.sort(key=lambda s: s.altitude_km)
    n = len(catalog)

    log.info(f"Screening {n} satellites over {hours}h window...")
    log.info(f"Estimated pairs to check: up to {min(max_pairs, n*(n-1)//2)}")

    pairs_checked = 0
    pairs_found   = 0

    # Pre-propagate all tracks (cache them — avoids re-propagating for every pair)
    log.info("Pre-propagating all tracks...")
    tracks = {}
    for i, sat in enumerate(catalog):
        step = STEP_SEC.get(sat.orbit_type, 60)
        track = propagate_track(sat, now, hours, step)
        if track:
            tracks[sat.norad_id] = track
        if (i + 1) % 20 == 0:
            log.info(f"  Propagated {i+1}/{n} satellites...")

    log.info(f"Successfully propagated {len(tracks)}/{n} satellites.")

    # Pair screening
    sat_ids = [s for s in catalog if s.norad_id in tracks]

    for i, p_sat in enumerate(sat_ids):
        if pairs_checked >= max_pairs:
            log.info(f"Reached max_pairs limit ({max_pairs}). Stopping.")
            break

        p_track = tracks[p_sat.norad_id]

        for j in range(i + 1, len(sat_ids)):
            if pairs_checked >= max_pairs:
                break

            s_sat = sat_ids[j]

            # Altitude pre-filter — skip if altitudes differ by more than 3x screen radius
            if abs(p_sat.altitude_km - s_sat.altitude_km) > SCREEN_KM * 3:
                continue

            pairs_checked += 1
            s_track = tracks[s_sat.norad_id]

            tca_info = find_tca(p_track, s_track)
            if tca_info is None or tca_info["miss_distance_km"] > SCREEN_KM:
                continue

            # Vary sigma slightly per pair to create richer training distribution
            sigma1 = SIGMA_KM * random.uniform(0.5, 2.0)
            sigma2 = SIGMA_KM * random.uniform(0.5, 2.0)

            Pc = chan_Pc(tca_info["miss_vec"], tca_info["rel_vel_vec"],
                        sigma1, sigma2, HBR_KM)

            features = extract_features(p_sat, s_sat, tca_info,
                                        sigma1, sigma2, HBR_KM, Pc, now)
            records.append(features)
            pairs_found += 1

            if pairs_found % 100 == 0:
                log.info(f"  Found {pairs_found} conjunctions so far...")

    log.info(f"Screening complete: {pairs_checked} pairs checked, {pairs_found} conjunctions found.")
    return records


def augment_with_synthetic(records: list[dict],
                            catalog: list[SatelliteRecord],
                            target_risky: int = 200) -> list[dict]:
    """
    If we don't have enough high-Pc events (which are naturally rare),
    generate synthetic ones by placing satellites artificially close.
    This ensures the RF has enough positive examples to learn from.
    """
    current_risky = sum(1 for r in records if r["risk_label"] == 1)
    needed        = max(0, target_risky - current_risky)

    if needed == 0:
        log.info("Sufficient risky examples found — no augmentation needed.")
        return records

    log.info(f"Augmenting with {needed} synthetic high-Pc events...")
    now = datetime.now(tz=timezone.utc)

    for _ in range(needed * 3):  # attempt 3x to hit the target
        if sum(1 for r in records if r["risk_label"] == 1) >= current_risky + needed:
            break

        p_sat = random.choice(catalog)
        s_sat = random.choice(catalog)
        if p_sat.norad_id == s_sat.norad_id:
            continue

        # Force a small miss distance
        miss_d    = random.uniform(0.1, 15.0)
        v_typical = {"LEO": 7.5, "MEO": 4.0, "GEO": 0.3, "POLAR": 7.2}
        rel_speed = v_typical.get(p_sat.orbit_type, 5.0) + random.gauss(0, 0.3)

        theta    = random.uniform(0, 2 * math.pi)
        phi      = random.uniform(0, math.pi)
        miss_vec = np.array([
            miss_d * math.sin(phi) * math.cos(theta),
            miss_d * math.sin(phi) * math.sin(theta),
            miss_d * math.cos(phi),
        ])
        rel_vel = np.array([rel_speed + random.gauss(0, 0.1),
                             random.gauss(0, 0.05),
                             random.gauss(0, 0.05)])

        sigma1 = SIGMA_KM * random.uniform(0.5, 2.0)
        sigma2 = SIGMA_KM * random.uniform(0.5, 2.0)
        sigma_c = math.sqrt(sigma1**2 + sigma2**2)
        Pc = chan_Pc(miss_vec, rel_vel, sigma1, sigma2, HBR_KM)

        orbit_enc = {"LEO": 0, "MEO": 1, "GEO": 2, "POLAR": 3}
        tca_time  = now + timedelta(hours=random.uniform(1, 24))

        record = {
            "miss_distance_km":      round(miss_d, 4),
            "rel_velocity_kms":      round(float(np.linalg.norm(rel_vel)), 4),
            "time_to_tca_hours":     round((tca_time - now).total_seconds() / 3600, 3),
            "sigma1_km":             round(sigma1, 4),
            "sigma2_km":             round(sigma2, 4),
            "sigma_combined_km":     round(sigma_c, 4),
            "Mahalanobis_distance":  round(miss_d / (sigma_c + 1e-9), 4),
            "HBR_km":                HBR_KM,
            "miss_r_km":             round(float(miss_vec[0]), 4),
            "miss_t_km":             round(float(miss_vec[1]), 4),
            "miss_n_km":             round(float(miss_vec[2]), 4),
            "encounter_angle_deg":   round(random.uniform(30, 150), 2),
            "log_miss_distance":     round(math.log1p(miss_d), 4),
            "log_rel_velocity":      round(math.log1p(float(np.linalg.norm(rel_vel))), 4),
            "Pc_geometric":          round(min(1.0, (HBR_KM / (miss_d + 1e-9)) ** 2), 8),
            "approach_rate":         round(float(np.linalg.norm(rel_vel)) / (miss_d + 1e-9), 4),
            "primary_alt_km":        p_sat.altitude_km,
            "secondary_alt_km":      s_sat.altitude_km,
            "alt_difference_km":     round(abs(p_sat.altitude_km - s_sat.altitude_km), 2),
            "primary_inclination":   p_sat.inclination,
            "secondary_inclination": s_sat.inclination,
            "inc_difference_deg":    round(abs(p_sat.inclination - s_sat.inclination), 2),
            "primary_period_min":    p_sat.period_min,
            "secondary_period_min":  s_sat.period_min,
            "orbit_type_primary":    orbit_enc.get(p_sat.orbit_type, 0),
            "orbit_type_secondary":  orbit_enc.get(s_sat.orbit_type, 0),
            "same_orbit_type":       int(p_sat.orbit_type == s_sat.orbit_type),
            "Pc":                    round(Pc, 10),
            "risk_label":            int(Pc > 1e-4),
            "risk_class":            _risk_class(Pc),
            "orbit_type_label":      p_sat.orbit_type,
            "primary_norad":         p_sat.norad_id,
            "secondary_norad":       s_sat.norad_id,
            "primary_name":          p_sat.name,
            "secondary_name":        f"SYNTH_{s_sat.name}",
        }
        records.append(record)

    final_risky = sum(1 for r in records if r["risk_label"] == 1)
    log.info(f"After augmentation — Total: {len(records)} | Risky: {final_risky}")
    return records


def main():
    parser = argparse.ArgumentParser(description="Build training dataset from Celestrak TLEs")
    parser.add_argument("--sources", nargs="+", default=["stations", "active"],
                        help="Celestrak sources to fetch (stations active oneweb debris)")
    parser.add_argument("--hours",    type=float, default=24.0,
                        help="Propagation window in hours")
    parser.add_argument("--max-pairs", type=int, default=3000,
                        help="Max satellite pairs to screen")
    parser.add_argument("--output",  default="data/dataset.csv",
                        help="Output CSV path")
    parser.add_argument("--augment", type=int, default=300,
                        help="Target number of high-Pc (risky) examples")
    args = parser.parse_args()

    # 1. Fetch TLEs
    catalog = fetch_tles(args.sources)
    if not catalog:
        log.error("No satellites fetched. Check internet connection.")
        return

    # 2. Screen pairs
    records = screen_catalog(catalog, hours=args.hours, max_pairs=args.max_pairs)

    if not records:
        log.warning("No conjunctions found. Try increasing --hours or --max-pairs.")
        return

    # 3. Augment with synthetic high-Pc events
    records = augment_with_synthetic(records, catalog,
                                      target_risky=args.augment)

    # 4. Save
    df = pd.DataFrame(records)

    # Sanity check
    df = df[df["miss_distance_km"] > 0]
    df = df[df["rel_velocity_kms"] > 0]
    df = df.drop_duplicates(subset=["primary_norad", "secondary_norad"])

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.output, index=False)

    # Summary
    print("\n" + "="*50)
    print("  Dataset Summary")
    print("="*50)
    print(f"  Total samples : {len(df)}")
    print(f"  Safe  (0)     : {(df['risk_label']==0).sum()}")
    print(f"  Risky (1)     : {(df['risk_label']==1).sum()}")
    print(f"  Orbit types   : {df['orbit_type_label'].value_counts().to_dict()}")
    print(f"  Saved to      : {args.output}")
    print("="*50 + "\n")


if __name__ == "__main__":
    main()

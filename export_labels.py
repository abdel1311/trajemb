import csv
from pathlib import Path

import numpy as np
import pandas as pd
from loguru import logger

# Paths 
CAR_RESULT_DIR = Path("data/inD/car")
TRACKS_DIR = Path("data/inD/tracks")
TRACKS_META_CSV = Path("data/inD/tracks_meta.csv")
LABELS_CSV = CAR_RESULT_DIR / "car_labels.csv"

# Mapping of scene id -> recording ids
SCENE_RECORDING_IDS= {
    0: list(range(0, 7)),
    1: list(range(7, 18)),
    2: list(range(18, 30)),
    3: list(range(30, 33)),
}

# Key rounding precision when hashing trajectories
ROUND_DIGITS = 5


def traj_fingerprint(x, y):
    """Get track fingerprint [length, start(x,y), mid(x,y), end(x,y)]"""
    length = len(x)
    mid_idx = length // 2
    return (
        length,
        round(float(x[0]), ROUND_DIGITS),
        round(float(y[0]), ROUND_DIGITS),
        round(float(x[mid_idx]), ROUND_DIGITS),
        round(float(y[mid_idx]), ROUND_DIGITS),
        round(float(x[-1]), ROUND_DIGITS),
        round(float(y[-1]), ROUND_DIGITS),
    )


def build_traj_uid_index(uid_list):
    """Build an index mapping trajectory fingerprints to track UIDs."""
    traj_uid_map = {}
    for uid in uid_list:
        track_path = TRACKS_DIR / f"track_{uid}.npz"
        with np.load(track_path, allow_pickle=True) as track:
            x = track["xCenter"]
            y = track["yCenter"]
        fingerprint = traj_fingerprint(x, y)

        if fingerprint in traj_uid_map:
            raise ValueError(
                f"Collision detected when hashing tracks; uid {uid} clashes with {traj_uid_map[fingerprint]}"
            )

        traj_uid_map[fingerprint] = uid
    return traj_uid_map


def map_global_clusters(local_clusters, current_global_cluster):
    """Map local cluster indices to global cluster indices for a scene"""
    item_cluster_map = {}
    for local_idx, items in enumerate(local_clusters):
        global_id = current_global_cluster + local_idx
        for item in items:
            item_cluster_map[int(item)] = {
                "cluster_local": local_idx,
                "cluster_global": global_id,
            }
    return item_cluster_map, current_global_cluster + len(local_clusters)


def match_cluster_results_to_tracks(traj_to_uid_map):
    mapping = {}
    current_global_cluster = 0

    for scene_id in sorted(SCENE_RECORDING_IDS.keys()):
        npz_path = CAR_RESULT_DIR / f"car_best_result_sc_{scene_id}.npz"
        if not npz_path.exists():
            raise FileNotFoundError(f"Missing NPZ file {npz_path}")

        with np.load(npz_path, allow_pickle=True) as data:
            total_data = data["total_data"]
            best_class = data["best_class"]

            item_cluster_info, current_global_cluster = map_global_clusters(best_class, current_global_cluster)

            for item_idx, traj in enumerate(total_data):
                xy = traj[:, :2]
                x = xy[:, 0]
                y = xy[:, 1]
                key = traj_fingerprint(x, y)
                traj_uid = traj_to_uid_map.get(key)
                if traj_uid is None:
                    raise KeyError(f"Unable to locate matching track for scene {scene_id} item {item_idx} (key={key})")
                cluster_info = item_cluster_info.get(item_idx)

                mapping[traj_uid] = {
                    "cluster_local": cluster_info.get("cluster_local") if cluster_info else None,
                    "cluster_global": cluster_info.get("cluster_global") if cluster_info else None,
                }
    return mapping


def save_labels_to_csv(mapping, output_csv: Path):
    """Save the mapping of track UIDs to cluster labels to a CSV file"""
    with open(output_csv, mode="w", newline="") as csvfile:
        fieldnames = ["uid", "cluster", "cluster_local"]
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()
        for uid, labels in mapping.items():
            writer.writerow({
                "uid": uid,
                "cluster": labels.get("cluster_global"),
                "cluster_local": labels.get("cluster_local"),
            })
    logger.info(f"Saved labels to {output_csv}")


if __name__ == "__main__":
    logger.info("Loading car track IDs from metadata...")
    desired_columns = ["class", "uid"]
    df = pd.read_csv(TRACKS_META_CSV, usecols=desired_columns)
    car_tracks = df[df["class"].fillna("").str.lower() == "car"].copy()
    recording_ids = car_tracks["uid"]
    
    traj_to_uid_map = build_traj_uid_index(recording_ids.tolist())
    logger.info(f"Mapped {len(traj_to_uid_map)} car trajectories to UIDs.")
    
    mapping = match_cluster_results_to_tracks(traj_to_uid_map)
    logger.info(f"Matched cluster results to {len(mapping)} tracks.")
    save_labels_to_csv(mapping, LABELS_CSV)

import os
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd
from loguru import logger
from tqdm import tqdm

# ==========================
# From drone-dataset-tools https://github.com/ika-rwth-aachen/drone-dataset-tools
# ==========================


def read_from_csv(
    tracks_file: str, tracks_meta_file: str, recording_meta_file: str, include_px_coordinates: bool = False
) -> Tuple[List[dict], List[dict], List[dict]]:
    """
    This method reads tracks and meta data for a single recording from csv files
    :param tracks_file: Path of a tracks csv file
    :param tracks_meta_file: Path of a tracks meta csv file
    :param recording_meta_file: Path of a recording meta csv file
    :return: Tuple of (tracks, tracks meta, recording meta)
    """
    recording_meta = read_recording_meta(recording_meta_file)
    tracks_meta = read_tracks_meta(tracks_meta_file)
    tracks = read_tracks(tracks_file, recording_meta, include_px_coordinates)
    return tracks, tracks_meta, recording_meta


def read_tracks(tracks_file: str, recording_meta: dict, include_px_coordinates: bool = False) -> List[dict]:
    """
    Read tracks from a csv file
    :param tracks_file: Path of a tracks csv file
    :param recording_meta: Loaded meta of the corresponding recording
    :param include_px_coordinates: Set to true, if the tracks are used for the visualizer
    :return: A list of tracks represented as dictionary each
    """
    # To extract every track, group the rows by the track id
    n_max_overlapping_lanelets = 5

    def semi_colon_int_list_to_list(semi_colon_list):
        output_list = [np.nan] * n_max_overlapping_lanelets
        if semi_colon_list:
            if ";" in semi_colon_list:
                for i, v in enumerate(semi_colon_list.split(";")):
                    output_list[i] = int(v)
                # output_list = [int(v) for v in semi_colon_list.split(";")]
            else:
                output_list[0] = int(semi_colon_list)
        return output_list

    def semi_colon_float_list_to_list(semi_colon_list):
        output_list = [np.nan] * n_max_overlapping_lanelets
        if semi_colon_list:
            if ";" in semi_colon_list:
                for i, v in enumerate(semi_colon_list.split(";")):
                    output_list[i] = float(v)
                # output_list = [int(v) for v in semi_colon_list.split(";")]
            else:
                output_list[0] = float(semi_colon_list)
        return output_list

    raw_tracks = pd.read_csv(
        tracks_file,
        converters={
            "leftAlongsideId": semi_colon_int_list_to_list,
            "rightAlongsideId": semi_colon_int_list_to_list,
            "laneletId": semi_colon_int_list_to_list,
            "latLaneCenterOffset": semi_colon_float_list_to_list,
            "lonLaneletPos": semi_colon_float_list_to_list,
            "laneletLength": semi_colon_float_list_to_list,
            "laneWidth": semi_colon_float_list_to_list,
        },
    ).groupby(["trackId"], sort=True)
    ortho_px_to_meter = recording_meta["orthoPxToMeter"]

    # Convert groups of rows to tracks
    tracks = []
    for track_id, track_rows in raw_tracks:
        track = track_rows.to_dict(orient="list")

        # Convert lists to numpy arrays
        for key, value in track.items():
            if key in ["trackId", "recordingId"]:
                track[key] = value[0]
            elif key in ["leftAlongsideId", "rightAlongsideId"]:
                continue
            else:
                track[key] = np.array(value)

        track["center"] = np.stack([track["xCenter"], track["yCenter"]], axis=-1)
        track["bbox"] = None

        if include_px_coordinates:
            # As the tracks are given in utm coordinates, transform these to pixel coordinates for visualization
            track["xCenterVis"] = track["xCenter"] / ortho_px_to_meter
            track["yCenterVis"] = -track["yCenter"] / ortho_px_to_meter
            track["centerVis"] = np.stack([track["xCenterVis"], track["yCenterVis"]], axis=-1)
            track["widthVis"] = track["width"] / ortho_px_to_meter
            track["lengthVis"] = track["length"] / ortho_px_to_meter
            track["headingVis"] = track["heading"] * -1
            track["headingVis"][track["headingVis"] < 0] += 360
            track["bboxVis"] = None

        tracks.append(track)
    return tracks


def read_tracks_meta(tracks_meta_file: str) -> List[dict]:
    """
    Read tracks meta from a csv file
    :param tracks_meta_file: Path of a tracks meta csv file
    :return: List of tracks meta represented as dictionary each
    """
    return sorted(pd.read_csv(tracks_meta_file).to_dict(orient="records"), key=lambda entry: entry["trackId"])


def read_recording_meta(recording_meta_file: str) -> dict:
    """
    Read recording meta from a csv file
    :param recording_meta_file: Path of a recording meta csv file
    :return: Dictionary of the recording meta
    """
    return pd.read_csv(recording_meta_file).to_dict(orient="records")[0]


# modified to return a dict of lists instead of a list of dicts
def read_all_recordings_from_csv(base_path: str = "../data/") -> List[dict]:
    """
    Read tracks and meta information for all recordings in a directory
    Warning: This might need a lot of memory!
    :param base_path: Directory containing all csv files of the dataset
    :return: Tuple of tracks, tracks meta and recording meta
    """
    tracks_files = sorted(base_path.glob("*_tracks.csv"))
    tracks_meta_files = sorted(base_path.glob("*_tracksMeta.csv"))
    recording_meta_files = sorted(base_path.glob("*_recordingMeta.csv"))

    combined_tracks = []
    combined_tracks_meta = []
    combined_recording_meta = []

    for track_file, tracks_meta_file, recording_meta_file in zip(tracks_files, tracks_meta_files, recording_meta_files):
        logger.info("Loading csv files {}, {} and {}", track_file, tracks_meta_file, recording_meta_file)
        tracks, tracks_meta, recording_meta = read_from_csv(track_file, tracks_meta_file, recording_meta_file)
        combined_tracks.extend(tracks)
        combined_tracks_meta.extend(tracks_meta)
        combined_recording_meta.append(recording_meta)
    return {"tracks": combined_tracks, "tracks_meta": combined_tracks_meta, "recording_meta": combined_recording_meta}


# ==========================
# Saving functions
# ==========================
def save_tracks_to_npz(tracks, out_path):
    """
    Save tracks to npz files, one file per track
    :param tracks: List of tracks
    :param out_path: Output directory
    """
    os.makedirs(out_path, exist_ok=True)
    for track in tqdm(tracks, desc="Saving tracks"):
        np.savez(f"{out_path}/track_{track['recordingId']}_{track['trackId']}.npz", **track)
        # logger.info(f"Saved track {i+1}/{len(tracks)} to {out_path}/track_{track['recordingId']}_{track['trackId']}.npz")
    logger.info(f"Saved all {len(tracks)} tracks to {out_path}")


def save_tracks_meta(tracks_meta, recordings_meta, filename):
    """
    Save tracks meta and recording meta to a single csv file
    :param tracks_meta: List of tracks meta
    :param recordings_meta: List of recording meta
    :param filename: Output csv file
    :return: DataFrame of the saved csv file
    """
    df_tracks_meta = pd.DataFrame(tracks_meta)
    df_recording_meta = pd.DataFrame(recordings_meta)
    df = pd.merge(df_tracks_meta, df_recording_meta, on="recordingId", how="left")
    df["uid"] = df["recordingId"].astype(str) + "_" + df["trackId"].astype(str)
    # Make uid the first column
    cols = ["uid"] + [c for c in df.columns if c != "uid"]
    df = df[cols]
    df.to_csv(filename, index=False)
    logger.info(f"Saved tracks meta to {filename}")
    return df


if __name__ == "__main__":
    from dotenv import load_dotenv

    load_dotenv()
    IND_FOLDER = Path(os.getenv("IND_FOLDER"))
    DATA_FOLDER = Path("./data/inD/")

    recordings = read_all_recordings_from_csv(IND_FOLDER)
    save_tracks_to_npz(recordings["tracks"], DATA_FOLDER / "tracks")
    save_tracks_meta(recordings["tracks_meta"], recordings["recording_meta"], DATA_FOLDER / "tracks_meta.csv")

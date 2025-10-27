from pathlib import Path

import numpy as np
import pandas as pd
import torch
from loguru import logger
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset

# Paths (relative to repository root)
CAR_RESULT_DIR = Path("data/inD/car")
TRACKS_DIR = Path("data/inD/tracks")
TRACKS_META_CSV = Path("data/inD/tracks_meta.csv")
LABELS_CSV = CAR_RESULT_DIR / "car_labels.csv"


def load_car_traj_dataframe() -> pd.DataFrame:
    """generate dataframe of car trajectories with assigned cluster"""
    logger.info("Loading car trajectories metadata and labels...")
    df = pd.read_csv(TRACKS_META_CSV)
    df = df[df["class"] == "car"]
    df_labels = pd.read_csv(LABELS_CSV)

    df_merged = df.merge(
        df_labels[["uid", "cluster"]],
        on="uid",
        how="left",
    )
    df_merged = df_merged[df_merged["cluster"].notna()]
    logger.info(f"Loaded {len(df_merged)} car tracks with assigned global cluster")
    return df_merged


class CarTrajDataset(Dataset):
    def __init__(self, df: pd.DataFrame, config: dict, tracks_dir: Path = TRACKS_DIR):
        self.config = config
        self.tracks_dir = tracks_dir
        self.df = df.reset_index(drop=True)
        feature_keys = [
            "xCenter",
            "yCenter",
            "heading",
            "xVelocity",
            "yVelocity",
            "xAcceleration",
            "yAcceleration",
        ]

        self.feature_keys = config.get("feature_keys", feature_keys)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        track_path = self.tracks_dir / f"track_{row['uid']}.npz"
        with np.load(track_path, allow_pickle=False) as track:
            features = np.stack([track[k] for k in self.feature_keys], axis=-1).astype(np.float32)
            features = torch.from_numpy(features)

        return {
            "features": features,
            "length": features.shape[0],
            "cluster": torch.as_tensor(row["cluster"], dtype=torch.long),
            "uid": row["uid"],
        }


def pad_collate(pad_value=0.0):
    def collate_fn(batch):
        features = [b["features"] for b in batch]
        lengths = torch.tensor([f.size(0) for f in features], dtype=torch.long)
        padded = pad_sequence(features, batch_first=True, padding_value=pad_value)
        clusters = torch.stack([b["cluster"] for b in batch])
        uids = [b["uid"] for b in batch]
        mask = torch.arange(padded.size(1)).unsqueeze(0) < lengths.unsqueeze(1)
        return {
            "features": padded,
            "lengths": lengths,
            "clusters": clusters,
            "uid": uids,
            "mask": mask,
        }

    return collate_fn


def create_dataloader(dataset, batch_size, shuffle=True, pad_value=0.0):
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=pad_collate(pad_value=pad_value),
    )


if __name__ == "__main__":
    logger.info("Start")
    batch_size = 16
    df_car_traj = load_car_traj_dataframe()
    dataset = CarTrajDataset(df_car_traj, config={})
    dataloader = DataLoader(dataset, batch_size=batch_size, collate_fn=pad_collate())
    train_dataset, val_dataset = torch.utils.data.random_split(
        dataset, [int(0.8 * len(dataset)), len(dataset) - int(0.8 * len(dataset))]
    )
    train_dataloader = create_dataloader(train_dataset, batch_size=batch_size, shuffle=True)
    val_dataloader = create_dataloader(val_dataset, batch_size=batch_size, shuffle=True)
    logger.info(f"Number of training samples: {len(train_dataset)}")
    logger.info(f"Number of validation samples: {len(val_dataset)}")
    for batch in train_dataloader:
        logger.info(f"Batch features shape: {batch['features'].shape}")
        logger.info(f"Batch lengths: {batch['lengths']}")
        logger.info(f"Batch clusters: {batch['clusters']}")
        logger.info(f"Batch uids: {batch['uid']}")
        break  
    logger.info("End")

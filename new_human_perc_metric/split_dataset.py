import os
import shutil
import random
from pathlib import Path

def split_siamese_dataset(
    original_dir,
    reconstructed_dir,
    output_dir,
    train_ratio=0.8,
    seed=42
):
    random.seed(seed)

    original_dir = Path(original_dir)
    reconstructed_dir = Path(reconstructed_dir)
    output_dir = Path(output_dir)

    # cartelle di output
    train_orig = output_dir / "original" / "train"
    val_orig   = output_dir / "original" / "val"
    train_reco = output_dir / "reconstructed" / "train"
    val_reco   = output_dir / "reconstructed" / "val"

    train_orig.mkdir(parents=True, exist_ok=True)
    val_orig.mkdir(parents=True, exist_ok=True)
    train_reco.mkdir(parents=True, exist_ok=True)
    val_reco.mkdir(parents=True, exist_ok=True)

    # prendo i nomi dei file che esistono in entrambi i dataset
    orig_files = set(f.name for f in original_dir.iterdir() if f.is_file())
    reco_files = set(f.name for f in reconstructed_dir.iterdir() if f.is_file())
    common_files = sorted(list(orig_files & reco_files))

    # shuffle + split
    random.shuffle(common_files)
    split_idx = int(len(common_files) * train_ratio)
    train_files = common_files[:split_idx]
    val_files = common_files[split_idx:]

    # copia i file in entrambe le cartelle (originali + ricostruite)
    for fname in train_files:
        shutil.copy(original_dir / fname, train_orig / fname)
        shutil.copy(reconstructed_dir / fname, train_reco / fname)

    for fname in val_files:
        shutil.copy(original_dir / fname, val_orig / fname)
        shutil.copy(reconstructed_dir / fname, val_reco / fname)

    print(f"Totale coppie: {len(common_files)}")
    print(f"Train coppie: {len(train_files)} salvate in {output_dir/'train'}")
    print(f"Validation coppie: {len(val_files)} salvate in {output_dir/'validation'}")

if __name__ == "__main__":
    split_siamese_dataset(
        original_dir="Reconstructed_Dataset/dataset_joint/original",
        reconstructed_dir="Reconstructed_Dataset/dataset_joint/reconstructed",
        output_dir="dataset/",
        train_ratio=0.8,
        seed=123
    )


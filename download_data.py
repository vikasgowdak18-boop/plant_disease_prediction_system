"""
download_data.py
----------------
Automatically downloads the complete PlantVillage dataset (38 plant disease classes)
via `tensorflow_datasets` (`tfds.load('plant_village')` / official Mendeley archive)
and organizes it into:
    data/train/<class_name>/...  (80% of each class)
    data/val/<class_name>/...    (20% of each class)

No manual browser downloads required.
"""

import random
import shutil
from pathlib import Path
from PIL import Image
import tensorflow_datasets as tfds

SEED = 42
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


def find_extracted_plantvillage_dir() -> Path | None:
    """
    Locates the PlantVillage folder downloaded and extracted by TFDS under
    `~/tensorflow_datasets/downloads/extracted/*/Plant_leave_diseases_dataset_without_augmentation`.
    """
    tfds_extracted = Path.home() / "tensorflow_datasets" / "downloads" / "extracted"
    if not tfds_extracted.exists():
        return None
    for candidate in tfds_extracted.glob("*/Plant_leave_diseases_dataset_without_augmentation"):
        if candidate.is_dir():
            return candidate
    return None


def split_from_extracted_dir(source_dir: Path, train_dir: Path, val_dir: Path):
    """
    Splits all 38 plant disease classes (excluding `Background_without_leaves`)
    into `data/train` (80%) and `data/val` (20%) with class-wise subfolders.
    """
    rng = random.Random(SEED)
    class_dirs = sorted(
        d for d in source_dir.iterdir()
        if d.is_dir() and d.name != "Background_without_leaves"
    )

    if len(class_dirs) != 38:
        print(f"Warning: expected 38 plant disease classes, found {len(class_dirs)}.")

    train_saved = 0
    val_saved = 0

    for class_dir in class_dirs:
        class_name = class_dir.name
        images = sorted(
            p for p in class_dir.iterdir()
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        )
        rng.shuffle(images)

        # 80% train / 20% val stratified per class
        val_count = max(1, int(round(len(images) * 0.2)))
        val_images = images[:val_count]
        train_images = images[val_count:]

        (train_dir / class_name).mkdir(parents=True, exist_ok=True)
        (val_dir / class_name).mkdir(parents=True, exist_ok=True)

        for src in train_images:
            dst = train_dir / class_name / src.name
            if not dst.exists():
                shutil.copy2(src, dst)
            train_saved += 1

        for src in val_images:
            dst = val_dir / class_name / src.name
            if not dst.exists():
                shutil.copy2(src, dst)
            val_saved += 1

    print("\nDataset preparation complete!")
    print(f"  Classes:      {len(class_dirs)}")
    print(f"  Train images: {train_saved} -> {train_dir}")
    print(f"  Val images:   {val_saved} -> {val_dir}")


def main():
    base_dir = Path(__file__).resolve().parent
    train_dir = base_dir / "data" / "train"
    val_dir = base_dir / "data" / "val"
    train_dir.mkdir(parents=True, exist_ok=True)
    val_dir.mkdir(parents=True, exist_ok=True)

    # Check if TFDS already downloaded & extracted the raw PlantVillage folders
    extracted_dir = find_extracted_plantvillage_dir()
    if extracted_dir is not None:
        print(f"Found extracted PlantVillage dataset at: {extracted_dir}")
        split_from_extracted_dir(extracted_dir, train_dir, val_dir)
        return

    print("Downloading PlantVillage dataset via tensorflow_datasets...")
    try:
        dataset, info = tfds.load(
            "plant_village",
            split="train",
            with_info=True,
            as_supervised=True,
        )
    except Exception as exc:
        # On some Windows setups, TFDS downloads & extracts the archive before
        # its split generator fails; check if the extracted directory is now present.
        extracted_dir = find_extracted_plantvillage_dir()
        if extracted_dir is not None:
            print(f"TFDS post-extract fallback: using {extracted_dir}")
            split_from_extracted_dir(extracted_dir, train_dir, val_dir)
            return
        raise exc

    class_names = info.features["label"].names
    total_examples = info.splits["train"].num_examples
    print(f"Loaded {total_examples} images across {len(class_names)} classes.")

    for class_name in class_names:
        (train_dir / class_name).mkdir(parents=True, exist_ok=True)
        (val_dir / class_name).mkdir(parents=True, exist_ok=True)

    dataset = dataset.shuffle(buffer_size=4096, seed=SEED, reshuffle_each_iteration=False)
    class_counts = {name: 0 for name in class_names}
    train_saved = 0
    val_saved = 0

    for idx, (image_tensor, label_tensor) in enumerate(dataset, start=1):
        class_name = class_names[int(label_tensor.numpy())]
        count = class_counts[class_name]
        class_counts[class_name] += 1

        is_val = (count % 5 == 0)
        target_dir = val_dir if is_val else train_dir
        filepath = target_dir / class_name / f"{class_name}_{count:05d}.jpg"

        if not filepath.exists():
            img = Image.fromarray(image_tensor.numpy())
            if img.mode != "RGB":
                img = img.convert("RGB")
            img.save(filepath, format="JPEG", quality=95)

        if is_val:
            val_saved += 1
        else:
            train_saved += 1

        if idx % 5000 == 0 or idx == total_examples:
            print(f"Processed {idx}/{total_examples} images (train: {train_saved}, val: {val_saved})")

    print("\nDataset preparation complete!")
    print(f"  Classes:      {len(class_names)}")
    print(f"  Train images: {train_saved} -> {train_dir}")
    print(f"  Val images:   {val_saved} -> {val_dir}")


if __name__ == "__main__":
    main()

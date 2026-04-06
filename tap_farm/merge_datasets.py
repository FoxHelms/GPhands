"""Take paths to dataset directories and combine them into a merged directory


The script assumes that all datasets will have the same annotation format (YOLO26), class labels, and directory structure. 

This script is only responsible for selecting the correct number of images and their labels, and aggregating them into one directory. 

Usage:
    python merge_datasets.py -d datasets/dataset_1:100000 -d datasets/dataset_2 -o datasets/merged_directory

    each -d flag accepts a directory path with an optional :N suffix to limit the number of images.
    If no number is specified, all of the images in the directory are used. If the number is larger than the image count, all images are used.

"""

import argparse
import random
import shutil
from pathlib import Path

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SPLITS = ["train"]


def parse_dataset_spec(spec: str) -> tuple[Path, int | None]:
    if ":" in spec:
        path_str, count_str = spec.rsplit(":", 1)
        return Path(path_str), int(count_str)
    return Path(spec), None


def collect_images(split_dir: Path) -> list[Path]:
    images_dir = split_dir / "images"
    if not images_dir.exists():
        return []
    return sorted(p for p in images_dir.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS)


def main():
    parser = argparse.ArgumentParser(description="Merge YOLO datasets")
    parser.add_argument("-d", "--dataset", action="append", required=True,
                        help="Dataset path, optionally with :N to limit image count")
    parser.add_argument("-o", "--output", required=True, help="Output directory")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for sampling")
    args = parser.parse_args()

    random.seed(args.seed)
    output = Path(args.output)

    if output.exists():
        print(f"Error: output directory {output} already exists")
        return

    datasets = [parse_dataset_spec(spec) for spec in args.dataset]

    for i, (ds_path, limit) in enumerate(datasets):
        if not ds_path.exists():
            print(f"Error: dataset path {ds_path} does not exist")
            return
        limit_str = f" (limit {limit})" if limit else ""
        print(f"[{i}] {ds_path}{limit_str}")

    total_copied = 0
    ds_counts = [0] * len(datasets)

    for split in SPLITS:
        split_images = []

        for ds_idx, (ds_path, limit) in enumerate(datasets):
            split_dir = ds_path / split
            if not split_dir.exists():
                continue

            images = collect_images(split_dir)
            if not images:
                continue

            if limit is not None and limit < len(images):
                images = random.sample(images, limit)

            split_images.extend((ds_idx, img) for img in images)

        if not split_images:
            continue

        out_images = output / split / "images"
        out_labels = output / split / "labels"
        out_images.mkdir(parents=True)
        out_labels.mkdir(parents=True)

        n = len(split_images)
        for i, (ds_idx, img_path) in enumerate(split_images):
            pct = (i + 1) * 100 // n
            bar = f"\r[{'#' * (pct // 2)}{' ' * (50 - pct // 2)}] {i+1}/{n}"
            print(bar, end="", flush=True)
            prefix = f"ds{ds_idx}_"
            out_img = out_images / (prefix + img_path.name)
            shutil.copy2(img_path, out_img)

            label_path = img_path.parent.parent / "labels" / (img_path.stem + ".txt")
            if label_path.exists():
                out_lbl = out_labels / (prefix + label_path.name)
                shutil.copy2(label_path, out_lbl)

            ds_counts[ds_idx] += 1
            total_copied += 1
        print()

    print(f"Copied {total_copied} images to {output}")

    meta_path = output / "metadata.txt"
    with open(meta_path, "w") as f:
        for i, (ds_path, _) in enumerate(datasets):
            count = ds_counts[i]
            frac = count / total_copied if total_copied else 0
            f.write(f"[{i}] {ds_path.name}: {count}/{total_copied} ({frac:.1%})\n")
    print(f"Wrote {meta_path}")

    yaml_path = output / "data.yaml"
    existing_splits = [s for s in SPLITS if (output / s / "images").exists()]
    with open(yaml_path, "w") as f:
        f.write(f"path: {output.resolve()}\n")
        f.write("names:\n  0: hand\n")
        for s in existing_splits:
            f.write(f"{s}: {s}/images\n")
    print(f"Wrote {yaml_path}")


if __name__ == "__main__":
    main()

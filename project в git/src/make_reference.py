from __future__ import annotations

import argparse
import csv
import random
from pathlib import Path

from PIL import Image
from torchvision import datasets

from .data import CLASS_NAMES


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build a class-balanced CIFAR-10 FID reference set"
    )
    parser.add_argument("--data-dir", default="./data")
    parser.add_argument("--out-dir", default="./runs/exp2/eval/reference_3000")
    parser.add_argument("--classes", type=int, nargs="+", default=[3, 5, 7])
    parser.add_argument("--per-class", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("*.png"):
        old.unlink()

    dataset = datasets.CIFAR10(
        root=args.data_dir, train=False, download=True, transform=None
    )
    by_class: dict[int, list[int]] = {int(c): [] for c in args.classes}
    for idx, label in enumerate(dataset.targets):
        label = int(label)
        if label in by_class:
            by_class[label].append(idx)

    rng = random.Random(args.seed)
    rows: list[dict[str, object]] = []
    for class_id in args.classes:
        class_id = int(class_id)
        indices = list(by_class[class_id])
        rng.shuffle(indices)
        chosen = indices[: args.per_class]
        if len(chosen) < args.per_class:
            raise ValueError(
                f"Class {class_id}: requested {args.per_class}, found {len(chosen)}"
            )
        for i, test_index in enumerate(chosen):
            image = Image.fromarray(dataset.data[test_index])
            filename = f"class{class_id}_{i:05d}.png"
            image.save(out_dir / filename)
            rows.append({
                "filename": filename,
                "class_id": class_id,
                "class_name": CLASS_NAMES[class_id],
                "cifar_test_index": test_index,
            })

    with open(out_dir / "labels.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(f"Saved {len(rows)} reference images to: {out_dir}")
    for class_id in args.classes:
        print(f"  class {class_id} ({CLASS_NAMES[int(class_id)]}): {args.per_class}")


if __name__ == "__main__":
    main()

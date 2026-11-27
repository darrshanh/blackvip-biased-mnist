"""Generate the Colour-Biased MNIST image folders used by the notebook.

Adapted from the official BlackVIP repository (datasets/colour_biased_mnist).
Downloads MNIST and writes PNGs to:
    <data_root>/colour_biased_mnist/images_rho=0.8_ncl=9_rand=True/train/<label>/*.png
    <data_root>/colour_biased_mnist/images_rho=0.2_ncl=9_rand=True/test/<label>/*.png

Usage:  python data_prep/prepare_data.py --data-root data
"""
import argparse
from collections import defaultdict
from pathlib import Path

from colour_biased_mnist import ColourBiasedMNIST


def save_images(dataset, dest_dir):
    counter = defaultdict(int)
    for image, label, _ in dataset:
        out = Path(dest_dir) / str(label)
        out.mkdir(parents=True, exist_ok=True)
        image.save(out / f"{counter[label]}.png")
        counter[label] += 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default="data")
    args = ap.parse_args()
    root = Path(args.data_root) / "colour_biased_mnist"
    for train, rho, split in [(True, 0.8, "train"), (False, 0.2, "test")]:
        dest = root / f"images_rho={rho}_ncl=9_rand=True" / split
        if dest.exists():
            print(f"{dest} exists, skipping")
            continue
        ds = ColourBiasedMNIST(root=str(root), train=train, download=True,
                               data_label_correlation=rho, n_confusing_labels=9, randomize=True)
        save_images(ds, dest)
        print(f"wrote {dest}")


if __name__ == "__main__":
    main()

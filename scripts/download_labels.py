"""Download the VinDr-Mammo label CSV used with the Kaggle PNG release, and verify it.

The Kaggle PNG release contains images only. Its description points to this CSV in
the Mammo-FM repository on Hugging Face. We pin the repository revision and check
the SHA-256, so every run uses exactly the same labels.

Usage:
    python scripts/download_labels.py --out data/labels
"""
import argparse
import hashlib
import pathlib
import urllib.request

REVISION = "cf27bfb17a2ab5c028cf1a86216d11df75450e44"  # batmanLab/Mammo-FM
BASE = f"https://huggingface.co/batmanLab/Mammo-FM/resolve/{REVISION}/OOD_CSV/VinDr/"
FILES = {
    "vindr_detection_v1_folds.csv": "b8eced6127c30c8f7892cbd3f2e07bbf9d2740b0736e460691523d91cfe960c8",
}


def sha256(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/labels")
    args = ap.parse_args()
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, expected in FILES.items():
        dst = out / name
        if not dst.exists():
            print(f"downloading {name}")
            urllib.request.urlretrieve(BASE + name, dst)
        got = sha256(dst)
        status = "OK" if got == expected else f"MISMATCH (got {got})"
        print(f"{name}: sha256 {status}")
        if got != expected:
            raise SystemExit("Label file does not match the pinned version.")


if __name__ == "__main__":
    main()

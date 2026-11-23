"""Download the Sentinel-2 part of AI2-S2-NAIP (Hugging Face dataset ``allenai/s2-naip``).

    python -m s2naip.download --dest $S2NAIP

Fetches the ten ``sentinel2_<utm>/`` folders (20,308 tars, 24.97 TB, 19.3M tiles) and
``sentinel2.csv`` (41.6 GB: the scene id, hence the date, of every image of every tile), with the
layout of the repository, e.g. ``$S2NAIP/sentinel2_32610/32610_18_-217.tar``. Do not untar them:
the cleaning step reads the tars directly. Interrupted downloads resume.
"""
import argparse

from huggingface_hub import snapshot_download

REPO = "allenai/s2-naip"
ZONES = [str(z) for z in range(32610, 32620)]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dest", required=True)
    p.add_argument("--zones", default=",".join(ZONES), help="UTM zones (EPSG codes), comma-separated")
    p.add_argument("--workers", type=int, default=4, help="parallel downloads")
    args = p.parse_args()
    patterns = ["README.md", "sentinel2.csv"] + [f"sentinel2_{z}/*.tar" for z in args.zones.split(",")]
    snapshot_download(REPO, repo_type="dataset", local_dir=args.dest, allow_patterns=patterns,
                      max_workers=args.workers)


if __name__ == "__main__":
    main()

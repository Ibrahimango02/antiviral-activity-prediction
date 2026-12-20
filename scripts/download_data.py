"""Download the MoleculeNet HIV dataset.

The CSV is not committed to git. Keeping a download script instead of a
checked-in copy means the provenance of the data is explicit and the repo
stays small.

Source: the NCI Developmental Therapeutics Program AIDS antiviral screen,
packaged as a MoleculeNet benchmark and served from the public DeepChem
bucket. ~41k compounds, each tested for inhibition of HIV replication.
"""

from __future__ import annotations

import argparse
import pathlib
import sys
import urllib.request

URL = "https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/HIV.csv"
DEFAULT_DEST = pathlib.Path(__file__).resolve().parents[1] / "data" / "raw" / "HIV.csv"


def download(dest: pathlib.Path = DEFAULT_DEST, url: str = URL, force: bool = False) -> pathlib.Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and not force:
        print(f"already present: {dest} ({dest.stat().st_size / 1e6:.1f} MB)")
        return dest
    print(f"downloading {url}")
    request = urllib.request.Request(url, headers={"User-Agent": "python-urllib"})
    with urllib.request.urlopen(request, timeout=180) as response, open(dest, "wb") as handle:
        handle.write(response.read())
    print(f"saved: {dest} ({dest.stat().st_size / 1e6:.1f} MB)")
    return dest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dest", type=pathlib.Path, default=DEFAULT_DEST)
    parser.add_argument("--force", action="store_true", help="re-download even if present")
    args = parser.parse_args()
    try:
        download(args.dest, force=args.force)
    except Exception as exc:  # noqa: BLE001
        print(f"download failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc

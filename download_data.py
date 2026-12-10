"""Download and verify the original archives used to prepare both datasets."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
from pathlib import Path

import requests


ROOT = Path(__file__).resolve().parent
MIND_REVISION = "2115068f457b577f93a268fffe22373e45727d89"
MIND_BASE = f"https://huggingface.co/datasets/Recommenders/MIND/resolve/{MIND_REVISION}"
SOURCES = {
    "ml-1m.zip": (
        "https://files.grouplens.org/datasets/movielens/ml-1m.zip",
        "a6898adb50b9ca05aa231689da44c217cb524e7ebd39d264c56e2832f2c54e20",
    ),
    "MINDlarge_train.zip": (
        f"{MIND_BASE}/MINDlarge_train.zip?download=true",
        "7e7da0ecc45db1d8769eebf92301675e7af443b0d5266ac12b6e102bb8399233",
    ),
    "MINDlarge_dev.zip": (
        f"{MIND_BASE}/MINDlarge_dev.zip?download=true",
        "67b0437b48b6baee5655b6063a56d29edbcc92308fc0140555b0ae27263cf9e9",
    ),
}


def download(name):
    url, expected = SOURCES[name]
    target = ROOT / "archives" / name
    target.parent.mkdir(exist_ok=True)
    if target.is_file():
        with target.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() == expected:
                print(f"Verified local {name}: SHA256 {expected}", flush=True)
                return
    print(f"Downloading {name} from {url}", flush=True)
    temporary = target.with_suffix(".zip.part")
    digest = hashlib.sha256()
    with requests.get(url, timeout=(30, 120), stream=True) as response:
        if not response.ok:
            raise RuntimeError(f"{name}: HTTP {response.status_code}")
        with temporary.open("wb") as stream:
            for block in response.iter_content(1024**2):
                digest.update(block)
                stream.write(block)
    if digest.hexdigest() != expected:
        raise ValueError(f"{name}: unexpected SHA256 {digest.hexdigest()}")
    temporary.replace(target)
    print(f"{name}: {target.stat().st_size} bytes, SHA256 {expected}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archives", nargs="*", default=list(SOURCES))
    args = parser.parse_args()
    if any(name not in SOURCES for name in args.archives) or len(set(args.archives)) != len(args.archives):
        parser.error("Provide unique archive names from: " + ", ".join(SOURCES))
    with ThreadPoolExecutor(max_workers=2) as executor:
        list(executor.map(download, args.archives))


if __name__ == "__main__":
    main()

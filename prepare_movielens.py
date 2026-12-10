"""Run the CTR cells from ReChorus's MovieLens-1M notebook."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
from zipfile import ZipFile
from zoneinfo import ZoneInfo

import pandas as pd


ROOT = Path(__file__).resolve().parent
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--repo", type=Path, required=True)
args = parser.parse_args()
notebook = args.repo / "data/MovieLens_1M/MovieLens-1M.ipynb"
cells = json.loads(notebook.read_text(encoding="utf-8"))["cells"]
archive_path = ROOT / "archives/ml-1m.zip"
with archive_path.open("rb") as archive:
    checksum = hashlib.file_digest(archive, "sha256").hexdigest()
print(f"{archive_path.name} SHA256 {checksum}", flush=True)
if checksum != "a6898adb50b9ca05aa231689da44c217cb524e7ebd39d264c56e2832f2c54e20":
    raise ValueError("Unexpected MovieLens-1M archive")

raw = ROOT / "data/ml-1m"
raw.mkdir(parents=True, exist_ok=True)
with ZipFile(archive_path) as archive:
    for name in ("ratings.dat", "movies.dat"):
        with archive.open(f"ml-1m/{name}") as source, (raw / name).open("wb") as output:
            shutil.copyfileobj(source, output)

os.chdir(ROOT / "data")
scope = {"movie_timezone": ZoneInfo("Asia/Shanghai")}
for index in (0, 1, 4, 5, 6, 7, 8, 10, 11, 12, 13, 15, 16, 17):
    source = "".join(cells[index]["source"])
    if index == 0:
        source = source.replace("from tqdm.notebook import tqdm", "from tqdm import tqdm")
    elif index == 7:
        source = source.replace(
            "datetime.fromtimestamp(interactions[i][1])",
            "datetime.fromtimestamp(interactions[i][1], tz=movie_timezone).replace(tzinfo=None)",
        )
    elif index == 8:
        # The checked-in cell ends with a malformed, unused intermediate export.
        source = source.split('interaction_df.to_csv("interaction_5core.csv"')[0]
    elif index == 17:
        source = source.replace(
            "item_meta.movieId.isin(interaction_ctr.news_id.unique())",
            "item_meta.movieId.astype(str).isin(interaction_ctr.news_id.unique())",
        )
    print(f"ReChorus notebook cell {index}", flush=True)
    exec(compile(source, f"{notebook.name}:cell{index}", "exec"), scope)

for split in ("train", "dev", "test"):
    labels = pd.read_csv(ROOT / f"data/ML_1MCTR/{split}.csv", sep="\t", usecols=["label"]).label
    if set(labels.unique()) != {0, 1}:
        raise ValueError(f"{split}: both label classes are required")
    print(f"{split}: {len(labels):,} rows, {labels.sum():,} positives", flush=True)

"""Build ReChorus CTR data from the two labeled MIND-Large archives."""
from array import array
from collections import defaultdict
import csv
from datetime import datetime, timezone
from functools import lru_cache
import hashlib
from io import TextIOWrapper
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
HASHES = {
    "MINDlarge_train.zip": "7e7da0ecc45db1d8769eebf92301675e7af443b0d5266ac12b6e102bb8399233",
    "MINDlarge_dev.zip": "67b0437b48b6baee5655b6063a56d29edbcc92308fc0140555b0ae27263cf9e9",
}
COLUMNS = [
    "user_id", "item_id", "time", "label",
    "c_hour_c", "c_weekday_c", "c_period_c", "c_day_f",
]
PERIOD = (8, 8, 8, 8, 8, 0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7)


def archive_paths():
    paths = []
    for name, expected in HASHES.items():
        path = ROOT / "archives" / name
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != expected:
            raise ValueError(f"{name}: SHA256 mismatch")
        print(f"{name} SHA256 {digest}", flush=True)
        paths.append(path)
    return paths


def behaviors(paths):
    for path in paths:
        with ZipFile(path) as archive, TextIOWrapper(archive.open("behaviors.tsv"), encoding="utf-8") as rows:
            for row in rows:
                _, user, timestamp, _, impressions = row.rstrip("\r\n").split("\t")
                yield user, timestamp, impressions.split()


def positive_core(paths):
    users, items = {}, {}
    user_edges, item_edges = array("I"), array("I")
    for user, _, impressions in behaviors(paths):
        for token in impressions:
            if token.endswith("-1"):
                item = token[:-2]
                user_edges.append(users.setdefault(user, len(users)))
                item_edges.append(items.setdefault(item, len(items)))

    u = np.frombuffer(user_edges, np.uint32)
    i = np.frombuffer(item_edges, np.uint32)
    while True:
        keep_users = np.bincount(u, minlength=len(users)) >= 5
        keep_items = np.bincount(i, minlength=len(items)) >= 5
        keep_edges = keep_users[u] & keep_items[i]
        print(f"5-core: {keep_users.sum():,} users, {keep_items.sum():,} items, {keep_edges.sum():,} positive edges", flush=True)
        if keep_edges.all():
            break
        u, i = u[keep_edges], i[keep_edges]

    selected_users = sorted(key for key, index in users.items() if keep_users[index])
    selected_items = sorted(key for key, index in items.items() if keep_items[index])
    return dict(zip(selected_users, range(1, len(selected_users) + 1))), dict(zip(selected_items, range(1, len(selected_items) + 1)))


@lru_cache(maxsize=32768)
def time_features(timestamp):
    value = datetime.strptime(timestamp, "%m/%d/%Y %I:%M:%S %p")
    seconds = int(value.replace(tzinfo=timezone.utc).timestamp())
    return seconds, value.date().toordinal(), value.hour, value.weekday()


def stage_impressions(paths, users, items, staging):
    impressions_by_day = defaultdict(lambda: (array("I"), array("I")))
    files, writers = {}, {}
    try:
        for impression_id, (user, timestamp, impressions) in enumerate(behaviors(paths)):
            uid = users.get(user)
            if uid is None:
                continue
            entries = [(items.get(token[:-2]), token[-1]) for token in impressions]
            entries = [(iid, label) for iid, label in entries if iid is not None]
            if not entries:
                continue
            seconds, day, hour, weekday = time_features(timestamp)
            if day not in writers:
                files[day] = (staging / f"{day}.tsv").open("w", newline="", encoding="utf-8")
                writers[day] = csv.writer(files[day], delimiter="\t", lineterminator="\n")
            ids, times = impressions_by_day[day]
            ids.append(impression_id)
            times.append(seconds)
            writers[day].writerows(
                (uid, iid, seconds, label, hour, weekday, PERIOD[hour], day, impression_id)
                for iid, label in entries
            )
    finally:
        for stream in files.values():
            stream.close()
    return impressions_by_day


def save_splits(staging, days, output, user_count, item_count):
    start_day = min(days)
    train_users = np.zeros(user_count + 1, dtype=bool)
    train_items = np.zeros(item_count + 1, dtype=bool)
    holdout = [(np.asarray(ids), np.asarray(times)) for day, (ids, times) in days.items() if day > start_day + 5]
    holdout_ids = np.concatenate([ids for ids, _ in holdout])
    holdout_times = np.concatenate([times for _, times in holdout])
    order = np.lexsort((holdout_ids, holdout_times))
    is_test = np.zeros(int(holdout_ids.max()) + 1, dtype=bool)
    is_test[holdout_ids[order[len(order) // 2:]]] = True

    totals = {phase: [0, 0] for phase in ("train", "dev", "test")}
    for phase in totals:
        (output / f"{phase}.csv").write_text("\t".join(COLUMNS) + "\n", encoding="utf-8")

    def append(phase, frame):
        frame.to_csv(output / f"{phase}.csv", mode="a", sep="\t", columns=COLUMNS, header=False, index=False, lineterminator="\n")
        totals[phase][0] += len(frame)
        totals[phase][1] += int(frame.label.sum())

    dtypes = dict.fromkeys(COLUMNS + ["impression_id"], np.int32)
    for day in sorted(days):
        print(f"Writing day {day - start_day}: {len(days[day][0]):,} impressions", flush=True)
        for frame in pd.read_csv(staging / f"{day}.tsv", sep="\t", names=COLUMNS + ["impression_id"], dtype=dtypes, chunksize=250_000):
            frame["c_day_f"] -= start_day
            if day <= start_day + 5:
                train_users[frame.user_id] = True
                train_items[frame.item_id] = True
                append("train", frame)
            else:
                frame = frame.loc[train_users[frame.user_id] & train_items[frame.item_id]]
                test_mask = is_test[frame.impression_id]
                append("dev", frame.loc[~test_mask])
                append("test", frame.loc[test_mask])
    for phase, (size, positives) in totals.items():
        if not 0 < positives < size:
            raise ValueError(f"{phase}: expected both label classes, got {positives} positives out of {size}")
        print(f"{phase}: {size:,} rows, {positives:,} positives", flush=True)


def save_metadata(paths, items, output):
    # Prefer training metadata, then fill missing news IDs from the labeled dev archive.
    metadata = {}
    for path in paths:
        with ZipFile(path) as archive, TextIOWrapper(archive.open("news.tsv"), encoding="utf-8") as rows:
            for row in rows:
                item, category, subcategory, _ = row.split("\t", 3)
                if item in items:
                    metadata.setdefault(item, (category, subcategory))
    categories = {name: index for index, name in enumerate(sorted({value[0] for value in metadata.values()}), 1)}
    subcategories = {name: index for index, name in enumerate(sorted({value[1] for value in metadata.values()}), 1)}
    with (output / "item_meta.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
        writer.writerow(("item_id", "i_category_c", "i_subcategory_c"))
        for item, index in items.items():
            category, subcategory = metadata.get(item, (None, None))
            writer.writerow((index, categories.get(category, 0), subcategories.get(subcategory, 0)))
    print(f"Item metadata: {len(metadata):,} found, {len(items) - len(metadata):,} unknown", flush=True)


def main():
    paths = archive_paths()
    users, items = positive_core(paths)
    output = ROOT / "data/MINDCTR"
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="mind-impressions-", dir=ROOT / "data") as temp:
        staging = Path(temp)
        days = stage_impressions(paths, users, items, staging)
        save_splits(staging, days, output, len(users), len(items))
    save_metadata(paths, items, output)


if __name__ == "__main__":
    main()

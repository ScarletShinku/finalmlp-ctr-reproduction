"""Run the local ReChorus CTR entry point with array-backed data batches."""
import argparse
import json
import logging
import os
from pathlib import Path
import runpy
import sys

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, RandomSampler


FEATURE_DTYPES = {
    "user_id": np.int32, "item_id": np.int32, "label": np.int8,
    "c_day_f": np.int16, "c_hour_c": np.int8, "c_period_c": np.int8, "c_weekday_c": np.int8,
}
PHASES = ("train", "dev", "test")


def mapped_columns(folder, phase):
    source = folder / f"{phase}.csv"
    store = folder / "array-cache" / phase
    store.mkdir(parents=True, exist_ok=True)
    manifest = store / "source.json"
    stat = source.stat()
    fingerprint = [stat.st_size, stat.st_mtime_ns]
    paths = {key: store / f"{key}.npy" for key in FEATURE_DTYPES}
    if not (manifest.is_file() and json.loads(manifest.read_text()) == fingerprint and all(path.is_file() for path in paths.values())):
        logging.info("Building array cache from %s", source)
        manifest.unlink(missing_ok=True)
        with source.open("rb") as stream:
            rows = sum(block.count(b"\n") for block in iter(lambda: stream.read(8 * 1024**2), b"")) - 1
        columns = {
            key: np.lib.format.open_memmap(path, mode="w+", dtype=FEATURE_DTYPES[key], shape=(rows,))
            for key, path in paths.items()
        }
        offset = 0
        for frame in pd.read_csv(source, sep="\t", usecols=list(FEATURE_DTYPES), dtype=FEATURE_DTYPES, chunksize=250_000):
            end = offset + len(frame)
            for key, values in columns.items():
                values[offset:end] = frame[key].to_numpy()
            offset = end
        if offset != rows:
            raise ValueError(f"{phase}: expected {rows} rows, read {offset}")
        for values in columns.values():
            values.flush()
        manifest.write_text(json.dumps(fingerprint), encoding="utf-8")
    return {key: np.load(path, mmap_mode="r") for key, path in paths.items()}


def configure_ctr():
    from helpers.ContextReader import ContextReader
    from models.BaseContextModel import ContextCTRModel
    from helpers.CTRRunner import CTRRunner
    from utils import utils

    def read_context(self, args):
        self.sep, self.prefix, self.dataset = args.sep, args.path, args.dataset
        self.include_item_features = args.include_item_features
        self.include_user_features = args.include_user_features
        self.include_situation_features = args.include_situation_features
        self.folder = Path(args.path) / args.dataset
        if self.sep != "\t" or self.include_user_features:
            raise ValueError("This adapter expects tab-separated CTR files and no user metadata")
        self.arrays = {phase: mapped_columns(self.folder, phase) for phase in PHASES}
        self.situation_feature_names = sorted(key for key in FEATURE_DTYPES if key.startswith("c_")) if self.include_situation_features else []
        self.user_feature_names = []
        keys = ["user_id", "item_id", *self.situation_feature_names]
        self.feature_max = {key: int(max(data[key].max() for data in self.arrays.values())) + 1 for key in keys}
        self.n_users, self.n_items = self.feature_max["user_id"], self.feature_max["item_id"]
        metadata = pd.read_csv(self.folder / "item_meta.csv", sep=self.sep).set_index("item_id")
        self.item_feature_names = sorted(key for key in metadata if key.startswith("i_")) if self.include_item_features else []
        self.item_features = metadata[self.item_feature_names].to_dict(orient="index")
        self.feature_max.update({key: int(metadata[key].max()) + 1 for key in self.item_feature_names})
        for phase, columns in self.arrays.items():
            logging.info("%s: %d rows, %d positive", phase, len(columns["label"]), int(columns["label"].sum()))

    def corpus_state(self):
        return {key: value for key, value in vars(self).items() if key != "arrays"}

    def restore_corpus(self, state):
        vars(self).update(state)
        self.arrays = {phase: mapped_columns(self.folder, phase) for phase in PHASES}

    dataset_class = ContextCTRModel.Dataset
    original_collate = dataset_class.collate_batch

    def init_dataset(self, model, corpus, phase):
        self.model, self.corpus, self.phase = model, corpus, phase
        if corpus.user_feature_names:
            raise ValueError("This batch adapter supports the published CTR scripts without user metadata")
        self.data = corpus.arrays[phase]
        self.item_lookup = {
            key: np.zeros(corpus.n_items, dtype=np.int32) for key in corpus.item_feature_names
        }
        for item, features in corpus.item_features.items():
            if item < corpus.n_items:
                for key, lookup in self.item_lookup.items():
                    lookup[item] = features[key]

        sample = sorted({0, len(self) // 2, len(self) - 1})
        expected = original_collate(self, [self._get_feed_dict(index) for index in sample])
        actual = get_batch(self, sample)
        for key in expected:
            if isinstance(expected[key], torch.Tensor):
                torch.testing.assert_close(actual[key], expected[key].to(torch.int64))
            elif actual[key] != expected[key]:
                raise AssertionError(f"{phase} batch field mismatch: {key}")
        logging.info("Verified vectorized %s batch against ReChorus collation", phase)

    def get_batch(self, indices):
        indices = np.asarray(indices)
        items = self.data["item_id"][indices]
        fields = {
            "user_id": self.data["user_id"][indices],
            "item_id": items[:, None],
            "label": self.data["label"][indices, None],
        }
        for key in self.corpus.situation_feature_names:
            fields[key] = self.data[key][indices]
        for key, lookup in self.item_lookup.items():
            fields[key] = lookup[items, None]
        batch = {key: torch.as_tensor(value, dtype=torch.int64) for key, value in fields.items()}
        batch.update(batch_size=len(indices), phase=self.phase)
        return batch

    original_sampler = RandomSampler.__iter__
    original_format = utils.format_metric

    def sample_indices(self):
        count = len(self.data_source)
        if self.replacement or self.num_samples != count:
            yield from original_sampler(self)
            return
        generator = self.generator
        if generator is None:
            generator = torch.Generator().manual_seed(int(torch.empty((), dtype=torch.int64).random_().item()))
        permutation = torch.randperm(count, dtype=torch.int32, generator=generator)
        for chunk in permutation.split(65536):
            yield from chunk.tolist()

    @torch.no_grad()
    def predict(self, dataset, save_prediction=False):
        dataset.model.eval()
        dataset.model.phase = "eval"
        predictions = np.empty(len(dataset), dtype=np.float32)
        labels = dataset.data["label"]
        loader = DataLoader(dataset, batch_size=self.eval_batch_size, collate_fn=dataset.collate_batch)
        offset = 0
        for batch in loader:
            out = dataset.model(utils.batch_to_gpu(batch, dataset.model.device))
            scores = out["prediction"].cpu().numpy()
            predictions[offset:offset + len(scores)] = scores
            offset += len(scores)
        return predictions, labels

    def format_metric(metrics):
        if set(metrics) == {"AUC", "LOG_LOSS"}:
            return f"AUC:{metrics['AUC']:.8f}, LOG_LOSS:{metrics['LOG_LOSS']:.8f}"
        return original_format(metrics)

    ContextReader.__init__ = read_context
    ContextReader.__getstate__ = corpus_state
    ContextReader.__setstate__ = restore_corpus
    dataset_class.__init__ = init_dataset
    dataset_class.__getitems__ = get_batch
    dataset_class.collate_batch = lambda self, batch: batch
    RandomSampler.__iter__ = sample_indices
    CTRRunner.predict = predict
    utils.format_metric = format_metric


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--repo", type=Path, required=True)
    args, model_args = parser.parse_known_args()
    os.environ.setdefault("TQDM_DISABLE", "1")
    source = (args.repo / "src").resolve()
    sys.path.insert(0, str(source))
    sys.dont_write_bytecode = True
    torch.set_num_threads(2)
    print(f"Python {sys.version.split()[0]}, torch {torch.__version__}, pandas {pd.__version__}, numpy {np.__version__}", flush=True)
    print(f"CUDA available: {torch.cuda.is_available()}", flush=True)
    if "--gpu" in model_args and model_args[model_args.index("--gpu") + 1] and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    configure_ctr()
    sys.argv = [str(source / "main.py"), *model_args]
    runpy.run_path(sys.argv[0], run_name="__main__")


if __name__ == "__main__":
    main()

"""Run the six ReChorus CTR experiments and summarize completed evaluations."""
import argparse
import csv
from datetime import datetime
import json
from pathlib import Path
import re
import shlex
import subprocess
import sys


ROOT = Path(__file__).resolve().parent
CONFIGS = {
    "ML_1MCTR": ("CTR_ML1M.sh", 1024),
    "MINDCTR": ("CTR_MIND.sh", 16384),
}
MODELS = ("FinalMLP", "DeepFM", "DCN")
PHASES = {"dev": "Dev  ", "test": "Test "}


def summarize(run_dir):
    rows = []
    for dataset in CONFIGS:
        for model in MODELS:
            log_path = run_dir / f"{dataset}-{model}.log"
            log = log_path.read_text(encoding="utf-8", errors="replace") if log_path.is_file() else ""
            row = {"dataset": dataset, "model": model, "status": "pending"}
            if re.search(r"^-+ END:", log, re.MULTILINE):
                for phase, label in PHASES.items():
                    match = re.search(rf"{label}After Training: \(?(?:AUC:)([\d.]+), LOG_LOSS:([\d.]+)", log)
                    if match:
                        row[f"{phase}_auc"], row[f"{phase}_log_loss"] = match.groups()
                best = re.search(r"Best Iter\(dev\)=\s*(\d+)", log)
                if best and "dev_auc" in row and "test_auc" in row:
                    row.update(best_epoch=best[1], status="completed")
            if row["status"] == "pending" and log:
                row["status"] = "unfinished"
            rows.append(row)
    columns = ["dataset", "model", "status", "best_epoch", "dev_auc", "dev_log_loss", "test_auc", "test_log_loss"]
    with (run_dir / "metrics.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    return rows


def command_for(args, run_dir, dataset, model):
    script, batch_size = CONFIGS[dataset]
    for line in (args.repo / "docs/demo_scripts_results" / script).read_text(encoding="utf-8").splitlines():
        if line.startswith(f"python main.py --model_name {model} "):
            original = shlex.split(line)[2:]
            break
    else:
        raise ValueError(f"{script}: model {model} not found")
    options = dict(zip(original[::2], original[1::2], strict=True))
    stem = f"{dataset}-{model}"
    options.update({
        "--path": (ROOT / "data").as_posix(),
        "--epoch": str(args.epochs),
        "--early_stop": str(args.patience),
        "--random_seed": str(args.seed),
        "--num_workers": "0",
        "--batch_size": str(batch_size),
        "--eval_batch_size": "8192" if args.gpu else "4096",
        "--buffer": "0",
        "--regenerate": "1",
        "--gpu": args.gpu,
        "--main_metric": "AUC",
        "--save_final_results": "0",
        "--log_file": (run_dir / f"{stem}.log").as_posix(),
        "--model_path": (run_dir / f"{stem}.pt").as_posix(),
    })
    if model == "FinalMLP":
        options["--num_heads"] = "4"
    return [sys.executable, "-u", str(ROOT / "run_rechorus.py"), "--repo", str(args.repo), *(
        part for pair in options.items() for part in pair
    )]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--dataset", nargs="+", choices=CONFIGS, default=list(CONFIGS))
    parser.add_argument("--model", nargs="+", choices=MODELS, default=list(MODELS))
    parser.add_argument("--gpu", default="0")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--run-id", default=datetime.now().strftime("%Y%m%d-%H%M%S"))
    args = parser.parse_args()
    args.repo = args.repo.resolve(strict=True)
    run_dir = ROOT / "runs" / args.run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    with (run_dir / "commands.jsonl").open("a", encoding="utf-8", buffering=1) as commands:
        completed = {(row["dataset"], row["model"]) for row in summarize(run_dir) if row["status"] == "completed"}
        failed = False
        for dataset in args.dataset:
            for model in args.model:
                if (dataset, model) in completed:
                    continue
                stem = f"{dataset}-{model}"
                attempt = datetime.now().strftime("%Y%m%d-%H%M%S")
                for name in (f"{stem}.log", f"{stem}.console.log"):
                    log = run_dir / name
                    if log.exists():
                        log.rename(log.with_name(f"{log.stem}-{attempt}.previous.log"))
                command = command_for(args, run_dir, dataset, model)
                commands.write(json.dumps(command, ensure_ascii=False) + "\n")
                print(f"Starting {stem}", flush=True)
                with (run_dir / f"{stem}.console.log").open("wb") as output:
                    result = subprocess.run(command, cwd=ROOT, stdout=output, stderr=subprocess.STDOUT)
                row = next(row for row in summarize(run_dir) if (row["dataset"], row["model"]) == (dataset, model))
                print(row, flush=True)
                failed |= result.returncode != 0 or row["status"] != "completed"
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())

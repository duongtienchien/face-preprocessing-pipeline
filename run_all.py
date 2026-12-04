"""
Chay tat ca thuc nghiem (model x dataset x seed) va gom ket qua thanh bang.

Vi du:
    python run_all.py                                  # 3 model x 2 dataset x 3 seed, 15 epoch
    python run_all.py --models custom --seeds 42       # chay thu nhanh 1 model
    python run_all.py --epochs 1 --seeds 42            # test xem moi thu chay duoc khong
    python run_all.py --split-file splits.csv          # dung cach chia theo nguoi

Ket qua:
    results_summary/runs.csv     : tung lan chay
    results_summary/summary.md   : bang trung binh +- do lech chuan, chenh lech co DIP - khong DIP
    results_summary/logs/*.log   : log day du tung lan chay

Lan chay nao da co trong runs.csv (cung model/dataset/seed/epochs/split) se duoc bo qua,
nen neu may tat giua chung thi chi can chay lai dung lenh cu.
"""
import argparse
import csv
import os
import re
import statistics
import subprocess
import sys
import time

SCRIPTS = {
    "custom": "train.py",
    "mobilenet": "train_mobilenet.py",
    "minixception": "train_minixception.py",
}
NAMES = {"custom": "Custom CNN", "mobilenet": "MobileNetV2", "minixception": "Mini-Xception"}
OUT_DIR = "results_summary"
RUNS_CSV = os.path.join(OUT_DIR, "runs.csv")
FIELDS = ["model", "dataset", "seed", "epochs", "split", "test_acc", "test_f1", "minutes"]


def parse_metric(text, name):
    """Lay gia tri CUOI CUNG cua dong 'Test Accuracy: ...' / 'Test Macro F1: ...' (ho tro dang 71.36%)."""
    matches = re.findall(rf"{name}:\s*([0-9.]+)\s*(%?)", text)
    if not matches:
        return None
    value, pct = matches[-1]
    value = float(value)
    return value / 100 if pct else value


def load_runs():
    if not os.path.exists(RUNS_CSV):
        return []
    with open(RUNS_CSV, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def append_run(row):
    new_file = not os.path.exists(RUNS_CSV)
    with open(RUNS_CSV, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new_file:
            w.writeheader()
        w.writerow(row)


def run_one(model, dataset, seed, epochs, split_file):
    cmd = [sys.executable, SCRIPTS[model], "--dataset", dataset,
           "--epochs", str(epochs), "--seed", str(seed)]
    if split_file:
        cmd += ["--split-file", split_file]

    log_path = os.path.join(OUT_DIR, "logs", f"{model}_{dataset}_s{seed}.log")
    print(f"\n>>> {' '.join(cmd)}\n    log: {log_path}", flush=True)

    start = time.time()
    lines = []
    with open(log_path, "w", encoding="utf-8") as log:
        env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1")
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, encoding="utf-8", errors="replace", env=env)
        for line in proc.stdout:
            log.write(line)
            lines.append(line)
            if line.startswith(("Epoch", "Test", "Best")):
                print("    " + line.rstrip(), flush=True)
        proc.wait()
    minutes = (time.time() - start) / 60

    text = "".join(lines)
    if proc.returncode != 0:
        print(f"!!! LOI (exit {proc.returncode}). Xem log: {log_path}")
        print("".join(lines[-15:]))
        return None

    acc, f1 = parse_metric(text, "Test Accuracy"), parse_metric(text, "Test Macro F1")
    if acc is None or f1 is None:
        print(f"!!! Khong doc duoc ket qua tu log: {log_path}")
        return None

    return {"model": model, "dataset": dataset, "seed": seed, "epochs": epochs,
            "split": split_file or "random", "test_acc": f"{acc:.4f}",
            "test_f1": f"{f1:.4f}", "minutes": f"{minutes:.1f}"}


def fmt(values):
    if not values:
        return "-"
    mean = statistics.mean(values) * 100
    if len(values) == 1:
        return f"{mean:.2f}"
    return f"{mean:.2f} ± {statistics.stdev(values) * 100:.2f}"


def write_summary(runs, epochs, split):
    runs = [r for r in runs if int(r["epochs"]) == epochs and r["split"] == split]
    out = [f"# Ket qua thuc nghiem DIP vs khong DIP\n",
           f"- Epochs: {epochs} | Cach chia: {split} | Don vi: %, dang trung binh ± do lech chuan qua cac seed\n"]

    for metric, title in [("test_acc", "Accuracy"), ("test_f1", "Macro-F1")]:
        out.append(f"\n## {title}\n")
        out.append("| Model | So seed | Khong DIP | Co DIP | Chenh lech (Co - Khong) |")
        out.append("|---|---|---|---|---|")
        for model in SCRIPTS:
            vals = {d: [float(r[metric]) for r in runs if r["model"] == model and r["dataset"] == d]
                    for d in ("no_dip", "with_dip")}
            if not vals["no_dip"] and not vals["with_dip"]:
                continue
            # Chenh lech theo cap cung seed
            seeds_no = {int(r["seed"]): float(r[metric]) for r in runs
                        if r["model"] == model and r["dataset"] == "no_dip"}
            seeds_yes = {int(r["seed"]): float(r[metric]) for r in runs
                         if r["model"] == model and r["dataset"] == "with_dip"}
            diffs = [seeds_yes[s] - seeds_no[s] for s in sorted(seeds_no) if s in seeds_yes]
            diff = fmt(diffs)
            if diffs and not diff.startswith("-"):
                diff = "+" + diff
            n = len(diffs) or max(len(vals["no_dip"]), len(vals["with_dip"]))
            out.append(f"| {NAMES[model]} | {n} | {fmt(vals['no_dip'])} | {fmt(vals['with_dip'])} | {diff} |")

    out.append("\nGhi chu: neu |chenh lech| nho hon do lech chuan thi chua du bang chung ket luan DIP tot hon.\n")
    path = os.path.join(OUT_DIR, "summary.md")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(out))
    print("\n" + "\n".join(out))
    print(f"\nDa luu: {path} va {RUNS_CSV}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", choices=list(SCRIPTS), default=list(SCRIPTS))
    ap.add_argument("--datasets", nargs="+", choices=["no_dip", "with_dip"], default=["no_dip", "with_dip"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--split-file", default=None)
    args = ap.parse_args()

    os.makedirs(os.path.join(OUT_DIR, "logs"), exist_ok=True)
    split = args.split_file or "random"
    done = {(r["model"], r["dataset"], int(r["seed"]), int(r["epochs"]), r["split"]) for r in load_runs()}

    jobs = [(m, d, s) for s in args.seeds for m in args.models for d in args.datasets]
    print(f"Tong so lan chay: {len(jobs)} (bo qua {sum((m, d, s, args.epochs, split) in done for m, d, s in jobs)} lan da xong)")

    failed = []
    for i, (m, d, s) in enumerate(jobs, 1):
        if (m, d, s, args.epochs, split) in done:
            continue
        print(f"\n========== [{i}/{len(jobs)}] {NAMES[m]} | {d} | seed {s} ==========")
        row = run_one(m, d, s, args.epochs, args.split_file)
        if row:
            append_run(row)
        else:
            failed.append((m, d, s))

    write_summary(load_runs(), args.epochs, split)
    if failed:
        print("\nCac lan chay bi loi:", failed)
        sys.exit(1)


if __name__ == "__main__":
    main()

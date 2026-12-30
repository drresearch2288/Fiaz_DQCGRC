"""Runs the improved experiment, or continues it from the last save point.

    python run_all.py --mode trial --root /content/drive/MyDrive/DQCGRC
    python run_all.py --mode full  --root /content/drive/MyDrive/DQCGRC
    python run_all.py --mode full  --root ... --status      (only shows the progress)

Records downloaded by the first experiment (folder DQCGRC/full) are used again. Its results are not changed.
"""
import argparse
import json
import os
import shutil
import sys
import warnings

import torch

from config import get_config
from dqcgrc import dataset, report
from dqcgrc.experiment import MODELS, Lab, slug
from dqcgrc.store import load_json, log, save_json, set_log

warnings.filterwarnings("ignore", category=FutureWarning)


def status(cfg, out):
    done = 0
    for seed in cfg["seeds"]:
        for name in MODELS:
            ok = os.path.exists(os.path.join(out, "runs", f"{slug(name)}_seed{seed}.json"))
            done += ok
            print(("  finished  " if ok else "  to do     ") + f"{name}, seed {seed}")
    print(f"{done} of {len(cfg['seeds']) * len(MODELS)} model runs finished")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["trial", "full"], required=True)
    ap.add_argument("--root", required=True, help="the same Google Drive folder as in the first experiment")
    ap.add_argument("--status", action="store_true")
    a = ap.parse_args()
    cfg = get_config(a.mode)
    records, out = os.path.join(a.root, "full"), os.path.join(a.root, f"improved_{a.mode}")
    os.makedirs(records, exist_ok=True)
    os.makedirs(out, exist_ok=True)
    if a.status:
        return status(cfg, out)
    set_log(os.path.join(out, "log.txt"))

    # Results made with different settings must never be mixed.
    saved, now = load_json(os.path.join(out, "config.json")), json.loads(json.dumps(cfg))
    if saved and saved != now:
        sys.exit(f"The settings {[k for k in now if saved.get(k) != now[k]]} changed since this run began. Put them back.")
    save_json(os.path.join(out, "config.json"), now)

    log("=" * 20, f"improved {a.mode} run started or continued on", torch.cuda.get_device_name() if torch.cuda.is_available() else "CPU")
    if not torch.cuda.is_available():
        log("WARNING: no GPU. In Colab choose Runtime > Change runtime type > T4 GPU.")
    dataset.prepare(cfg, records)
    log("Step 3: loading the saved records")
    data = dataset.load_all(cfg, records, out)
    report.dataset_table(cfg, data, out)
    lab = Lab(cfg, data, out)
    log("Step 4: training and testing", len(MODELS), "models with", len(cfg["seeds"]), "seed(s)")
    for seed in cfg["seeds"]:
        for name in MODELS:
            lab.model(name, seed)
    log("Step 5: writing tables and figures")
    report.result_tables(cfg, out)
    report.figures(cfg, lab, out)
    zip_to, tmp = os.path.join(a.root, f"DQCGRC_improved_results_{a.mode}"), os.path.join(out, "_send")
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp)
    for d in ("results", "figures", "runs"):
        shutil.copytree(os.path.join(out, d), os.path.join(tmp, d))
    for f in ("config.json", "log.txt"):
        shutil.copy(os.path.join(out, f), tmp)
    shutil.make_archive(zip_to, "zip", tmp)
    shutil.rmtree(tmp)
    log("ALL FINISHED. Send this file back:", zip_to + ".zip")


if __name__ == "__main__":
    try:
        main()
    except dataset.DownloadError as e:
        log("DOWNLOAD PROBLEM:", e)
        log("Everything finished so far is saved. Wait a few minutes and run the same command again.")
        sys.exit(1)

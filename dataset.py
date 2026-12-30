"""Finding, downloading, cleaning and splitting the ECG records.

Raw files are never kept: each block of records is downloaded, processed and saved
to Google Drive as one small file. After a stop, finished blocks are skipped."""
import io
import json
import os
import threading
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

import numpy as np
import pandas as pd
import requests

from . import labels, signal_tools as st
from .store import load_npz, log, save_csv, save_npz

S3 = "https://physionet-open.s3.amazonaws.com/"
PTB = S3 + "ptb-xl/1.0.3/"
ARR = S3 + "ecg-arrhythmia/1.0.0/"
CH = "https://physionet.org/files/challenge-2021/1.0.3/training/"
# In the Chapman-Shaoxing-Ningbo release, JS00001-JS10646 are Chapman-Shaoxing
# and higher numbers are Ningbo.
LAST_CHAPMAN = 10646
TASK_OF = {"ptbxl": 0, "chapman": 1}          # every other source belongs to task 2


class DownloadError(RuntimeError):
    pass


_LOCAL = threading.local()


def fetch(url, tries=8):
    """File content, or None if it does not exist. One connection per thread is kept open."""
    if not hasattr(_LOCAL, "s"):
        _LOCAL.s = requests.Session()
        _LOCAL.s.headers["User-Agent"] = "ecg-research-script"
    err = None
    for i in range(tries):
        try:
            r = _LOCAL.s.get(url, timeout=60)
            if r.status_code == 404:
                return None
            r.raise_for_status()
            return r.content
        except requests.RequestException as e:      # time-outs, resets, busy server
            err = e
        time.sleep(min(60, 2 ** i))
    raise DownloadError(f"{url}: {err}")


# ------------------------------------------------------------------ index
COLS = ["rid", "source", "url", "fs", "n", "label", "patient", "scale"]


def _index_ptbxl():
    df = pd.read_csv(io.BytesIO(fetch(PTB + "ptbxl_database.csv")))
    return pd.DataFrame(dict(
        rid=["ptbxl_%05d" % i for i in df.ecg_id], source="ptbxl",
        url=PTB + df.filename_hr, fs=500, n=5000,
        label=[labels.from_ptbxl(s) for s in df.scp_codes],
        patient=["ptbxl_p%d" % p for p in df.patient_id], scale=""))[COLS]


def _index_dir(url, source, pool):
    """Reads RECORDS and every header in one folder. None if the folder does not exist."""
    rec = fetch(url + "RECORDS")
    if rec is None:
        return None
    names = [x.strip() for x in rec.decode().split() if x.strip()]

    def one(name):
        h = fetch(url + name + ".hea")
        if h is None:
            return None
        try:
            p = st.parse_header(h.decode("utf-8", "replace"))
        except Exception:
            return None
        return dict(rid=f"{source}_{name}", source=source, url=url + name, fs=p["fs"],
                    n=p["n"], label=labels.from_snomed(p["dx"]), patient=f"{source}_{name}",
                    scale=json.dumps([p["gain"], p["base"]]))

    rows = [r for r in pool.map(one, names) if r]
    return pd.DataFrame(rows, columns=COLS)


def _index_folders(folders, source, part_dir, threads):
    out = []
    with ThreadPoolExecutor(threads) as pool:
        step = 10
        for s in range(0, len(folders), step):
            part = os.path.join(part_dir, f"{source}_{s:04d}.csv")
            if not os.path.exists(part):
                got = [_index_dir(u, source, pool) for u in folders[s: s + step]]
                got = [g for g in got if g is not None and len(g)]
                save_csv(part, pd.concat(got) if got else pd.DataFrame(columns=COLS))
                log(f"  labels read: {source}, folder {min(s + step, len(folders))}/{len(folders)}")
            out.append(pd.read_csv(part))
    return pd.concat(out, ignore_index=True)


def _challenge_groups(source, limit):
    out = []
    while limit is None or len(out) < limit:
        u = f"{CH}{source}/g{len(out) + 1}/"
        if fetch(u + "RECORDS") is None:
            break
        out.append(u)
    return out


def build_index(cfg, root):
    path = os.path.join(root, "index.csv")
    if os.path.exists(path):
        return pd.read_csv(path)
    parts = os.path.join(root, "index_parts")
    log("Step 1: reading the labels of all records")
    dfs = [_index_ptbxl()]

    dirs = [d for d in fetch(ARR + "RECORDS").decode().split() if d]
    dirs = [ARR + d for d in dirs]
    # Folders hold about 100 consecutive records, so the first 10,646 IDs end near folder 107.
    first = {u: int(fetch(u + "RECORDS").decode().split()[0][2:]) for u in dirs[95:125]}
    cut = max(i for i, u in enumerate(dirs) if u in first and first[u] <= LAST_CHAPMAN) + 1
    rng = np.random.default_rng(cfg["split_seed"])

    def some(lst, k):
        return lst if k is None or k >= len(lst) else [lst[i] for i in sorted(rng.choice(len(lst), k, False))]

    js = _index_folders(some(dirs[:cut], cfg["chapman_dirs"]) + some(dirs[cut:], cfg["ningbo_dirs"]),
                        "js", parts, cfg["download_threads"])
    num = js.rid.str.extract(r"JS(\d+)")[0].astype(int)
    js["source"] = np.where(num <= LAST_CHAPMAN, "chapman", "ningbo")
    js["rid"] = js.source + "_" + js.rid.str.split("_").str[-1]
    js["patient"] = js.rid
    dfs.append(js)

    for src in cfg["challenge_sources"]:
        folders = _challenge_groups(src, cfg["challenge_groups"])
        if not folders:
            raise DownloadError(f"No folders found for {src} on physionet.org")
        dfs.append(_index_folders(folders, src, parts, cfg["physionet_threads"]))

    df = pd.concat(dfs, ignore_index=True)
    df["task"] = df.source.map(TASK_OF).fillna(2).astype(int)
    save_csv(path, df)
    return df


def choose_records(cfg, df):
    """Labelled records only; the trial also limits the number per task."""
    df = df[df.label >= 0]
    cap = cfg["max_records_per_task"]
    if cap:
        keep = []
        for _, g in df.groupby("task"):
            frac = min(1.0, cap / len(g))
            keep += [c.sample(max(min(len(c), 40), int(round(frac * len(c)))), random_state=cfg["split_seed"])
                     for _, c in g.groupby("label")]
        df = pd.concat(keep)
    return df.sort_values(["task", "source", "rid"]).reset_index(drop=True)


# ------------------------------------------------------------------ download + process
def _get_raw(row):
    if row.source == "ptbxl":
        return "dat", fetch(row.url + ".dat"), dict(fs=500.0)
    gain, base = json.loads(row.scale)
    return "mat", fetch(row.url + ".mat"), dict(fs=float(row.fs), gain=gain, base=base)


def _work(a):
    try:
        return st.process(*a)
    except Exception:
        return None


def prepare(cfg, root):
    index = build_index(cfg, root)
    use = choose_records(cfg, index)
    log("Step 2: downloading and cleaning", len(use), "labelled records")
    jobs = []
    for src, g in use.groupby("source", sort=False):
        for s in range(0, len(g), cfg["shard_size"]):
            jobs.append((src, s // cfg["shard_size"], g.iloc[s: s + cfg["shard_size"]]))
    path = lambda src, i: os.path.join(root, "processed", src, f"block_{i:04d}.npz")
    todo = [j for j in jobs if not os.path.exists(path(j[0], j[1]))]
    log(f"  blocks already saved: {len(jobs) - len(todo)} of {len(jobs)}")
    if not todo:
        return
    t0 = time.time()
    with ProcessPoolExecutor(os.cpu_count()) as cpu:
        for k, (src, i, g) in enumerate(todo):
            on_physionet = src in cfg["challenge_sources"]
            with ThreadPoolExecutor(cfg["physionet_threads" if on_physionet else "download_threads"]) as net:
                raws = list(net.map(_get_raw, g.itertuples()))
            res = list(cpu.map(_work, [(r, kind, h, cfg) for kind, r, h in raws if r is not None], chunksize=8))
            rows = [w for w, r in zip(g.itertuples(), raws) if r[1] is not None]
            ok = [(w, r) for w, r in zip(rows, res) if r is not None]
            if len(ok) < 0.5 * len(g):
                raise RuntimeError(f"Fewer than half of the records in {src} block {i} could be read.")
            save_npz(path(src, i),
                     feat=np.stack([r[0] for _, r in ok]), nb=np.array([r[1] for _, r in ok], np.int16),
                     sig=np.stack([r[2] for _, r in ok]), digest=np.array([r[3] for _, r in ok]),
                     rid=np.array([w.rid for w, _ in ok]), patient=np.array([str(w.patient) for w, _ in ok]),
                     label=np.array([w.label for w, _ in ok], np.int64),
                     task=np.array([w.task for w, _ in ok], np.int64), wanted=np.array(len(g)))
            left = (time.time() - t0) / (k + 1) * (len(todo) - k - 1) / 60
            log(f"  saved {src} block {i} ({len(ok)}/{len(g)} usable), about {left:.0f} min left")


# ------------------------------------------------------------------ load, split, beats
PARTS = {"train": 0, "validation": 1, "test": 2}


def _beats(a):
    try:
        return st.beat_table(*a)
    except Exception:
        return st.beat_table(np.zeros_like(a[0]), a[1])


def load_all(cfg, root, out):
    """All usable records in memory: signal, heartbeat positions, rhythm values, label, task and part."""
    path = os.path.join(out, "beats.npz")
    use = choose_records(cfg, pd.read_csv(os.path.join(root, "index.csv")))
    keys, parts = ("sig", "digest", "rid", "patient", "label", "task"), []
    for src, g in use.groupby("source", sort=False):
        for i in range(int(np.ceil(len(g) / cfg["shard_size"]))):
            p = os.path.join(root, "processed", src, f"block_{i:04d}.npz")
            try:
                with np.load(p, allow_pickle=False) as z:
                    parts.append({k: z[k] for k in keys})
            except Exception:
                if os.path.exists(p):
                    os.remove(p)
                raise RuntimeError(f"{p} was damaged and has been removed. Run the program again.")
    d = {k: np.concatenate([p.pop(k) for p in parts]) for k in keys}
    _, firsts = np.unique(d["digest"], return_index=True)      # the same recording in two sources is used once
    keep = np.sort(firsts)
    n_dup = len(d["digest"]) - len(keep)
    d = {k: v[keep] for k, v in d.items()}

    # The split is a fixed list that comes with the program (see README, "Test records").
    split = pd.read_csv(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "split.csv.gz"))
    part = pd.Series(split.part.map(PARTS).to_numpy(), index=split.rid).reindex(d["rid"])
    d["part"] = part.fillna(-1).astype(int).to_numpy()         # a record that is not in the list is not used
    if (d["part"] < 0).mean() > 0.02:
        raise RuntimeError("The saved records do not match split.csv.gz.")
    if cfg["use_per_task"]:
        rng, keep = np.random.default_rng(0), []
        for t in np.unique(d["task"]):
            for p in range(3):
                for c in np.unique(d["label"]):
                    i = np.flatnonzero((d["task"] == t) & (d["part"] == p) & (d["label"] == c))
                    keep.append(rng.permutation(i)[: max(12, cfg["use_per_task"] // 4 // (1 if p == 0 else 4))])
        keep = np.sort(np.concatenate(keep))
        d = {k: v[keep] for k, v in d.items()}
    b = load_npz(path)
    if b is None or not np.array_equal(b["rid"], d["rid"]):
        log("  finding the heartbeats")
        with ProcessPoolExecutor(os.cpu_count()) as cpu:
            r = list(cpu.map(_beats, [(s, cfg["beats"]) for s in d["sig"]], chunksize=200))
        b = dict(rid=d["rid"], pos=np.stack([x[0] for x in r]), rhythm=np.stack([x[1] for x in r]), nb=np.array([x[2] for x in r]))
        save_npz(path, **b)
    d.update(pos=b["pos"], rhythm=b["rhythm"], nb=b["nb"], n_duplicates=n_dup)
    return d

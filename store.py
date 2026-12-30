"""Safe saving. A file is written under a temporary name and then renamed, so that
a Colab stop in the middle of a save can never leave a half-written checkpoint."""
import json
import os
import time

import joblib
import numpy as np
import torch

_LOG = None


def set_log(path):
    global _LOG
    _LOG = path


def log(*a):
    line = time.strftime("[%Y-%m-%d %H:%M:%S] ") + " ".join(str(x) for x in a)
    print(line, flush=True)
    if _LOG:
        with open(_LOG, "a") as f:
            f.write(line + "\n")


def _atomic(path, write):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        write(f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _plain(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, np.generic):
        return o.item()
    raise TypeError(type(o))


def save_json(path, obj):
    _atomic(path, lambda f: f.write(json.dumps(obj, indent=1, default=_plain).encode()))


def load_json(path):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def save_npz(path, **arrays):
    _atomic(path, lambda f: np.savez(f, **arrays))


def load_npz(path):
    """Returns None if the file is missing or unreadable; the step is then redone."""
    try:
        with np.load(path, allow_pickle=False) as z:
            return {k: z[k] for k in z.files}
    except Exception:
        return None


def save_torch(path, obj):
    _atomic(path, lambda f: torch.save(obj, f))


def load_torch(path):
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except Exception:
        return None


def save_model(path, obj):
    _atomic(path, lambda f: joblib.dump(obj, f, compress=3))


def load_model(path):
    try:
        return joblib.load(path)
    except Exception:
        return None


def save_csv(path, df):
    _atomic(path, lambda f: f.write(df.to_csv(index=False).encode()))

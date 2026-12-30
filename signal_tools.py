"""One raw record in, beat features and a 100 Hz signal out."""
import hashlib
import io
import re

import numpy as np
import pywt
from scipy.io import loadmat
from scipy.ndimage import uniform_filter1d
from scipy.signal import butter, find_peaks, resample_poly, sosfiltfilt

N_LEAD, N_PER_LEAD, N_RHYTHM = 12, 60, 4
N_FEAT = N_LEAD * N_PER_LEAD + N_RHYTHM      # 720 morphology + 4 rhythm (RR) values


def parse_header(text):
    lines = [x for x in text.splitlines() if x.strip()]
    first = lines[0].split()
    nsig, fs, n = int(first[1]), float(first[2].split("/")[0]), int(first[3])
    gain, base = [], []
    for ln in lines[1:1 + nsig]:
        f = ln.split()
        m = re.match(r"([-\d.eE]+)(?:\(([-\d]+)\))?", f[2])
        g = float(m.group(1)) or 1000.0
        gain.append(g)
        base.append(float(m.group(2)) if m.group(2) else float(f[4]))
    dx = ""
    for ln in lines:
        m = re.match(r"#\s*Dx:\s*(.*)", ln)
        if m:
            dx = m.group(1)
    return dict(nsig=nsig, fs=fs, n=n, gain=gain, base=base, dx=dx.split(","))


def decode(raw, kind, head):
    if kind == "dat":                       # PTB-XL: 16-bit, 1000 units per mV
        return np.frombuffer(raw, "<i2").reshape(-1, 12).T.astype(np.float32) / 1000.0
    x = loadmat(io.BytesIO(raw))["val"].astype(np.float32)
    g = np.asarray(head["gain"], np.float32)[:, None]
    b = np.asarray(head["base"], np.float32)[:, None]
    return (x - b) / g


def find_beats(x, fs):
    """Pan-Tompkins steps on all leads together."""
    sos = butter(2, [5, 15], "bandpass", fs=fs, output="sos")
    d = np.gradient(sosfiltfilt(sos, x, axis=1), axis=1)
    e = uniform_filter1d((d ** 2).sum(0), max(3, int(0.12 * fs)))
    thr = 0.25 * np.percentile(e, 98)
    pk, _ = find_peaks(e, height=thr, distance=int(0.25 * fs))
    return pk


def _moments(b):
    mu = b.mean(-1, keepdims=True)
    sd = b.std(-1, keepdims=True) + 1e-6
    z = (b - mu) / sd
    return np.concatenate([mu, sd ** 2, (z ** 3).mean(-1, keepdims=True),
                           (z ** 4).mean(-1, keepdims=True)], -1)


def beat_features(beats):
    """(n, 12, 360) -> (n, 12, 60): 4 moments, 46 wavelet coefficients, 10 detail statistics."""
    a4, d4, d3, d2, d1 = pywt.wavedec(beats, "db4", mode="periodization", level=4, axis=-1)
    stats = [f(d) for d in (d3, d2, d1)
             for f in (lambda v: v.std(-1), lambda v: np.abs(v).mean(-1), lambda v: np.abs(v).max(-1))]
    stats.append(np.ptp(beats, axis=-1))
    return np.concatenate([_moments(beats), a4, d4, np.stack(stats, -1)], -1)


def process(raw, kind, head, cfg):
    """Returns (features, n_beats, signal_100Hz, hash) or None if the record is unusable."""
    x = np.nan_to_num(decode(raw, kind, head))
    fs = head["fs"]
    x = x[:, : int(cfg["seconds"] * fs)]
    if x.shape[0] != 12 or x.shape[1] < 4 * fs:
        return None
    sos = butter(2, [0.5, 40], "bandpass", fs=fs, output="sos")
    x = sosfiltfilt(sos, x, axis=1).astype(np.float32)
    scale = np.median(x.std(1))
    if not np.isfinite(scale) or scale < 1e-4:
        return None
    x = np.clip(x / scale, -20, 20)

    lo = resample_poly(x, cfg["fs_cnn"], int(fs), axis=1).astype(np.float32)
    n = cfg["fs_cnn"] * cfg["seconds"]
    sig = np.zeros((12, n), np.float32)
    sig[:, : min(n, lo.shape[1])] = lo[:, :n]

    r = find_beats(x, fs)
    if len(r) < 3:
        return None
    rr = np.diff(r) / fs
    med = np.median(rr)
    a, b = int(0.25 * fs), int(0.45 * fs)
    wins, rhythm = [], []
    for i in range(len(r)):
        if r[i] - a < 0 or r[i] + b > x.shape[1]:
            continue
        pre = rr[i - 1] if i > 0 else med
        post = rr[i] if i < len(rr) else med
        near = rr[max(0, i - 3): i + 3]
        wins.append(x[:, r[i] - a: r[i] + b])
        rhythm.append([med, pre / med - 1, post / med - 1, near.std() / med])
        if len(wins) == cfg["max_beats"]:
            break
    if len(wins) < 2:
        return None
    w = np.stack(wins)
    pos = np.linspace(0, w.shape[-1] - 1, cfg["beat_len"])
    i0 = np.minimum(pos.astype(int), w.shape[-1] - 2)
    fr = (pos - i0).astype(np.float32)
    beats = w[..., i0] * (1 - fr) + w[..., i0 + 1] * fr
    f = beat_features(beats).reshape(len(w), -1)
    f = np.concatenate([f, np.asarray(rhythm)], 1).astype(np.float32)
    out = np.zeros((cfg["max_beats"], N_FEAT), np.float16)
    out[: len(w)] = np.clip(np.nan_to_num(f), -1e4, 1e4)
    digest = hashlib.md5(np.round(sig, 2).tobytes()).hexdigest()
    return out, len(w), sig.astype(np.float16), digest


def beat_table(sig, max_beats):
    """From the saved 100 Hz signal: position of every heartbeat and six rhythm and shape values per beat:
    the median RR interval, the interval before and after, the local RR spread, and the beat's
    correlation with and size against the median beat of the record."""
    x, fs = sig.astype(np.float32), 100
    on = np.flatnonzero(np.abs(x).sum(0) > 0)
    n = on[-1] + 1 if len(on) else x.shape[1]
    try:
        r = find_beats(x[:, :n], fs)[:max_beats]
    except ValueError:
        r = np.array([], int)
    if len(r) < 2:                       # no clear beats: ten evenly spaced positions instead
        r = np.linspace(50, max(n - 50, 60), 10).astype(int)
    rr = np.diff(r) / fs
    med = np.median(rr)
    pre, post = np.r_[med, rr], np.r_[rr, med]
    near = np.array([rr[max(0, i - 3): i + 3].std() for i in range(len(r))]) / med
    w = np.pad(x, ((0, 0), (25, 45)))
    w = np.stack([w[:, p: p + 70] for p in r])
    typical = np.median(w, 0)
    f = w.reshape(len(w), -1)
    f, g = f - f.mean(1, keepdims=True), typical.ravel() - typical.mean()
    cor = (f @ g) / (np.linalg.norm(f, axis=1) * np.linalg.norm(g) + 1e-6)
    size = np.log((np.abs(f).mean(1) + 1e-3) / (np.abs(g).mean() + 1e-3))
    v = np.stack([np.full(len(r), med), pre / med - 1, post / med - 1, near, cor, size], 1)
    pos, rhythm = np.zeros(max_beats, np.int64), np.zeros((max_beats, 6), np.float32)
    pos[: len(r)], rhythm[: len(r)] = r, np.clip(np.nan_to_num(v), -5, 5)
    return pos, rhythm, len(r)

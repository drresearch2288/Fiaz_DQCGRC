"""Training of every model, with a save point after each epoch and each finished step."""
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import qaoa
from .models import CNN, DQNet
from .scores import classify_scores, summarise
from .store import load_json, load_npz, load_torch, log, save_json, save_npz, save_torch

DQ = dict(net="dq", graph="multi", reservoir=True, memory=True, distill=True)
# Networks that are trained. "memory" keeps 500 earlier records, "distill" also keeps the model's own earlier
# answers for them (dark experience replay, Buzzega et al., 2020).
NETWORKS = {
    "dqcgrc": DQ,
    "no_reservoir": dict(DQ, reservoir=False),
    "single_graph": dict(DQ, graph="single"),
    "no_graph": dict(DQ, graph="none"),
    "no_distill": dict(DQ, distill=False),
    "no_memory": dict(DQ, memory=False, distill=False),
    "dq_joint": dict(DQ, memory=False, distill=False, joint=True),
    "cnn_finetune": dict(net="cnn"),
    "cnn_er": dict(net="cnn", memory=True),
    "cnn_der": dict(net="cnn", memory=True, distill=True),
    "cnn_ewc": dict(net="cnn", ewc=True),
    "cnn_joint": dict(net="cnn", joint=True),
}
# name in the tables: (network, feature selector, read-out). "head" is the network's own output layer.
MODELS = {
    "DQCGRC (improved)": ("dqcgrc", "qaoa", "ridge"),
    "No reservoir": ("no_reservoir", "qaoa", "ridge"),
    "Single-resolution graph": ("single_graph", "qaoa", "ridge"),
    "No graph": ("no_graph", "qaoa", "ridge"),
    "No distillation": ("no_distill", "qaoa", "ridge"),
    "No replay memory": ("no_memory", "qaoa", "ridge"),
    "Exact optimum": ("dqcgrc", "exact", "ridge"),
    "Greedy mRMR": ("dqcgrc", "greedy", "ridge"),
    "RFE": ("dqcgrc", "rfe", "ridge"),
    "Random 32 features": ("dqcgrc", "random", "ridge"),
    "All 128 features": ("dqcgrc", "all", "ridge"),
    "Logistic read-out": ("dqcgrc", "qaoa", "logistic"),
    "Random forest read-out": ("dqcgrc", "qaoa", "forest"),
    "Network's own output layer": ("dqcgrc", None, "head"),
    "DQCGRC joint training (upper bound)": ("dq_joint", "qaoa", "ridge"),
    "CNN fine-tuning": ("cnn_finetune", None, "head"),
    "Experience Replay (ER)": ("cnn_er", None, "head"),
    "Dark Experience Replay (DER++)": ("cnn_der", None, "head"),
    "EWC": ("cnn_ewc", None, "head"),
    "CNN joint training (upper bound)": ("cnn_joint", None, "head"),
}
GROUPS = {"ablation": list(MODELS)[:15], "baselines": list(MODELS)[15:]}


def slug(s):
    return "".join(c if c.isalnum() else "_" for c in s).strip("_")


class Ridge:
    """Closed-form read-out, as is usual for reservoirs: a linear map from the chosen features to the network's own
    class scores. The network's output layer needs all 128 features; this one needs only the 32 chosen ones."""

    def __init__(self, X, scores, w, lam):
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-6
        A = self._in(X)
        G = scores - scores.mean(1, keepdims=True)
        self.B = np.linalg.solve((A * w[:, None]).T @ A / len(A) + lam * np.eye(A.shape[1]), (A * w[:, None]).T @ G / len(A))

    def _in(self, X):
        return np.c_[(X.astype(float) - self.mu) / self.sd, np.ones(len(X))]

    def predict(self, X):
        return (self._in(X) @ self.B).argmax(1)


def one_cycle(step, total, top, warm=0.2):
    """Learning rate: rises to the top, then falls to almost zero."""
    x = step / max(1, total)
    if x < warm:
        return top * (0.04 + 0.96 * 0.5 * (1 - np.cos(np.pi * x / warm)))
    return top * (1e-4 + 0.5 * (1 + np.cos(np.pi * (x - warm) / (1 - warm))))


class Lab:
    def __init__(self, cfg, data, out):
        self.cfg, self.out = cfg, out
        self.dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.y, self.task, self.part = data["label"], data["task"], data["part"]
        self.T, self.C = len(cfg["tasks"]), len(cfg["classes"])
        self.sig = torch.from_numpy(data["sig"]).to(self.dev)
        self.pos = torch.from_numpy(data["pos"]).to(self.dev)
        self.rhythm = torch.from_numpy(data["rhythm"]).to(self.dev)
        self.nb = torch.from_numpy(data["nb"].astype(np.int64)).to(self.dev)
        self.yt = torch.from_numpy(self.y).to(self.dev)
        # The trial never opens the test records.
        p = 2 if cfg["evaluate_on"] == "test" else 1
        self.test = [self.idx(t, p) for t in range(self.T)]
        self.ytest = [self.y[i] for i in self.test]

    def idx(self, task, part):
        m = self.part == part
        if task is not None:
            m = m & (self.task == task)
        return np.flatnonzero(m)

    # -------------------------------------------------------- networks
    def net(self, kind, seed):
        torch.manual_seed(seed)
        n = NETWORKS[kind]
        m = CNN(self.cfg) if n["net"] == "cnn" else DQNet(self.cfg, n["graph"], n["reservoir"], seed)
        return m.to(self.dev)

    def batch(self, i, gen=None):
        """gen: random generator for small signal changes during training (the same for every model)."""
        i = torch.as_tensor(i, device=self.dev)
        nb = self.nb[i]
        m = int(nb.max())
        s, p = self.sig[i].float(), self.pos[i, :m]
        if gen is not None:
            r = lambda *k: torch.randn(*k, generator=gen, device=self.dev)
            u = lambda *k: torch.rand(*k, generator=gen, device=self.dev)
            b = len(i)
            s = s * (1 + 0.15 * r(b, 12, 1)) * (1 + 0.1 * r(b, 1, 1)) * (u(b, 12, 1) > 0.05)
            s = s + 0.05 * u(b, 1, 1) * r(*s.shape)
            k = int(torch.randint(-20, 21, (1,), generator=gen, device=self.dev))
            s, p = torch.roll(s, k, 2), (p + k).clamp(0, s.shape[2] - 1)
        return s, p, self.rhythm[i, :m], torch.arange(m, device=self.dev)[None] < nb[:, None]

    @torch.no_grad()
    def run(self, fn, idx, size=256):
        return torch.cat([fn(*self.batch(idx[s: s + size])) for s in range(0, len(idx), size)])

    def weights(self, i):
        """Rare classes count more (square root of the inverse class share), average weight 1."""
        n = np.bincount(self.y[i], minlength=self.C)
        w = np.where(n > 0, (len(i) / (self.C * np.maximum(n, 1))) ** self.cfg["class_weight_power"], 0.0)
        return torch.tensor(w * len(i) / (w * n).sum(), dtype=torch.float32, device=self.dev)

    def fit(self, model, train, seed, stage, ckpt, name, memory=None, answers=None, ewc=()):
        cfg, bs = self.cfg, self.cfg["batch"]
        epochs, top = (cfg["epochs"], cfg["lr"]) if stage == 0 else (cfg["later_epochs"], cfg["later_lr"])
        opt = torch.optim.AdamW(model.parameters(), top, weight_decay=cfg["weight_decay"])
        first, secs = 0, 0.0
        old = load_torch(ckpt)
        if old:
            model.load_state_dict(old["model"])
            opt.load_state_dict(old["opt"])
            first, secs = old["epoch"], old["secs"]
            log(f"    {name}: continuing after epoch {first}")
        w, per = self.weights(train), max(1, len(train) // bs)
        wm = self.weights(memory) if memory is not None else None
        for epoch in range(first, epochs):
            # Each epoch has its own seed, so a resumed run repeats the same steps.
            rng = np.random.default_rng([seed, stage, epoch])
            torch.manual_seed(int(rng.integers(2 ** 31)))
            gen = torch.Generator(self.dev).manual_seed(int(rng.integers(2 ** 31)))
            t0, total = time.time(), 0.0
            model.train()
            order = rng.permutation(train)
            for s in range(per):
                for g in opt.param_groups:
                    g["lr"] = one_cycle(epoch * per + s, epochs * per, top)
                i = order[s * bs: (s + 1) * bs]
                n = len(i)
                j = rng.integers(0, len(memory), bs) if memory is not None else None
                L = model(*self.batch(i if j is None else np.r_[i, memory[j]], gen))
                loss = F.cross_entropy(L[:n], self.yt[torch.as_tensor(i, device=self.dev)], w)
                if j is not None:
                    loss = loss + F.cross_entropy(L[n:], self.yt[torch.as_tensor(memory[j], device=self.dev)], wm)
                    if answers is not None:
                        loss = loss + cfg["distill"] * F.mse_loss(L[n:], answers[torch.as_tensor(j, device=self.dev)])
                for e in ewc:
                    loss = loss + 0.5 * cfg["ewc_lambda"] * sum((e["F"][k].to(self.dev) * (p - e["P"][k].to(self.dev)) ** 2).sum()
                                                                for k, p in model.named_parameters())
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                total += loss.detach()
            secs += time.time() - t0
            save_torch(ckpt, dict(model=model.state_dict(), opt=opt.state_dict(), epoch=epoch + 1, secs=secs))
            log(f"    {name}: epoch {epoch + 1}/{epochs}, loss {float(total) / per:.3f}, saved")
        return secs

    def fisher(self, model, idx, seed):
        model.eval()
        pick = np.random.default_rng(seed).permutation(idx)[: self.cfg["ewc_samples"]]
        acc = {k: torch.zeros_like(p) for k, p in model.named_parameters()}
        torch.manual_seed(seed)
        for i in pick:
            lp = F.log_softmax(model(*self.batch([i])), 1)
            c = torch.multinomial(lp.exp().detach(), 1)
            model.zero_grad()
            lp[0, c[0, 0]].backward()
            for k, p in model.named_parameters():
                if p.grad is not None:
                    acc[k] += p.grad ** 2 / len(pick)
        return dict(F={k: v.cpu() for k, v in acc.items()}, P={k: p.detach().cpu().clone() for k, p in model.named_parameters()})

    def refill(self, memory, t, seed):
        """Equal share for each task seen so far, balanced over the classes. Training records only."""
        rng, share, out = np.random.default_rng([seed, t, 77]), self.cfg["memory"] // (t + 1), []
        for u in range(t + 1):
            q = self.idx(u, 0) if u == t else memory[self.task[memory] == u]
            cls = [rng.permutation(q[self.y[q] == c]) for c in range(self.C)]
            out.append(np.array([c[r] for r in range(max(map(len, cls))) for c in cls if r < len(c)][:share], int))
        return np.concatenate(out)

    def sequence(self, kind, seed):
        """Trains one network on the tasks in order. Returns one stage per task: the network's answers for the
        test records, its 128 features, and the training and memory records that the read-out may use."""
        n, tag = NETWORKS[kind], f"{kind}_seed{seed}"
        ck = os.path.join(self.out, "checkpoints", tag)
        model, memory, ewc, stages, dq = self.net(kind, seed), None, [], [], n["net"] == "dq"
        for t in ([0] if n.get("joint") else range(self.T)):
            zf, sf = os.path.join(self.out, "features", f"{tag}_stage{t}.npz"), f"{ck}_stage{t}.pt"
            st, z = load_torch(sf), load_npz(zf)
            if st is None or z is None:
                tr = self.idx(None if n.get("joint") else t, 0)
                answers = self.run(model.eval(), memory) if n.get("distill") and memory is not None else None
                secs = self.fit(model, tr, seed, t, f"{ck}_task{t}.pt", f"{kind}, seed {seed}, task {'all' if n.get('joint') else t + 1}",
                                memory if n.get("memory") else None, answers, ewc)
                model.eval()
                z = dict(train_idx=tr, memory_idx=memory if n.get("memory") and memory is not None else np.array([], int))
                for k in range(self.T):
                    z[f"answer{k}"] = self.run(model, self.test[k]).cpu().numpy()
                    if dq:
                        z[f"test{k}"] = self.run(model.features, self.test[k]).cpu().numpy()
                if dq:
                    use = np.concatenate([tr, z["memory_idx"]])
                    z["x"] = self.run(model.features, use).cpu().numpy()
                    with torch.no_grad():
                        z["x_scores"] = model.head(torch.from_numpy(z["x"]).to(self.dev)).cpu().numpy()
                if n.get("memory"):
                    memory = self.refill(memory, t, seed)
                if n.get("ewc") and t < self.T - 1:
                    ewc.append(self.fisher(model, tr, seed))
                save_npz(zf, **z)
                st = dict(model=model.state_dict(), memory=memory, ewc=ewc, secs=secs)
                save_torch(sf, st)
                for f in (f"{ck}_task{t}.pt",):                # the epoch file is no longer needed
                    if os.path.exists(f):
                        os.remove(f)
            else:
                model.load_state_dict(st["model"])
                memory, ewc = st["memory"], st["ewc"]
            stages.append(dict(z=z, secs=st["secs"]))
        return model.eval(), stages

    # -------------------------------------------------------- selection and read-out
    def choose(self, how, X, y, seed, warm):
        cfg = self.cfg
        if how == "all":
            return np.arange(X.shape[1]), None
        if how == "random":
            return qaoa.select_random(X.shape[1], cfg, seed), None
        if how == "rfe":
            return qaoa.select_rfe(X, y, cfg, seed), None
        mi, C = qaoa.relevance_redundancy(X, y, cfg, seed)
        if how == "qaoa":
            return qaoa.select_qaoa(mi, C, cfg, seed, warm)
        return (qaoa.select_exact if how == "exact" else qaoa.select_greedy)(mi, C, cfg), None

    def readout(self, kind, X, y, scores, use, seed):
        if kind == "ridge":
            return Ridge(X, scores, self.record_weights(use, self.cfg["class_weight_power"]), self.cfg["ridge"])
        w = self.record_weights(use, 1.0)
        if kind == "forest":
            return RandomForestClassifier(self.cfg["rf_trees"], min_samples_leaf=3, n_jobs=-1, random_state=seed).fit(X, y, w)
        return make_pipeline(StandardScaler(), LogisticRegression(C=self.cfg["logistic_c"], max_iter=1000)).fit(
            X, y, logisticregression__sample_weight=w)

    def model(self, name, seed):
        kind, how, read = MODELS[name]
        path = os.path.join(self.out, "runs", f"{slug(name)}_seed{seed}")
        if load_json(path + ".json"):
            return
        log(f"  START {name}, seed {seed}")
        net, stages = self.sequence(kind, seed)
        preds, masks, qrec, times, warm = [], [], [], [], None
        for t, s in enumerate(stages):
            z, extra = s["z"], 0.0
            if read == "head":
                preds.append([z[f"answer{k}"].argmax(1) for k in range(self.T)])
            else:
                step = load_torch(f"{path.replace(os.sep + 'runs' + os.sep, os.sep + 'checkpoints' + os.sep)}_step{t}.pt")
                if step is None:
                    t0 = time.time()
                    use = np.concatenate([z["train_idx"], z["memory_idx"]])
                    X, y = z["x"], self.y[use]
                    mask, q = self.choose(how, X, y, seed, warm)
                    clf = self.readout(read, X[:, mask], y, z["x_scores"], use, seed)
                    step = dict(mask=mask, q=q, clf=clf, secs=time.time() - t0)
                    save_torch(f"{path.replace(os.sep + 'runs' + os.sep, os.sep + 'checkpoints' + os.sep)}_step{t}.pt", step)
                if step["q"]:
                    warm = [b["angles"] for b in step["q"]]
                masks.append(step["mask"])
                qrec.append(step["q"])
                extra = step["secs"]
                preds.append([step["clf"].predict(z[f"test{k}"][:, step["mask"]]) for k in range(self.T)])
            times.append(s["secs"] + extra)

        def predict(i):
            if read == "head":
                return self.run(net, i, 64).argmax(1).cpu().numpy()
            return step["clf"].predict(self.run(net.features, i, 64).cpu().numpy()[:, step["mask"]])
        r = summarise(preds, self.ytest, self.C)
        r.update(name=name, seed=seed, n_test=[len(y) for y in self.ytest], evaluated_on=self.cfg["evaluate_on"],
                 device=torch.cuda.get_device_name() if self.dev.type == "cuda" else "CPU", train_seconds=times,
                 latency_ms=self.latency(predict), masks=masks, qaoa=qrec, finished=time.strftime("%Y-%m-%d %H:%M:%S"),
                 trainable_parameters=sum(p.numel() for p in net.parameters()), features_used=len(masks[-1]) if masks else None)
        save_npz(path + "_predictions.npz", **{f"stage{t}_task{k}": preds[t][k] for t in range(len(preds)) for k in range(self.T)},
                 **{f"true_task{k}": self.ytest[k] for k in range(self.T)})
        save_json(path + ".json", r)
        log(f"  DONE {name}, seed {seed}: accuracy {r['avg_accuracy']:.3f}, macro F1 {r['avg_macro_f1']:.3f}, PVC recall {r['pooled']['recall'][2]:.3f}")

    def record_weights(self, use, power):
        """Read-out weights: every task counts the same; rare classes count more (power 1: all classes equal)."""
        w = np.ones(len(use))
        for t in np.unique(self.task[use]):
            w[self.task[use] == t] /= (self.task[use] == t).sum()
        share = {c: w[self.y[use] == c].sum() for c in np.unique(self.y[use])}
        for c, v in share.items():
            w[self.y[use] == c] *= v ** -power
        return w / w.mean()

    def latency(self, fn):
        i = self.test[0][:512]
        fn(i[:64])
        t0 = time.time()
        fn(i)
        return (time.time() - t0) / len(i) * 1000

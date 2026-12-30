"""Tables and figures. Every number comes from the saved runs; nothing is typed in."""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.stats import ttest_rel
from sklearn.manifold import TSNE

from . import qaoa
from .experiment import GROUPS, MODELS, slug
from .store import load_json, log, save_csv

OURS = "DQCGRC (improved)"
COL = ["#0072B2", "#E69F00", "#CC79A7", "#009E73", "#56B4E9", "#D55E00", "#555555"]
MARK = ["o", "s", "^", "D", "v", "P", "X"]
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
                     "savefig.dpi": 300, "savefig.bbox": "tight", "axes.titlesize": 9, "axes.titlelocation": "left"})


def dataset_table(cfg, d, out):
    rows = []
    for t, name in enumerate(cfg["tasks"]):
        m = d["task"] == t
        r = dict(task=t + 1, dataset=name, used=int((m & (d["part"] >= 0)).sum()))
        for p, pn in enumerate(("train", "validation", "test")):
            for c, cn in enumerate(cfg["classes"]):
                r[f"{pn} {cn}"] = int((m & (d["part"] == p) & (d["label"] == c)).sum())
        rows.append(r)
    save_csv(os.path.join(out, "results", "table2_datasets.csv"), pd.DataFrame(rows))
    log("Records used:\n" + pd.DataFrame(rows).T.to_string(header=False))


def runs_of(cfg, out, name):
    r = [load_json(os.path.join(out, "runs", f"{slug(name)}_seed{s}.json")) for s in cfg["seeds"]]
    return [x for x in r if x]


def _ms(v):
    v = np.array([np.nan if x is None else x for x in v], float)
    if np.isnan(v).all():
        return "n/a"
    return f"{v.mean():.3f}" + (f" ± {v.std(ddof=1):.3f}" if len(v) > 1 else "")


def result_tables(cfg, out):
    res, cls = os.path.join(out, "results"), cfg["classes"]
    main, comp, stages, long = [], [], [], []
    for name in MODELS:
        rs = runs_of(cfg, out, name)
        g = lambda f: _ms([f(r) for r in rs])
        row = {"model": name, "group": "ablation" if name in GROUPS["ablation"] else "baseline", "seeds": len(rs)}
        for k, m in (("avg accuracy", "avg_accuracy"), ("avg balanced accuracy", "avg_balanced_accuracy"), ("avg macro F1", "avg_macro_f1"),
                     ("BWT (accuracy)", "bwt_accuracy"), ("FWT (accuracy)", "fwt_accuracy"),
                     ("BWT (balanced)", "bwt_balanced_accuracy"), ("FWT (balanced)", "fwt_balanced_accuracy")):
            row[k] = g(lambda r: r.get(m))
        for m in ("recall", "precision", "f1"):
            for c, cn in enumerate(cls):
                row[f"{cn} {m}"] = g(lambda r: r["pooled"][m][c])
        row["pooled accuracy"], row["pooled macro F1"] = g(lambda r: r["pooled"]["accuracy"]), g(lambda r: r["pooled"]["macro_f1"])
        main.append(row)
        comp.append({"model": name, "trainable parameters": rs[0]["trainable_parameters"], "features": rs[0]["features_used"],
                     "training seconds, all tasks": _ms([sum(r["train_seconds"]) for r in rs]),
                     "latency ms/record (without beat detection)": g(lambda r: r["latency_ms"]), "hardware": rs[0]["device"]})
        for r in rs:
            long.append({"model": name, "seed": r["seed"], **{k: r.get(k) for k in ("avg_accuracy", "avg_balanced_accuracy",
                         "avg_macro_f1", "bwt_accuracy", "fwt_accuracy", "bwt_balanced_accuracy", "fwt_balanced_accuracy")},
                         "pvc_recall": r["pooled"]["recall"][2], "pvc_f1": r["pooled"]["f1"][2]})
            for t, st in enumerate(r["per_stage"]):
                for k, s in enumerate(st):
                    stages.append({"model": name, "seed": r["seed"], "after task": t + 1 if len(r["per_stage"]) > 1 else "all",
                                   "tested on": cfg["tasks"][k], "accuracy": s["accuracy"], "balanced accuracy": s["balanced_accuracy"],
                                   "macro F1": s["macro_f1"], **{f"{cn} recall": s["recall"][c] for c, cn in enumerate(cls)}})
    long = pd.DataFrame(long)
    for f, rows in (("table4_5_all_models", main), ("table3_complexity", comp), ("accuracy_after_each_task", stages), ("every_seed", long)):
        save_csv(os.path.join(res, f + ".csv"), pd.DataFrame(rows))

    # The improved model against every other one, seed by seed.
    if len(cfg["seeds"]) > 1:
        pv, rows = long.pivot(index="seed", columns="model"), []
        for name in MODELS:
            if name != OURS:
                r = dict(model=name)
                for m in ("avg_accuracy", "avg_macro_f1", "pvc_recall", "pvc_f1", "bwt_accuracy"):
                    a, b = pv[m][OURS].astype(float), pv[m][name].astype(float)
                    if b.isna().any():
                        continue
                    r[f"{m}: improved minus this"] = (a - b).mean()
                    r[f"{m}: p"] = ttest_rel(a, b).pvalue if (a - b).std() > 0 else np.nan
                rows.append(r)
        save_csv(os.path.join(res, "paired_differences.csv"), pd.DataFrame(rows))

    q = []
    for r in runs_of(cfg, out, OURS):
        for t, blocks in enumerate(r["qaoa"]):
            for b in blocks:
                cold = lambda k: np.mean([c[k] for c in b["cold"]])
                q.append(dict(seed=r["seed"], task=t + 1, block=b["block"], started="cold" if t == 0 else "warm",
                              evaluations=b["run"]["evals_to_converge"], evaluations_total=b["run"]["evals_total"], final_value=b["run"]["final"],
                              cold_evaluations=cold("evals_to_converge"), cold_evaluations_total=cold("evals_total"), cold_final_value=cold("final"),
                              energy_selected=b["energy_selected"], energy_optimal=b["energy_optimal"], energy_mean=b["energy_mean"],
                              energy_random_shots=b["energy_random_shots"], found_optimum=b["found_optimum"], random_found_optimum=b["random_found_optimum"],
                              probability_of_optimum=b["probability_of_optimum"], probability_of_optimum_random=b["probability_of_optimum_random"]))
    q = pd.DataFrame(q)
    save_csv(os.path.join(res, "qaoa_every_block.csv"), q)
    w = q[q.task > 1]
    s = pd.DataFrame([dict(
        qubits_per_block=cfg["block_qubits"], layers=cfg["qaoa_p"], shots=cfg["shots"],
        warm_evaluations=w.evaluations.mean(), cold_evaluations=w.cold_evaluations.mean(), measured_speedup=w.cold_evaluations.mean() / w.evaluations.mean(),
        warm_evaluations_total=w.evaluations_total.mean(), cold_evaluations_total=w.cold_evaluations_total.mean(),
        warm_final_value=w.final_value.mean(), cold_final_value=w.cold_final_value.mean(),
        blocks_where_qaoa_found_the_optimum=q.found_optimum.mean(), blocks_where_random_choice_found_it=q.random_found_optimum.mean(),
        probability_of_optimum=q.probability_of_optimum.mean(), probability_of_optimum_random=q.probability_of_optimum_random.mean())])
    save_csv(os.path.join(res, "qaoa_summary.csv"), s)
    show = pd.DataFrame(main)[["model", "avg accuracy", "avg macro F1", "BWT (accuracy)", "PVC recall", "PVC f1"]]
    log(f"Main results on the {cfg['evaluate_on']} records (mean ± SD over seeds):\n" + show.to_string(index=False))
    log("QAOA summary:\n" + s.T.to_string(header=False))


def _err(v):
    v = np.array(v, float)
    return v.mean(0), (v.std(0, ddof=1) if len(v) > 1 else None)


@torch.no_grad()
def figures(cfg, lab, out):
    os.makedirs(os.path.join(out, "figures"), exist_ok=True)
    seed, names, cls = cfg["seeds"][0], cfg["tasks"], cfg["classes"]
    ours = runs_of(cfg, out, OURS)
    with torch.enable_grad():
        net, stages = lab.sequence("dqcgrc", seed)
    note = "" if cfg["mode"] == "full" else "TRIAL, not for the paper"

    def save(fig, n, what):
        if note:
            fig.text(0.01, 1.06, note, ha="left", va="bottom", fontsize=7, color="#B00020")
        fig.savefig(os.path.join(out, "figures", f"Figure_{n:02d}_{what}.png"))
        plt.close(fig)

    def matrix(a, M, ticks, vmax=1.0):
        im = a.imshow(M, cmap="Blues", vmin=0, vmax=vmax)
        for r in range(M.shape[0]):
            for c in range(M.shape[1]):
                a.text(c, r, f"{M[r, c]:.2f}", ha="center", va="center", color="white" if M[r, c] > 0.6 * vmax else "black")
        a.set(xticks=range(len(ticks)), yticks=range(len(ticks)))
        a.set_xticklabels(ticks, rotation=20, ha="right")
        a.set_yticklabels(ticks)
        return im

    def f2():
        """One PVC record: the beats, and which beats the graph links."""
        i = np.concatenate([lab.idx(0, 0)[lab.y[lab.idx(0, 0)] == 2]])[:40]
        x = lab.batch(i)
        b = int((x[2][..., 4] * x[3]).min(1).values.argmin())          # the record with the most unusual beat
        s, p, r, m = [v[b: b + 1] for v in x]
        n = int(m.sum())
        _, h = net.beats(s, p, r, m)
        u = F.normalize(h[0, :n], dim=1)
        sim = (u @ u.T).cpu().numpy()
        fig, ax = plt.subplots(1, 2, figsize=(7.1, 2.4), gridspec_kw=dict(width_ratios=[2.4, 1]), constrained_layout=True)
        ax[0].plot(np.arange(1000) / 100, s[0, 1].cpu(), color="#333333", lw=0.8)
        at = p[0, :n].cpu().numpy()
        for k, q in enumerate(at):
            ax[0].text(q / 100, float(s[0, 1].max()) * 1.08, str(k + 1), ha="center", fontsize=7, color=COL[0])
        ax[0].set(xlabel="Time (s)", ylabel="Lead II (scaled)", title="A PVC training record, beats numbered")
        im = ax[1].imshow(sim, cmap="viridis")
        ax[1].set(xlabel="Beat", ylabel="Beat", title="Similarity of its beats", xticks=range(0, n, 3), yticks=range(0, n, 3))
        ax[1].set_xticklabels(range(1, n + 1, 3))
        ax[1].set_yticklabels(range(1, n + 1, 3))
        fig.colorbar(im, ax=ax[1])
        save(fig, 2, "beat_graph")

    def f3():
        fig, a = plt.subplots(figsize=(4.4, 2.6))
        left = np.zeros(lab.T)
        for c in range(len(cls)):
            v = np.array([(lab.y[lab.idx(t, 0)] == c).mean() * 100 for t in range(lab.T)])
            a.barh(range(lab.T), v, left=left, color=COL[c], edgecolor="white", label=cls[c])
            for t in range(lab.T):
                if v[t] > 5:
                    a.text(left[t] + v[t] / 2, t, f"{v[t]:.0f}", ha="center", va="center", color="black" if c in (1, 2) else "white")
            left += v
        a.set(yticks=range(lab.T), xlabel="Share of training records (%)")
        a.set_yticklabels(names)
        a.invert_yaxis()
        a.legend(loc="lower center", bbox_to_anchor=(0.4, 1), ncol=4)
        save(fig, 3, "class_shares")

    def f4():
        i = lab.idx(0, 0)[:64]
        s, p, r, m = lab.batch(i)
        _, z = net.beats(s, p, r, m)
        z = z[m][:40][None]
        g = torch.Generator().manual_seed(0)
        x0, ok = torch.randn(1, cfg["n_res"], generator=g).to(lab.dev), torch.ones(1, z.shape[1], dtype=torch.bool, device=lab.dev)
        d = (net.run_reservoir(z, ok, x0) - net.run_reservoir(z, ok, -x0)).abs()[0] / (2 * x0).abs().mean()
        fig, a = plt.subplots(figsize=(3.5, 2.5))
        for k, al in enumerate(cfg["leaks"]):
            v = d[:, net.leak == torch.tensor(al, device=lab.dev)].mean(1)
            a.semilogy(range(1, len(v) + 1), v.clamp_min(1e-6).cpu(), color=COL[k], ls=["-", "--", ":", "-."][k % 4], label=f"leak = {al}")
        a.set(xlabel="Beats since two different starting states", ylabel="Remaining difference", ylim=(1e-6, 2))
        a.legend(loc="upper left", bbox_to_anchor=(1, 1))
        save(fig, 4, "fading_memory")

    seq = [OURS] + GROUPS["baselines"][:4]

    def lines(ax, value, ylabel):
        for k, name in enumerate(seq):
            m, e = _err([value(r) for r in runs_of(cfg, out, name)])
            ax.errorbar(np.arange(1, len(m) + 1) + (k - 2) * 0.03, m, e, color=COL[k], marker=MARK[k], ms=4, capsize=2, lw=2 if k == 0 else 1, label=name)
        ax.set(xlabel="After training on task", ylabel=ylabel, xticks=range(1, lab.T + 1))

    def f5():
        fig, ax = plt.subplots(1, lab.T, figsize=(7.1, 2.4), sharey=True, constrained_layout=True)
        for t, a in enumerate(ax):
            lines(a, lambda r: [r["matrix_macro_f1"][s][t] for s in range(lab.T)], "Macro F1" if t == 0 else "")
            a.set(title=f"Tested on {names[t]}")
        fig.legend(*ax[0].get_legend_handles_labels(), loc="upper center", ncol=3, bbox_to_anchor=(0.5, 0.0))
        save(fig, 5, "macro_f1_after_each_task")

    def pvc(r):
        """PVC recall over the test records of the tasks seen so far."""
        v = []
        for t in range(lab.T):
            cm = sum(np.array(r["per_stage"][t][k]["confusion"]) for k in range(t + 1))
            v.append(cm[2, 2] / cm[2].sum())
        return v

    def f6():
        fig, a = plt.subplots(figsize=(3.7, 2.6))
        lines(a, pvc, "PVC recall, tasks seen so far")
        a.legend(loc="upper left", bbox_to_anchor=(1, 1))
        save(fig, 6, "pvc_recall")

    def f7():
        fig, ax = plt.subplots(1, 2, figsize=(6.6, 2.9), constrained_layout=True)
        for a, name in zip(ax, (OURS, "Experience Replay (ER)")):
            cm = np.mean([np.array(r["pooled"]["confusion"]) / np.array(r["pooled"]["confusion"]).sum(1, keepdims=True) for r in runs_of(cfg, out, name)], 0)
            matrix(a, cm, cls)
            a.set(title=name, xlabel="Predicted", ylabel="True")
        save(fig, 7, "confusion")

    def f8():
        fig, ax = plt.subplots(1, lab.T - 1, figsize=(6, 2.4), sharey=True)
        n = cfg["cobyla_maxiter"]
        pad = lambda tr: np.pad(tr[:n], (0, max(0, n - len(tr))), mode="edge")
        for t, a in enumerate(np.atleast_1d(ax), 1):
            for k, (label, tr) in enumerate((("warm start", [pad(b["run"]["trace"]) for r in ours for b in r["qaoa"][t]]),
                                             ("cold start", [pad(c["trace"]) for r in ours for b in r["qaoa"][t] for c in b["cold"]]))):
                q = np.percentile(tr, [25, 50, 75], axis=0)
                a.plot(range(1, n + 1), q[1], color=COL[k], ls=["-", "--"][k], label=f"{label} (median)")
                a.fill_between(range(1, n + 1), q[0], q[2], color=COL[k], alpha=0.2, lw=0)
            a.set(title=names[t], xlabel="Circuit evaluations")
        np.atleast_1d(ax)[0].set_ylabel("Best energy so far (SD units)")
        np.atleast_1d(ax)[-1].legend()
        save(fig, 8, "qaoa_convergence")

    z0 = stages[0]["z"]
    mi, C = qaoa.relevance_redundancy(z0["x"], lab.y[z0["train_idx"]], cfg, seed)

    def f9():
        block, bits = qaoa.make_blocks(mi, cfg)[0], qaoa.choices(cfg["block_qubits"], cfg["n_select"] * cfg["block_qubits"] // cfg["embed_dim"])
        circ = qaoa.Circuit(qaoa.energies(mi[block], C[np.ix_(block, block)], cfg, bits), bits)
        gs, bs = np.linspace(-np.pi / 2, np.pi / 2, 41), np.linspace(0, np.pi, 31)
        E = np.array([[circ.expect([g, b]) for g in gs] for b in bs])
        fig, a = plt.subplots(figsize=(3.7, 2.7))
        im = a.pcolormesh(gs, bs, E, cmap="viridis", shading="auto", rasterized=True)
        r, c = np.unravel_index(E.argmin(), E.shape)
        a.plot(gs[c], bs[r], marker="*", color="white", mec="black", ms=11, ls="none")
        a.set(xlabel="γ", ylabel="β", title="One layer, 16 qubits, Task 1 (star: minimum)")
        fig.colorbar(im, label="Expected energy (SD units)")
        save(fig, 9, "qaoa_landscape")

    def f10():
        J = np.mean([[[len(set(u) & set(v)) / len(set(u) | set(v)) for v in r["masks"]] for u in r["masks"]] for r in ours], 0)
        fig, a = plt.subplots(figsize=(3.4, 2.7))
        im = matrix(a, J, names)
        fig.colorbar(im, label=f"Jaccard overlap (chance {cfg['n_select'] / (2 * cfg['embed_dim'] - cfg['n_select']):.2f})")
        save(fig, 10, "feature_overlap")

    def f11():
        order = GROUPS["ablation"]
        fig, ax = plt.subplots(1, 2, figsize=(7.1, 3.6), sharey=True, constrained_layout=True)
        for a, f, l in ((ax[0], lambda r: r["avg_macro_f1"], "Macro F1, mean of the three datasets"), (ax[1], lambda r: r["pooled"]["recall"][2], "PVC recall")):
            for r, name in enumerate(order):
                m, e = _err([[f(x)] for x in runs_of(cfg, out, name)])
                a.errorbar(m, [r], xerr=e, color=COL[5] if r == 0 else COL[0], marker="o", ms=4, capsize=2, ls="none")
            a.set(yticks=range(len(order)), xlabel=l)
            a.set_yticklabels(order)
            a.grid(axis="x", color="#EEEEEE")
        ax[0].invert_yaxis()
        save(fig, 11, "ablation")

    def f12():
        pick = [np.random.default_rng(0).permutation(len(y))[:600] for y in lab.ytest]
        z = stages[-1]["z"]
        A = np.concatenate([z[f"test{t}"][i] for t, i in enumerate(pick)])
        y = np.concatenate([lab.ytest[t][i] for t, i in enumerate(pick)])
        d = np.concatenate([[t] * len(i) for t, i in enumerate(pick)])
        A = (A - A.mean(0)) / (A.std(0) + 1e-9)
        p = TSNE(2, random_state=0, init="pca", perplexity=min(30, len(A) // 4)).fit_transform(A)
        fig, ax = plt.subplots(1, 2, figsize=(6.6, 3))
        for a, v, l in ((ax[0], y, cls), (ax[1], d, names)):
            for c in range(len(l)):
                a.scatter(*p[v == c].T, s=5, color=COL[c], marker=MARK[c], label=l[c], alpha=0.7, lw=0)
            a.set(xticks=[], yticks=[], xlabel="t-SNE 1", ylabel="t-SNE 2")
            a.legend(loc="upper center", bbox_to_anchor=(0.5, 1.15), ncol=4, fontsize=7, markerscale=2, handletextpad=0.1, columnspacing=0.8)
        save(fig, 12, "tsne")

    for f in (f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12):
        f()
    log("  11 figures saved (Figure 1 is the architecture drawing)")

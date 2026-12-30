"""Neural parts: beat graph network with a fixed reservoir (DQCGRC), and the CNN used by the baselines."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class ResBlock(nn.Module):
    def __init__(self, a, b, stride):
        super().__init__()
        self.f = nn.Sequential(nn.Conv1d(a, b, 7, stride, 3, bias=False), nn.BatchNorm1d(b), nn.ReLU(),
                               nn.Conv1d(b, b, 7, 1, 3, bias=False), nn.BatchNorm1d(b))
        self.s = nn.Sequential(nn.Conv1d(a, b, 1, stride, bias=False), nn.BatchNorm1d(b))

    def forward(self, x):
        return F.relu(self.f(x) + self.s(x))


def stem():
    """12 leads at 100 Hz -> 128 channels at 12.5 Hz."""
    return nn.Sequential(nn.Conv1d(12, 32, 15, 2, 7, bias=False), nn.BatchNorm1d(32), nn.ReLU(),
                         ResBlock(32, 64, 2), ResBlock(64, 128, 2))


class BeatGraph(nn.Module):
    """Attention from every beat to its k most similar beats of the SAME record.
    It also sees how the beat differs from them, which is what marks an ectopic beat."""

    def __init__(self, d, out, k, heads=4):
        super().__init__()
        self.k, self.h = k, heads
        self.own, self.val = nn.Linear(d, out), nn.Linear(d, out)
        self.ai, self.aj = nn.Linear(d, heads), nn.Linear(d, heads)
        self.out = nn.Linear(2 * out, out)

    def forward(self, x, rank, mask):
        edge = (rank <= self.k) & mask[:, None] | torch.eye(x.shape[1], dtype=torch.bool, device=x.device)
        e = F.leaky_relu(self.ai(x)[:, :, None] + self.aj(x)[:, None], 0.2).masked_fill(~edge[..., None], -1e4)
        v = self.val(x).view(*x.shape[:2], self.h, -1)
        m = torch.einsum("bijh,bjhd->bihd", e.softmax(2), v).flatten(2)
        return F.elu(self.out(torch.cat([m, self.own(x) - m], -1)))


class DQNet(nn.Module):
    """graph: 'multi' (k = 2, 4, 8), 'single' (k = 4) or 'none' (each beat alone)."""

    def __init__(self, cfg, graph="multi", reservoir=True, seed=0):
        super().__init__()
        d, w = cfg["embed_dim"], 128
        self.stem = stem()
        self.rhythm = nn.Sequential(nn.Linear(6, 32), nn.ReLU(), nn.Linear(32, w))
        self.ln = nn.LayerNorm(w)
        ks = {"multi": cfg["k_list"], "single": cfg["k_list"][1:2], "none": ()}[graph]
        sizes = [w // len(ks) // 4 * 4] * len(ks) if ks else []
        if ks:
            sizes[-1] += w - sum(sizes)
        self.graphs = nn.ModuleList(BeatGraph(w, s, k) for s, k in zip(sizes, ks))
        self.alone = None if ks else nn.Sequential(nn.Linear(w, w), nn.ELU())
        self.reservoir, n = reservoir, 2 * w
        if reservoir:
            m = cfg["n_res"]
            g = torch.Generator().manual_seed(1000 + seed)
            W = (torch.rand(m, m, generator=g) * 2 - 1) * (torch.rand(m, m, generator=g) < cfg["density"])
            W = W * cfg["rho"] / torch.linalg.eigvals(W).abs().max()
            # Buffers, not parameters: the reservoir is random and is never trained.
            self.register_buffer("W", W)
            self.register_buffer("Win", (torch.rand(m, w, generator=g) * 2 - 1) * cfg["in_scale"] / w ** 0.5)
            self.register_buffer("leak", torch.tensor(cfg["leaks"]).repeat_interleave(m // len(cfg["leaks"])))
            self.res_ln = nn.LayerNorm(2 * m)
            n += 2 * m
        self.emb = nn.Sequential(nn.Dropout(cfg["dropout"]), nn.Linear(n, d), nn.LayerNorm(d), nn.GELU())
        self.head = nn.Sequential(nn.Dropout(cfg["dropout"]), nn.Linear(d, len(cfg["classes"])))

    def run_reservoir(self, z, mask, r=None):
        """States after every beat. It starts from zero for each record, so patients never mix."""
        r, out = z.new_zeros(len(z), len(self.W)) if r is None else r, []
        for t in range(z.shape[1]):
            new = (1 - self.leak) * r + self.leak * torch.tanh(r @ self.W.T + z[:, t] @ self.Win.T)
            r = torch.where(mask[:, t, None], new, r)
            out.append(r)
        return torch.stack(out, 1)

    def beats(self, sig, pos, rhythm, mask):
        """One 128-value vector per beat, before and after the graph."""
        h = F.avg_pool1d(self.stem(sig), 5, 1, 2)
        at = (pos // 8).clamp(0, h.shape[-1] - 1)
        x = h.gather(2, at[:, None].expand(-1, h.shape[1], -1)).transpose(1, 2)
        x = self.ln(x + self.rhythm(rhythm))
        if self.alone is not None:
            return x, x + self.alone(x)
        u = F.normalize(x.detach(), dim=-1)
        sim = (u @ u.transpose(1, 2)).masked_fill(~mask[:, None], -9)
        rank = sim.argsort(-1, descending=True).argsort(-1)
        return x, x + torch.cat([g(x, rank, mask) for g in self.graphs], -1)

    def features(self, sig, pos, rhythm, mask):
        _, z = self.beats(sig, pos, rhythm, mask)
        m = mask[..., None]
        pool = lambda v: [(v * m).sum(1) / m.sum(1), v.masked_fill(~m, -1e4).amax(1)]
        out = pool(z)
        if self.reservoir:
            out.append(self.res_ln(torch.cat(pool(self.run_reservoir(z, mask)), -1)))
        return self.emb(torch.cat(out, -1))

    def forward(self, *a):
        return self.head(self.features(*a))


class CNN(nn.Module):
    """1D residual network on the whole 10-second signal (the baselines' network, as in the first run)."""

    def __init__(self, cfg):
        super().__init__()
        self.f = nn.Sequential(stem(), ResBlock(128, 192, 2), ResBlock(192, 256, 2))
        self.head = nn.Sequential(nn.Dropout(cfg["dropout"]), nn.Linear(512, len(cfg["classes"])))

    def forward(self, sig, pos, rhythm, mask):
        h = self.f(sig)
        return self.head(torch.cat([h.mean(-1), h.amax(-1)], 1))

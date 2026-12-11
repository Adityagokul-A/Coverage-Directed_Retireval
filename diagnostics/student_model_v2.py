"""Student v2 model module (shared by notebooks/train_student_v2.ipynb and the benchmark-evaluation notebook).

Design: research/design/2026-12-08-student-v2-design.md. Same as the v1.2 module (student_model.py) except that the
number of slots K defaults to 4. Generated together with notebooks/train_student_v2.ipynb from one source string;
the notebook writes the identical text to <IR_ROOT>/code/student_model_v2.py. Do not edit one copy by hand.

Public API (imported by the evaluation notebook):
    build_model(cfg) -> nn.Module, forward(er [B,1024], Fc [B,8,1024], fpad [B,8] bool) -> [B,K,1024] unit vectors
    covered_dup_mask(covered_ids, id2group) -> bool [c] (True = this covered entry duplicates an earlier one)
    duplicate_groups(doc_vectors) -> int64 [n] group id per document (identical vectors share a group)
cfg keys used by build_model: arch, K (default 4), dim, c, d_model, n_layers, n_heads, d_ff, dropout, mlp_hidden,
    hide_covered, seed, init_offset.
"""
import numpy as np

K_DEFAULT = 4

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as nnf
except ImportError:          # the numpy helpers below work without torch
    torch = nn = nnf = None


def duplicate_groups(doc_vectors):
    """Group id per document; documents with byte-identical vectors share a group.
    Groups are numbered in corpus order of their first member (group g's first member precedes group g+1's)."""
    V = np.ascontiguousarray(doc_vectors)
    assert V.ndim == 2
    _, rep, gid = np.unique(V.view(np.dtype((np.void, V.shape[1] * V.itemsize))).reshape(-1),
                            return_index=True, return_inverse=True)
    gid = gid.reshape(-1)
    order = np.argsort(rep, kind="stable")
    remap = np.empty_like(order)
    remap[order] = np.arange(len(order))
    gid = remap[gid].astype(np.int64)
    assert (gid[rep[order]] == np.arange(len(order))).all()
    return gid


def covered_dup_mask(covered_ids, id2group):
    """bool [len(covered_ids)]: True for a covered entry whose group already appeared earlier in the covered list."""
    seen, out = set(), np.zeros(len(covered_ids), bool)
    for j, x in enumerate(covered_ids):
        g = id2group[x]
        out[j] = g in seen
        seen.add(g)
    return out


def n_slots(cfg):
    """Number of slots K (default 4)."""
    return int(cfg.get("K", K_DEFAULT))


def slot_offsets(cfg):
    """Fixed random initial bias per slot: K rows of norm init_offset (numpy RNG, so reproducible anywhere)."""
    z = np.random.default_rng(cfg["seed"]).standard_normal((n_slots(cfg), cfg["dim"]))
    return (cfg["init_offset"] * z / np.linalg.norm(z, axis=1, keepdims=True)).astype(np.float32)


def init_vectors(er, cfg):
    """numpy reference of the start: normalize(e_r + b_k), [B, K, dim]."""
    G = np.asarray(er, np.float32)[:, None, :] + slot_offsets(cfg)[None]
    return (G / np.linalg.norm(G, axis=-1, keepdims=True)).astype(np.float32)


def init_check(g, er, target_er=0.98, target_pair=0.96, tol=0.01):
    """Assert the start geometry: cos(g_k, e_r) ~ 0.98 and pairwise slot cos ~ 0.96 (e_r re-normalised, since the
    stored vectors are fp16-rounded). g [B, K, D], er [B, D] numpy. Returns the observed ranges."""
    g = np.asarray(g, np.float64)
    eu = np.asarray(er, np.float64)
    eu = eu / np.linalg.norm(eu, axis=1, keepdims=True)
    c_er = np.einsum("bkd,bd->bk", g, eu)
    iu = np.triu_indices(g.shape[1], 1)
    c_pair = np.einsum("bkd,bjd->bkj", g, g)[:, iu[0], iu[1]]
    assert np.abs(c_er - target_er).max() < tol, f"cos(g_k, e_r) at start in [{c_er.min():.4f}, {c_er.max():.4f}]"
    assert np.abs(c_pair - target_pair).max() < tol, f"pairwise cos at start in [{c_pair.min():.4f}, {c_pair.max():.4f}]"
    return dict(cos_er_min=float(c_er.min()), cos_er_max=float(c_er.max()),
                pair_min=float(c_pair.min()), pair_max=float(c_pair.max()))


if torch is not None:

    class SlotHead(nn.Module):
        """g_k = normalize(e_r + W_k h_k + b_k); W_k = 0 and b_k = slot_offsets at the start."""

        def __init__(self, cfg):
            super().__init__()
            self.W = nn.Parameter(torch.zeros(n_slots(cfg), cfg["dim"], cfg["d_model"]))
            self.b = nn.Parameter(torch.from_numpy(slot_offsets(cfg)).clone())

        def forward(self, er, h):
            out = torch.einsum("bkd,kod->bko", h, self.W) + self.b
            return nnf.normalize(er[:, None] + out, dim=-1)

    class GapStudent(nn.Module):
        """v1.1 / v1.2 body: 2-layer pre-norm transformer over [e_r, F_1..F_c, slot_1..slot_K] (type + rank embeddings,
        duplicate covered entries masked). hide_covered drops the F tokens."""

        def __init__(self, cfg):
            super().__init__()
            d, self.K, self.hide = cfg["d_model"], n_slots(cfg), cfg["hide_covered"]
            self.inp = nn.Linear(cfg["dim"], d)
            self.type_emb = nn.Embedding(3, d)                 # 0 = e_r, 1 = covered doc, 2 = slot
            self.rank_emb = nn.Embedding(cfg["c"], d)
            self.slots = nn.Parameter(torch.randn(self.K, d) * 0.02)
            layer = nn.TransformerEncoderLayer(d, cfg["n_heads"], cfg["d_ff"], cfg["dropout"], batch_first=True,
                                               norm_first=True)
            self.enc = nn.TransformerEncoder(layer, cfg["n_layers"], enable_nested_tensor=False)
            self.norm = nn.LayerNorm(d)
            self.head = SlotHead(cfg)

        def forward(self, er, Fc, fpad):
            B = er.shape[0]
            q = self.inp(er)[:, None] + self.type_emb.weight[0]
            s = self.slots[None].expand(B, -1, -1) + self.type_emb.weight[2]
            if self.hide:
                x = torch.cat([q, s], 1)
                pad = torch.zeros(B, x.shape[1], dtype=torch.bool, device=er.device)
            else:
                f = self.inp(Fc) + self.type_emb.weight[1] + self.rank_emb.weight[None]
                x = torch.cat([q, f, s], 1)
                z = torch.zeros(B, 1, dtype=torch.bool, device=er.device)
                pad = torch.cat([z, fpad, z.expand(B, self.K)], 1)
            h = self.norm(self.enc(x, src_key_padding_mask=pad))[:, -self.K:]          # [B, K, d]
            return self.head(er, h)

    class GapMLP(nn.Module):
        """Linear(in, mlp_hidden) -> GELU -> Dropout -> Linear(mlp_hidden, K * d_model) -> h_1..h_K -> same head.
        Input [e_r, mean(F_valid), e_r - mean(F_valid)] (3 * dim), or e_r alone when hide_covered."""

        def __init__(self, cfg):
            super().__init__()
            self.K, self.d, self.hide = n_slots(cfg), cfg["d_model"], cfg["hide_covered"]
            in_dim = cfg["dim"] if self.hide else 3 * cfg["dim"]
            self.net = nn.Sequential(nn.Linear(in_dim, cfg["mlp_hidden"]), nn.GELU(), nn.Dropout(cfg["dropout"]),
                                     nn.Linear(cfg["mlp_hidden"], self.K * cfg["d_model"]))
            self.head = SlotHead(cfg)

        def forward(self, er, Fc, fpad):
            if self.hide:
                x = er
            else:
                valid = (~fpad).to(er.dtype)[..., None]                                # [B, c, 1]
                mF = (Fc * valid).sum(1) / valid.sum(1).clamp_min(1.0)
                x = torch.cat([er, mF, er - mF], -1)
            h = self.net(x).view(er.shape[0], self.K, self.d)
            return self.head(er, h)


def build_model(cfg):
    assert torch is not None, "build_model needs torch"
    if cfg["arch"] == "transformer":
        return GapStudent(cfg)
    if cfg["arch"] == "mlp":
        return GapMLP(cfg)
    raise ValueError(f"unknown arch {cfg['arch']!r}")

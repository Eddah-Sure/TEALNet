"""The TEAL network (formerly AtomPropertyNet v3)."""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from .constants import ELEM_FEAT_DIM, LAT_FEAT_DIM, N_SG, N_WYCK

@dataclass
class Config:
    num_types: int = 0
    hidden: int = 256            # atom / graph token width
    edge_hidden: int = 128       # edge state width
    layers: int = 4
    num_rbf: int = 48
    cutoff: float = 8.0          # Angstrom: neighbours beyond it are dropped
    k: int = 16                  # neighbours per atom
    edge_update: bool = True     # edge states are updated in every layer
    angles: bool = True          # three-body (angle) term on the edges
    k_angle: int = 8             # nearest neighbours l used in the angle term j-i-l
    num_abf: int = 16            # basis functions for cos(angle)
    tri_hidden: int = 64         # width of the three-body term
    atom_readout: bool = True    # per-atom contribution added to the pooled head
    dropout: float = 0.0
    lattice: str = 'reduced'     # 'reduced' (Niggli-reduced primitive cell) or 'raw'
    label_drop: float = 0.3      # share of training crystals with ALL symmetry labels hidden
    wyck_drop: float = 0.15      # further share with only the Wyckoff letters hidden (group kept)
    symprec: float = 0.1         # spglib tolerance used for the labels
    pool: str = 'mean'           # 'mean' for intensive properties, 'sum' for extensive

def mlp(i, h, o):
    return nn.Sequential(nn.Linear(i, h), nn.SiLU(), nn.Linear(h, o))

class AngleUpdate(nn.Module):
    """Three-body term. The edge i<-j is updated from the other edges i<-l of the same
    atom and the angle between them:

        e_ij = e_ij + MLP( mean_l SiLU( A e_ij + B e_il + C basis(cos angle(j, i, l)) ) )

    l runs over the k_angle nearest neighbours of i, so the cost per atom is
    k * k_angle small vectors; everything after the mean is per edge."""

    def __init__(self, E, T, A):
        super().__init__()
        self.norm = nn.LayerNorm(E)
        self.lin_j = nn.Linear(E, T)
        self.lin_l = nn.Linear(E, T, bias=False)
        self.lin_a = nn.Linear(A, T, bias=False)
        self.out = nn.Sequential(nn.Linear(T, E), nn.SiLU(), nn.Linear(E, E))

    def forward(self, e, abf, pair, inv_cnt):
        """e (B,N,K,E), abf (B,N,K,Ka,A), pair (B,N,K,Ka,1) float, inv_cnt (B,N,K,1)."""
        ka = abf.size(3)
        x = self.norm(e)
        t = self.lin_j(x).unsqueeze(3) + self.lin_l(x[:, :, :ka]).unsqueeze(2) + self.lin_a(abf)
        t = (F.silu(t) * pair).sum(3) * inv_cnt
        return e + self.out(t)

class MessageLayer(nn.Module):
    """Edge-conditioned message passing with edge states and a graph-level state.

        m_ij = MLP(h_i, h_j, e_ij, g)
        e_ij = e_ij + W m_ij                         (if edge_update)
        h_i  = h_i + MLP(h_i, mean_j m_ij, g)
        g    = g + MLP(g, mean_i h_i)"""

    def __init__(self, H, E, edge_update=True, dropout=0.0):
        super().__init__()
        self.norm_h, self.norm_g, self.norm_p = nn.LayerNorm(H), nn.LayerNorm(H), nn.LayerNorm(H)
        self.norm_e = nn.LayerNorm(E)
        self.recv = nn.Linear(H, H)
        self.send = nn.Linear(H, H, bias=False)
        self.edge = nn.Linear(E, H, bias=False)
        self.glob = nn.Linear(H, H, bias=False)
        self.msg = nn.Sequential(nn.SiLU(), nn.Linear(H, H), nn.SiLU())
        self.edge_out = nn.Linear(H, E) if edge_update else None
        self.upd = mlp(3 * H, H, H)
        self.gupd = mlp(2 * H, H, H)
        self.drop = nn.Dropout(dropout)

    def forward(self, h, e, g, flat_nbr, vf, inv_deg, mf):
        """h (B,N,H), e (B,N,K,E), g (B,H); flat_nbr (B*N*K,) index into the B*N atoms,
        vf (B,N,K,1) valid edges, inv_deg (B,N,1), mf (B,N) real atoms."""
        B, N, K, _ = e.shape
        H = h.size(-1)
        x, gc = self.norm_h(h), self.norm_g(g)
        # atoms are projected BEFORE the gather: the per-edge work is one sum
        sj = self.send(x).reshape(B * N, H)[flat_nbr].view(B, N, K, H)
        m = self.msg(self.recv(x).unsqueeze(2) + sj + self.edge(self.norm_e(e))
                     + self.glob(gc)[:, None, None, :]) * vf
        if self.edge_out is not None:
            e = e + self.edge_out(m) * vf
        agg = self.drop(m.sum(2) * inv_deg)
        h = (h + self.drop(self.upd(torch.cat([x, agg, gc.unsqueeze(1).expand(-1, N, -1)], -1)))) * mf.unsqueeze(-1)
        pooled = (self.norm_p(h) * mf.unsqueeze(-1)).sum(1) / mf.sum(1, keepdim=True).clamp(min=1.0)
        return h, e, g + self.gupd(torch.cat([gc, pooled], -1))


class TEAL(nn.Module):
    """TEAL: Tokens, Edges, Angles, Lattice.

    Atom tokens, edge states and a graph token are updated in ``cfg.layers``
    message-passing layers. Each layer first refines the edge states with a
    three-body angular term (``AngleUpdate``) and then updates edges, atoms and the
    graph token (``MessageLayer``). Space-group and Wyckoff labels are optional:
    the mask ids ``N_SG`` / ``N_WYCK`` stand for an unknown label.

    Training-split statistics (element table, Wyckoff table, lattice and target
    normalisation, vocabulary) are stored as buffers and set with ``install``, so a
    checkpoint is self-contained.
    """

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        H, E = cfg.hidden, cfg.edge_hidden
        # atom token = four additive pieces
        self.type_emb = nn.Embedding(cfg.num_types, H)
        self.elem_proj = nn.Linear(ELEM_FEAT_DIM, H)
        self.wyck_emb = nn.Embedding(N_WYCK + 1, H)           # last row = [MASK]
        self.wk_proj = nn.Linear(2, H)
        # graph token = lattice + space group
        self.lat_proj = mlp(LAT_FEAT_DIM, H, H)
        self.sg_emb = nn.Embedding(N_SG + 1, H)               # last row = [MASK]
        # edge state from the distance
        self.edge_in = nn.Sequential(nn.Linear(cfg.num_rbf, E), nn.SiLU(), nn.Linear(E, E))
        self.layers = nn.ModuleList([MessageLayer(H, E, cfg.edge_update, cfg.dropout)
                                     for _ in range(cfg.layers)])
        self.angle_layers = (nn.ModuleList([AngleUpdate(E, cfg.tri_hidden, cfg.num_abf)
                                            for _ in range(cfg.layers)]) if cfg.angles else None)
        self.out_h, self.out_g = nn.LayerNorm(H), nn.LayerNorm(H)
        self.head = mlp(2 * H, H, 1)
        self.atom_head = mlp(H, H, 1) if cfg.atom_readout else None

        self.register_buffer('rbf_centers', torch.linspace(0.0, cfg.cutoff, cfg.num_rbf))
        self.register_buffer('abf_centers', torch.linspace(-1.0, 1.0, cfg.num_abf))
        self.register_buffer('elem_feat', torch.zeros(cfg.num_types, ELEM_FEAT_DIM))
        self.register_buffer('wk_feat', torch.zeros(N_SG + 1, N_WYCK + 1, 2))
        self.register_buffer('lat_mean', torch.zeros(LAT_FEAT_DIM))
        self.register_buffer('lat_std', torch.ones(LAT_FEAT_DIM))
        self.register_buffer('y_mean', torch.tensor(0.0))
        self.register_buffer('y_std', torch.tensor(1.0))
        self.register_buffer('atomic_numbers', torch.zeros(cfg.num_types, dtype=torch.long))

    def install(self, stats):
        with torch.no_grad():
            self.elem_feat.copy_(torch.as_tensor(stats['elem_feat']))
            self.wk_feat.copy_(torch.as_tensor(stats['wk_feat']))
            self.lat_mean.copy_(torch.as_tensor(stats['lat_mean'], dtype=torch.float32))
            self.lat_std.copy_(torch.as_tensor(stats['lat_std'], dtype=torch.float32))
            self.y_mean.fill_(float(stats['y_mean']))
            self.y_std.fill_(float(stats['y_std']))
            self.atomic_numbers.copy_(torch.as_tensor(stats['atomic_numbers']))

    def geometry(self, vec, mask):
        """Edge features from the neighbour vectors. vec (B,N,K,3), mask (B,N)."""
        cfg = self.cfg
        vec = vec.float()
        dist = vec.norm(dim=-1)
        valid = mask.unsqueeze(-1) & (dist < cfg.cutoff)                       # (B,N,K)
        vf = valid.unsqueeze(-1).float()
        width = cfg.cutoff / cfg.num_rbf
        d = dist.clamp(max=cfg.cutoff)
        env = 0.5 * (torch.cos(math.pi * d / cfg.cutoff) + 1.0)                # smooth cut-off
        rbf = torch.exp(-((d.unsqueeze(-1) - self.rbf_centers) / width) ** 2) * env.unsqueeze(-1) * vf
        inv_deg = 1.0 / vf.sum(2).clamp(min=1.0)                               # (B,N,1)
        abf = pair = inv_cnt = None
        if cfg.angles:
            ka = min(cfg.k_angle, vec.size(2))
            u = vec / dist.clamp(min=1e-6).unsqueeze(-1)
            cos = torch.einsum('bnjc,bnlc->bnjl', u, u[:, :, :ka])             # (B,N,K,Ka)
            aw = 2.0 / (cfg.num_abf - 1)
            abf = torch.exp(-((cos.unsqueeze(-1) - self.abf_centers) / aw) ** 2)
            pv = valid.unsqueeze(3) & valid[:, :, :ka].unsqueeze(2)
            K = vec.size(2)
            same = torch.eye(K, ka, dtype=torch.bool, device=vec.device)       # the edge itself
            pair = (pv & ~same).unsqueeze(-1).float()                          # (B,N,K,Ka,1)
            inv_cnt = 1.0 / pair.sum(3).clamp(min=1.0)                         # (B,N,K,1)
        return rbf, vf, inv_deg, abf, pair, inv_cnt

    def forward(self, types, wyck, sg, nbr, vec, lat, mask):
        """Standardised prediction (B,). types/wyck (B,N) and sg (B,) may hold the
        [MASK] ids (N_WYCK / N_SG) when the symmetry labels are not known."""
        B, N = mask.shape
        mf = mask.float()
        h = (self.type_emb(types) + self.elem_proj(self.elem_feat[types])
             + self.wyck_emb(wyck) + self.wk_proj(self.wk_feat[sg.unsqueeze(1), wyck]))
        h = h * mf.unsqueeze(-1)
        g = self.lat_proj((lat.float() - self.lat_mean) / self.lat_std) + self.sg_emb(sg)
        rbf, vf, inv_deg, abf, pair, inv_cnt = self.geometry(vec, mask)
        e = self.edge_in(rbf) * vf
        flat_nbr = (nbr + torch.arange(B, device=nbr.device).view(B, 1, 1) * N).reshape(-1)
        for i, layer in enumerate(self.layers):
            if self.angle_layers is not None:
                e = self.angle_layers[i](e, abf, pair, inv_cnt) * vf
            h, e, g = layer(h, e, g, flat_nbr, vf, inv_deg, mf)
        hn = self.out_h(h)
        cnt = mf.sum(1).clamp(min=1.0) if self.cfg.pool == 'mean' else torch.ones_like(mf[:, 0])
        pooled = (hn * mf.unsqueeze(-1)).sum(1) / cnt.unsqueeze(-1)
        out = self.head(torch.cat([pooled, self.out_g(g)], -1)).squeeze(-1)
        if self.atom_head is not None:
            out = out + (self.atom_head(hn).squeeze(-1) * mf).sum(1) / cnt
        return out

    def predict(self, batch, labels='full'):
        """Property in real units, (B,). labels: 'full' (group + Wyckoff), 'sg' (group only),
        'none'; True / False are accepted for 'full' / 'none'. Crystals whose labels could
        not be computed are always predicted without them."""
        labels = 'full' if labels is True else 'none' if labels is False else labels
        wyck, sg = batch['wyck'], batch['sg']
        if labels in ('sg', 'none'):
            wyck = torch.full_like(wyck, N_WYCK)
        if labels == 'none':
            sg = torch.full_like(sg, N_SG)
        ok = batch.get('lab_ok')
        if ok is not None:
            wyck = wyck.masked_fill(~ok.unsqueeze(1), N_WYCK)
            sg = sg.masked_fill(~ok, N_SG)
        out = self(batch['types'], wyck, sg, batch['nbr'], batch['vec'], batch['lat'], batch['mask'])
        return out.float() * self.y_std + self.y_mean


# Backwards-compatible name used in earlier drafts and notebooks.
AtomPropertyNet = TEAL

__all__ = ["Config", "TEAL", "AtomPropertyNet", "AngleUpdate", "MessageLayer", "mlp"]

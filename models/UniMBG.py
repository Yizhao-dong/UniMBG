from copy import deepcopy
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

from .contrast import InBatchContrast, QueueContrast

DEFAULT_WIDTH = 512
DEFAULT_RECON_LOSS = 'mse_bce'
DEFAULT_CONTRAST = 'in_batch'


class Graph(NamedTuple):
    nodes: torch.Tensor
    edges: torch.Tensor


class GNN(nn.Module):
    def __init__(self, features, width, output):
        super().__init__()
        self.first = nn.Linear(features, width)
        self.second = nn.Linear(width, output)

    def forward(self, graph):
        x, a = graph
        transition = F.normalize(a + torch.eye(a.size(-1), device=a.device, dtype=a.dtype),
                                 p=1, dim=-1)
        h = F.relu(self.first(transition @ x))
        return self.second(transition @ h)


def mlp_decoder(width, regions):
    return nn.Sequential(nn.Linear(width, width), nn.ReLU(), nn.Linear(width, regions))


class BrainEncoder(nn.Module):
    def __init__(self, regions, width):
        super().__init__()
        self.functional = GNN(regions, width, width)
        self.structural = GNN(regions, width, width)

    def forward(self, fc, sc):
        zf = self.functional(Graph(fc, fc))
        zs = self.structural(Graph(sc, sc))
        return torch.cat([zf, zs], dim=-1).flatten(1)


def classifier(regions, width, hidden=256, dropout=0.0):
    first = nn.Linear(2 * regions * width, hidden)
    last = nn.Linear(hidden, 2)
    for layer in (first, last):
        nn.init.xavier_uniform_(layer.weight)
        nn.init.zeros_(layer.bias)
    layers = [first, nn.LeakyReLU()]
    if dropout:
        layers.append(nn.Dropout(dropout))
    return nn.Sequential(*layers, last)


def reconstruct_mse(features, target):
    edges = features @ features.mT
    feature_loss = F.mse_loss(features, target, reduction='sum')
    edge_loss = F.mse_loss(edges, target, reduction='sum')
    return Graph(features, edges), feature_loss + edge_loss


def reconstruct_mse_bce(raw_x, raw_edges, target, rows, functional, fc_threshold):
    diag = torch.eye(target.size(-1), dtype=torch.bool, device=target.device)
    x = (raw_x + raw_x.mT) * 0.5
    logits = (raw_edges + raw_edges.mT) * 0.5
    target = (target + target.mT) * 0.5
    if functional:
        features = x.tanh().masked_fill(diag, 1.)
        labels = (target > fc_threshold).to(logits.dtype)
    else:
        features = x.sigmoid().masked_fill(diag, 0.)
        labels = (target > .5).to(logits.dtype)

    use_x = rows.unsqueeze(-1) & ~diag
    use_edges = (rows.unsqueeze(-1) | rows.unsqueeze(-2)).triu(diagonal=1)
    mse = F.mse_loss(features, target, reduction='none')
    bce = F.binary_cross_entropy_with_logits(logits, labels, reduction='none')
    feature = (mse * use_x).sum((-2, -1)) / use_x.sum((-2, -1))
    edge = (bce * use_edges).sum((-2, -1)) / use_edges.sum((-2, -1))
    graph = Graph(features, logits.sigmoid().masked_fill(diag, 0.))
    return graph, (feature + edge).mean() * target.size(0)


def pool_views(network, *views):
    graphs = Graph(torch.stack([v.nodes for v in views], dim=1),
                   torch.stack([v.edges for v in views], dim=1))
    return network(graphs).mean(dim=-2)


class UniMBG(nn.Module):
    def __init__(self, regions, width=DEFAULT_WIDTH, ratio=0.5, tau=0.2, ema=0.99,
                 recon_loss=DEFAULT_RECON_LOSS, contrast=DEFAULT_CONTRAST,
                 fc_threshold=None, queue_size=None):
        super().__init__()
        if regions < 2 or width < 1 or not 0 < ratio < 1 or not 0 <= ema < 1:
            raise ValueError('Check regions, width, mask ratio and EMA coefficient')
        if recon_loss not in ('mse_bce', 'mse') or contrast not in ('in_batch', 'queue'):
            raise ValueError('Unknown reconstruction or contrastive objective')
        if recon_loss == 'mse_bce':
            fc_threshold = 0.3 if fc_threshold is None else fc_threshold
            if not -1 <= fc_threshold <= 1:
                raise ValueError('FC threshold must be in [-1, 1]')
        elif fc_threshold is not None:
            raise ValueError('An FC threshold applies only to mse_bce')
        if contrast == 'in_batch' and queue_size is not None:
            raise ValueError('A queue size applies only to queue contrast')
        self.recon_loss = recon_loss
        self.mask_count = min(regions - 1, max(1, int(ratio * regions)))
        self.ema = ema
        self.fc_threshold = fc_threshold
        self.tokens = nn.Parameter(torch.zeros(2, regions))
        self.encoder = BrainEncoder(regions, width)
        self.decode_fc = mlp_decoder(width, regions)
        self.decode_sc = mlp_decoder(width, regions)
        if recon_loss == 'mse_bce':
            with torch.random.fork_rng(devices=[]):
                self.edge_heads = nn.ModuleList([mlp_decoder(width, regions) for _ in range(2)])
        self.key_encoder = deepcopy(self.encoder).requires_grad_(False)
        if contrast == 'queue':
            self.contrast = QueueContrast(tau, 256 if queue_size is None else queue_size)
        else:
            self.contrast = InBatchContrast(tau)

    def decode(self, hidden, target, rows, modality):
        decoder = self.decode_fc if modality == 0 else self.decode_sc
        features = decoder(hidden)
        if self.recon_loss == 'mse':
            return reconstruct_mse(features, target)
        logits = self.edge_heads[modality](hidden)
        return reconstruct_mse_bce(features, logits, target, rows, modality == 0, self.fc_threshold)

    def sample(self, fc):
        ranks = torch.rand(fc.shape[:2], device=fc.device)
        rows = ranks.topk(self.mask_count, dim=1).indices
        return torch.zeros_like(ranks, dtype=torch.bool).scatter_(1, rows, True)

    def mask(self, graph, subset, complement=False):
        rows = ~subset if complement else subset
        nodes, edges = graph
        values = torch.where(rows[..., None], self.tokens[int(complement)], nodes)
        return Graph(values, edges)

    def forward(self, fc, sc, ids):
        subset = self.sample(fc)
        f, s = Graph(fc, fc), Graph(sc, sc)
        fm = self.mask(f, subset)
        scmp = self.mask(s, subset, True)
        encode_f, encode_s = self.encoder.functional, self.encoder.structural
        hf, hs = encode_f(fm), encode_s(scmp)
        rf, rec_f = self.decode(hf, fc, subset, 0)
        rs, rec_s = self.decode(hs, sc, ~subset, 1)
        rf_c = self.mask(rf, subset, True)
        rs_m = self.mask(rs, subset)
        qf = pool_views(encode_f, self.mask(f, subset, True), rf_c)
        qs = pool_views(encode_s, self.mask(s, subset), rs_m)
        with torch.no_grad():
            key_f, key_s = self.key_encoder.functional, self.key_encoder.structural
            f_original, f_rec_m, f_rec_c = pool_views(
                key_f, fm, self.mask(rf, subset), rf_c
            ).unbind(dim=1)
            s_original, s_rec_m, s_rec_c = pool_views(
                key_s, scmp, rs_m, self.mask(rs, subset, True)
            ).unbind(dim=1)
            kf = torch.stack((f_original, f_rec_m, s_rec_c), dim=1)
            ks = torch.stack((s_original, s_rec_m, f_rec_c), dim=1)
        queries = torch.stack([qf, qs], dim=1)
        keys = torch.stack([kf, ks], dim=1)
        cl_f, cl_s = self.contrast(ids, queries, keys)
        return dict(rec_f=rec_f, rec_s=rec_s, cl_f=cl_f, cl_s=cl_s)

    @torch.no_grad()
    def after_update(self):
        for target, online in zip(self.key_encoder.parameters(), self.encoder.parameters()):
            target.lerp_(online, 1 - self.ema)

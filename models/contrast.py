import torch
from torch import nn
from torch.nn import functional as F


class InBatchContrast(nn.Module):
    def __init__(self, temperature):
        super().__init__()
        if not 0 < temperature < float('inf'):
            raise ValueError('Temperature must be finite and positive')
        self.temperature = temperature

    def candidates(self, ids, keys):
        return ids, keys

    def forward(self, ids, queries, keys):
        if ids.ndim != 1 or ids.numel() != queries.size(0) or keys.size(0) != ids.numel():
            raise ValueError('Expected one ID per paired graph')
        if ids.numel() < 2 or ids.eq(ids[0]).all():
            raise ValueError('Contrast requires at least two different subjects in a batch')
        key_ids, keys = self.candidates(ids, keys.detach())
        q = F.normalize(queries, dim=-1)
        k = F.normalize(keys.transpose(0, 1).flatten(1, 2), dim=-1)
        scores = torch.einsum('bmvd,mkd->bmvk', q, k) / self.temperature
        same = ids[:, None].eq(key_ids[None, :]).repeat_interleave(keys.size(2), dim=1)
        positive = same[:, None, None, :]
        log_neg = scores.masked_fill(positive, -torch.inf).logsumexp(-1)
        pos = scores.masked_fill(~positive, 0).sum(-1) / positive.sum(-1)
        return (log_neg - pos).mean(dim=(0, 2))


class QueueContrast(InBatchContrast):
    def __init__(self, temperature, capacity):
        super().__init__(temperature)
        if capacity < 2:
            raise ValueError('The key queue needs room for at least two subjects')
        self.capacity = capacity
        self.register_buffer('key_ids', None, persistent=False)
        self.register_buffer('keys', None, persistent=False)

    @torch.no_grad()
    def candidates(self, ids, keys):
        if len(ids) > self.capacity:
            raise ValueError('The key queue must fit the current batch')
        if self.key_ids is not None:
            ids = torch.cat((self.key_ids, ids))[-self.capacity:]
            keys = torch.cat((self.keys, keys))[-self.capacity:]
        if self.training:
            self.key_ids = ids
            self.keys = keys
        return ids, keys

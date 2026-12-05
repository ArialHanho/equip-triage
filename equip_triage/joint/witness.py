"""Witness evidence attention: learn memo semantics, then compose source agreement.

Local byte features and pre-norm attention read two semantic roles per memo.
Source distributions stay separate from semantic distributions. The final
agreement operation is an explicit task prior, not a learned fault diagnosis.
"""

import math
import re
import torch
from torch import nn
from torch.nn import functional as F

from .sources import MAX_BYTES


class PreNormBlock(nn.Module):
    def __init__(self, width, heads=4):
        super().__init__()
        self.heads = heads
        self.norm1, self.norm2 = nn.LayerNorm(width), nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.merge = nn.Linear(width, width)
        self.ff = nn.Sequential(nn.Linear(width, 3 * width), nn.GELU(),
                                nn.Linear(3 * width, width))

    def forward(self, x, valid):
        b, n, w = x.shape
        q, k, v = self.qkv(self.norm1(x)).reshape(
            b, n, 3, self.heads, w // self.heads
        ).permute(2, 0, 3, 1, 4).unbind(0)
        scores = q @ k.transpose(-1, -2) / math.sqrt(w // self.heads)
        weights = scores.masked_fill(~valid[:, None, None, :], -torch.inf).softmax(-1)
        mixed = (weights @ v).transpose(1, 2).reshape(b, n, w)
        x = x + self.merge(mixed)
        return (x + self.ff(self.norm2(x))) * valid[..., None]


class MemoRoles(nn.Module):
    """Two learned token queries for channel and current claim; no keyword parser."""

    def __init__(self, width, *, local=True, anchored=False):
        super().__init__()
        self.token = nn.Embedding(258, width, padding_idx=0)
        self.position = nn.Embedding(MAX_BYTES + 1, width)
        self.local = local
        self.anchored = anchored
        if local:
            self.conv3 = nn.Conv1d(width, width, 3, padding=1)
            self.conv5 = nn.Conv1d(width, width, 5, padding=2)
        self.blocks = nn.ModuleList([PreNormBlock(width), PreNormBlock(width)])
        self.norm = nn.LayerNorm(width)
        self.roles = nn.Parameter(torch.randn(2, width) / math.sqrt(width))
        self.keys = nn.Linear(width, width)
        self.channel, self.claim = nn.Linear(width, 3), nn.Linear(width, 3)
        if anchored:
            self.condition = nn.Linear(width, width)
            self.relative = nn.Embedding(65, 1)
            nn.init.zeros_(self.relative.weight)

    def forward(self, texts):
        device = self.token.weight.device
        encoded = [[1, *(n + 2 for n in s.casefold().encode('utf-8'))] for s in texts]
        n = max(map(len, encoded))
        if n > MAX_BYTES + 1:
            raise ValueError('Memo exceeds the complete-row byte window')
        ids = torch.tensor([x + [0] * (n - len(x)) for x in encoded], device=device)
        valid = ids.ne(0)
        x = self.token(ids)
        if self.local:
            y = x.transpose(1, 2)
            x = x + F.gelu(self.conv3(y)).transpose(1, 2) + F.gelu(self.conv5(y)).transpose(1, 2)
        return self.read_roles(x, valid)

    def read_roles(self, x, valid, *, absolute_position=True, local_values=None):
        n, device = x.size(1), x.device
        grounded = getattr(self, 'grounded', False)
        if grounded:
            raw = x if local_values is None else local_values
            raw = raw * valid[..., None]
            yy = raw.transpose(1,2)
            local_values = self.value_norm(raw + sum(
                F.gelu(layer(yy)).transpose(1,2) for layer in self.value_local))
            local_values = local_values * valid[..., None]
        if absolute_position:
            x = x + self.position(torch.arange(n, device=device))
        x = x * valid[..., None]
        for block in self.blocks:
            x = block(x, valid)
        x = self.norm(x)
        scores = torch.einsum('rw,btw->brt', self.roles, self.keys(x)) / math.sqrt(x.size(-1))
        weights = scores.masked_fill(~valid[:, None, :], -torch.inf).softmax(-1)
        self.claim_weights = weights[:, 1]
        role = weights @ (local_values if grounded else x)
        if self.anchored:
            # A soft channel anchor conditions the claim query and relative bias.
            # Neither anchor positions nor semantic spans are supplied as labels.
            query = self.roles[1] + self.condition(role[:, 0])
            claim_scores = torch.einsum('bw,btw->bt', query, self.keys(x)) / math.sqrt(x.size(-1))
            pos = torch.arange(n, device=device)
            relative = self.relative((pos[None, :] - pos[:, None]).clamp(-32, 32) + 32).squeeze(-1)
            claim_scores = claim_scores + weights[:, 0] @ relative
            claim_weights = claim_scores.masked_fill(~valid, -torch.inf).softmax(-1)
            self.claim_weights = claim_weights
            role = torch.stack((role[:, 0], (claim_weights[..., None] * x).sum(1)), 1)
        return self.channel(role[:, 0]).softmax(-1), self.claim(role[:, 1]).softmax(-1)


class WordMemoRoles(MemoRoles):
    """Compose open-vocabulary words from bytes before contextual role attention.

    A plain Unicode boundary tokenizer retains punctuation and supplies no status
    dictionary. The word vocabulary is built only within the batch, not trained
    on evaluation data; every word is composed by the same character convolutions.
    """

    def __init__(self, width, *, grounded=False):
        super().__init__(width, local=False)
        self.grounded = grounded
        self.word_conv = nn.ModuleList([nn.Conv1d(width, width, k, padding=k//2)
                                       for k in (3, 5)])
        self.word_project = nn.Linear(2 * width, width)
        self.word_norm = nn.LayerNorm(width)
        if grounded:
            self.value_local = nn.ModuleList([nn.Conv1d(width,width,k,padding=k//2)
                                              for k in (3,5)])
            self.value_norm = nn.LayerNorm(width)
            self.claim = nn.Sequential(nn.Linear(width,width), nn.GELU(), nn.Linear(width,3))

    def word_states(self, texts):
        device = self.token.weight.device
        if any(len(s.encode('utf-8')) > MAX_BYTES for s in texts):
            raise ValueError('Memo exceeds the complete-row byte window')
        lexicon = {'': 0}
        sequences, offsets = [], []
        for text in texts:
            matches = list(re.finditer(r'\w+|[^\w\s]', text, flags=re.UNICODE))
            words = [m.group().casefold() for m in matches]
            offsets.append([(-1,-1)] + [(m.start(),m.end()) for m in matches])
            sequences.append([0] + [lexicon.setdefault(w, len(lexicon)) for w in words])
        self.word_offsets = offsets
        encoded = [[1, *(b+2 for b in w.encode('utf-8'))] for w in lexicon]
        n = max(map(len, encoded))
        ids = torch.tensor([x+[0]*(n-len(x)) for x in encoded], device=device)
        valid_chars = ids.ne(0)
        chars = self.token(ids).transpose(1, 2)
        local = [F.gelu(layer(chars)).masked_fill(~valid_chars[:, None], -torch.inf).amax(-1)
                 for layer in self.word_conv]
        words = self.word_norm(self.word_project(torch.cat(local, -1)))
        length = max(map(len, sequences))
        wi = torch.tensor([s+[0]*(length-len(s)) for s in sequences], device=device)
        valid = torch.arange(length, device=device)[None] < torch.tensor(
            [len(s) for s in sequences], device=device)[:, None]
        return words[wi] * valid[..., None], valid

    def forward(self, texts):
        return self.read_roles(*self.word_states(texts))


class ScopedMemoRoles(WordMemoRoles):
    """Entity-relative claim attention with learned cross-clause interpretation.

    Capital A/B tokens bind the schema's observed channel names. The claim reader
    receives signed token distance and clause distance from that entity. It still
    reads the entire sentence, including a current claim beyond a clause break.
    No status dictionary, current-value span, or fault label is supplied at inference.
    """

    def __init__(self, width, *, grounded=False):
        super().__init__(width, grounded=grounded)
        self.relative_token = nn.Embedding(65, width)
        self.relative_clause = nn.Embedding(7, width)

    def forward(self, texts):
        x, valid = self.word_states(texts)
        device, length = x.device, x.size(1)
        distances, clauses, channels = [], [], []
        for text in texts:
            raw = re.findall(r'\w+|[^\w\s]', text, flags=re.UNICODE)
            refs = [(i+1, w) for i, w in enumerate(raw) if w in ('A','B')]
            known = len(refs)==1
            anchor, channel = refs[0] if known else (0, None)
            # Clause numbers are structural punctuation features, never claim labels.
            groups, group = [0], 0
            for word in raw:
                groups.append(group)
                if word in ('.',';'):
                    group += 1
            anchor_group = groups[anchor]
            distances.append([max(-32,min(32,i-anchor))+32 for i in range(length)])
            clauses.append([max(-3,min(3,g-anchor_group))+3 for g in groups]
                           + [3]*(length-len(groups)))
            channels.append(('A','B').index(channel) if known else 2)
        distance = torch.tensor(distances, device=device)
        clause = torch.tensor(clauses, device=device)
        context = x + self.relative_token(distance) + self.relative_clause(clause)
        _, claim = self.read_roles(context, valid, absolute_position=False, local_values=x)
        channel = F.one_hot(torch.tensor(channels,device=device),3).to(claim.dtype)
        unknown = torch.zeros_like(claim)
        unknown[:,2] = 1
        claim = torch.where(channel[:,2,None].bool(), unknown, claim)
        return channel, claim


class WitnessEncoder(nn.Module):
    def __init__(self, width=64, *, local=True, anchored=False, words=False, scoped=False, grounded=False):
        super().__init__()
        self.memo = (ScopedMemoRoles(width,grounded=grounded) if scoped else WordMemoRoles(width) if words
                     else MemoRoles(width, local=local, anchored=anchored))
        # Nonnegative rates learn temporal selectivity without changing row scope.
        self.note_age = nn.Parameter(torch.tensor(1.0))
        self.log_order = nn.Parameter(torch.tensor(1.0))
        self.log_age = nn.Parameter(torch.tensor(0.0))
        self.note_null = nn.Parameter(torch.tensor(-3.0))
        self.log_null = nn.Parameter(torch.tensor(-3.0))

    def forward(self, b):
        if b.channels is None or b.bands is None:
            raise ValueError('Witness requires typed batch() inputs')
        # Encode only actual memo texts; no metadata or labels enter the text reader.
        memo_ids = b.row_ids[b.modalities.eq(2)].unique().tolist()
        lookup = torch.zeros(len(b.texts), dtype=torch.long, device=b.row_ids.device)
        texts = [''] + [b.texts[i] for i in memo_ids]
        for j, idx in enumerate(memo_ids, 1):
            lookup[idx] = j
        channels, claims = self.memo(texts)
        row_channel, row_claim = channels[lookup[b.row_ids]], claims[lookup[b.row_ids]]
        slots = torch.arange(2, device=b.row_ids.device)
        owned = b.owners[:, None, :].eq(slots[None, :, None])
        memo_ok = owned & b.modalities[:, None, :].eq(2)
        log_ok = owned & b.modalities[:, None, :].eq(1)
        note_scores = -F.softplus(self.note_age) * b.ages[:, None, :].float() / 3
        note_scores = note_scores.expand(-1, 2, -1).masked_fill(~memo_ok, -torch.inf)
        note_scores = torch.cat((note_scores, self.note_null.expand(b.row_ids.size(0), 2, 1)), -1)
        nw = note_scores.softmax(-1)
        unknown = torch.zeros(b.row_ids.size(0), 1, 3, device=b.row_ids.device)
        unknown[..., 2] = 1
        pc = nw @ torch.cat((row_channel, unknown), 1)
        pm = nw @ torch.cat((row_claim, unknown), 1)
        # Channel alignment and relative recency jointly determine log attention.
        ch = (b.channels - 1).clamp_min(0)[:, None, :].expand(-1, 2, -1)
        match = pc.gather(2, ch).clamp_min(1e-8).log()
        recency = F.softplus(self.log_order) * b.order[:, None, :].float()
        recency = recency - F.softplus(self.log_age) * b.ages[:, None, :].float() / 3
        log_scores = (match + recency).masked_fill(~log_ok, -torch.inf)
        # Unknown channel and missing memo can explicitly allocate mass to null.
        null_score = self.log_null + pc[..., 2].clamp_min(1e-8).log()
        log_scores = torch.cat((log_scores, null_score[..., None]), -1)
        lw = log_scores.softmax(-1)
        observed = F.one_hot((b.bands - 1).clamp_min(0), 3).float()
        pb = lw @ torch.cat((observed, unknown), 1)
        continuing = pm[..., 0] * pb[..., 0]
        cleared = pm[..., 1] * pb[..., 1]
        state = torch.stack((continuing, cleared, 1 - continuing - cleared), -1).clamp_min(1e-8)
        # Release requires opposite, individually supported candidate states.
        direct = torch.stack((state[:, 0, 0] * state[:, 1, 1],
                              state[:, 1, 0] * state[:, 0, 1]), -1)
        direct = torch.cat((direct, 1 - direct.sum(-1, keepdim=True)), -1).clamp_min(1e-8)
        result = dict(state=state.log(), direct=direct.log(), log=log_scores,
                    memo=note_scores, candidate=torch.cat((pc, pm, pb), -1),
                    channel=pc, claim=pm, observed=pb)
        if hasattr(self.memo, 'word_offsets'):
            result.update(claim_token_weights=self.memo.claim_weights,
                          word_offsets=self.memo.word_offsets,
                          memo_index=lookup[b.row_ids])
        return result

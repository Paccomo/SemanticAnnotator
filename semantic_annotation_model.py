import torch
import torch.nn as nn
from torch.nn import functional as F

from block import Block


ID_TO_ROLE = (
    "Agent", "Cause", "Event", "Patient", "Manner", "Means", "Place", "Time", "Depictive", "Result",
)
ROLE_TO_ID = {role: role_id for role_id, role in enumerate(ID_TO_ROLE)}


class SemanticAnnotationModel(nn.Module):
    def __init__(self, vocab_size, n_embed, n_head, n_layer, block_size, dropout, pad_id):
        super().__init__()
        self.token_embedding_table = nn.Embedding(vocab_size, n_embed)
        self.position_embedding_table = nn.Embedding(block_size, n_embed)
        self.blocks = nn.Sequential(*[Block(n_embed, n_head, block_size, dropout) for _ in range(n_layer)])
        self.ln_f = nn.LayerNorm(n_embed)
        self.span_head = nn.Linear(2 * n_embed, len(ID_TO_ROLE))
        self.block_size = block_size
        self.pad_id = pad_id

    def forward(self, idx, spans=None):
        batch_size, T = idx.shape
        if T > self.block_size:
            raise ValueError("Sequence length exceeds block_size")

        padding_mask = idx == self.pad_id
        positions = torch.arange(T, device=idx.device)

        x = self.token_embedding_table(idx) + self.position_embedding_table(positions)
        for block in self.blocks:
            x = block(x, padding_mask=padding_mask)
        token_vectors = self.ln_f(x)

        if spans is None:
            return token_vectors
        if spans.ndim != 2 or spans.shape[1] != 3 or spans.dtype != torch.long:
            raise ValueError("spans must be a torch.long tensor of shape (num_spans, 3)")
        if spans.device != idx.device:
            raise ValueError("spans and idx must be on the same device")

        rows, starts, ends = spans.unbind(dim=1)
        invalid_spans = (rows < 0) | (rows >= batch_size) | (starts < 0) | (starts >= ends) | (ends > T)
        if invalid_spans.any():
            raise ValueError("Each span must have a valid batch row and satisfy 0 <= start < end <= sequence length")

        # Count padding before each token boundary to detect padding anywhere in a span.
        padding_counts = F.pad(padding_mask.cumsum(dim=1), (1, 0))
        if (padding_counts[rows, starts] != padding_counts[rows, ends]).any():
            raise ValueError("Spans must contain only real tokens")

        first_tokens = token_vectors[rows, starts]
        last_tokens = token_vectors[rows, ends - 1]
        span_vectors = torch.cat((first_tokens, last_tokens), dim=-1)
        return self.span_head(span_vectors)

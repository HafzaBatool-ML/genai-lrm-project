"""
Core Transformer building blocks, written from scratch (NO nn.Transformer / nn.MultiheadAttention).

Mask convention (used everywhere):  bool tensor, True = "may attend", False = "blocked".
Shapes are broadcastable to attention scores (B, H, Tq, Tk).
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# ----------------------------------------------------------------------------- masks
def make_padding_mask(ids, pad_id):
    """(B,T) ids -> (B,1,1,T) bool. True where the KEY token is real (not PAD)."""
    return (ids != pad_id)[:, None, None, :]


def make_causal_mask(T, device=None):
    """(1,1,T,T) lower-triangular bool. Query i may attend to keys j <= i."""
    return torch.tril(torch.ones(T, T, dtype=torch.bool, device=device))[None, None]


# ----------------------------------------------------------------------------- attention
def scaled_dot_product_attention(q, k, v, mask=None):
    """q:(B,H,Tq,dk) k,v:(B,H,Tk,dk) mask:(B|1,1|H,Tq|1,Tk) bool.  Returns (out, weights)."""
    dk = q.size(-1)
    scores = q @ k.transpose(-2, -1) / math.sqrt(dk)           # (B,H,Tq,Tk)
    if mask is not None:
        scores = scores.masked_fill(~mask, float("-inf"))
    attn = torch.softmax(scores, dim=-1)                        # rows sum to 1 over allowed keys
    return attn @ v, attn                                       # (B,H,Tq,dk)


class MultiHeadAttention(nn.Module):
    """Used for self-attention (q=k=v source) AND cross-attention (q from decoder, k/v from encoder)."""

    def __init__(self, d_model, n_heads, dropout=0.1):
        super().__init__()
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"
        self.h, self.dk = n_heads, d_model // n_heads
        self.w_q, self.w_k = nn.Linear(d_model, d_model), nn.Linear(d_model, d_model)
        self.w_v, self.w_o = nn.Linear(d_model, d_model), nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(dropout)
        self.last_attn = None  # stored for visualisation / viva demos

    def _split(self, x):   # (B,T,D) -> (B,H,T,dk)
        B, T, _ = x.shape
        return x.view(B, T, self.h, self.dk).transpose(1, 2)

    def forward(self, x_q, x_kv, mask=None):
        q, k, v = self._split(self.w_q(x_q)), self._split(self.w_k(x_kv)), self._split(self.w_v(x_kv))
        out, attn = scaled_dot_product_attention(q, k, v, mask)
        self.last_attn = attn.detach()
        out = out.transpose(1, 2).contiguous().view(x_q.size(0), x_q.size(1), -1)  # (B,Tq,D)
        return self.w_o(self.drop(out))


class FeedForward(nn.Module):
    def __init__(self, d_model, d_ff, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_model, d_ff), nn.GELU(), nn.Dropout(dropout),
                                 nn.Linear(d_ff, d_model))

    def forward(self, x):
        return self.net(x)


class PositionalEncoding(nn.Module):
    """Sinusoidal: PE(pos,2i)=sin(pos/10000^(2i/d)), PE(pos,2i+1)=cos(...)."""

    def __init__(self, d_model, max_len=512, dropout=0.1):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(max_len).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2], pe[:, 1::2] = torch.sin(pos * div), torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)   # (1,max_len,D)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        return self.drop(x + self.pe[:, : x.size(1)])


# ----------------------------------------------------------------------------- blocks (pre-LN)
class EncoderLayer(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, dropout=0.1):
        super().__init__()
        self.attn, self.ffn = MultiHeadAttention(d_model, n_heads, dropout), FeedForward(d_model, d_ff, dropout)
        self.ln1, self.ln2 = nn.LayerNorm(d_model), nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, mask):
        h = self.ln1(x)
        x = x + self.drop(self.attn(h, h, mask))          # residual + self-attn
        return x + self.drop(self.ffn(self.ln2(x)))       # residual + FFN


class DecoderLayer(nn.Module):
    """Masked self-attn -> (optional) cross-attn -> FFN.  cross=False gives a GPT-style block."""

    def __init__(self, d_model, n_heads, d_ff, dropout=0.1, cross=False):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.cross_attn = MultiHeadAttention(d_model, n_heads, dropout) if cross else None
        self.ffn = FeedForward(d_model, d_ff, dropout)
        self.ln1, self.ln2, self.ln3 = (nn.LayerNorm(d_model) for _ in range(3))
        self.drop = nn.Dropout(dropout)

    def forward(self, x, self_mask, enc_out=None, cross_mask=None):
        h = self.ln1(x)
        x = x + self.drop(self.self_attn(h, h, self_mask))
        if self.cross_attn is not None:
            x = x + self.drop(self.cross_attn(self.ln2(x), enc_out, cross_mask))  # Q=decoder, K,V=encoder
        return x + self.drop(self.ffn(self.ln3(x)))

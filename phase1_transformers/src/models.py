"""Three minimal Transformer variants built from src/layers.py."""
import math
import torch
import torch.nn as nn
from .layers import (PositionalEncoding, EncoderLayer, DecoderLayer,
                     make_padding_mask, make_causal_mask)


class Embed(nn.Module):
    def __init__(self, vocab, d_model, max_len, dropout):
        super().__init__()
        self.tok, self.d = nn.Embedding(vocab, d_model), d_model
        self.pos = PositionalEncoding(d_model, max_len, dropout)

    def forward(self, ids):
        return self.pos(self.tok(ids) * math.sqrt(self.d))


# ------------------------------------------------------------------ 1) Encoder-only (BERT-style)
class EncoderClassifier(nn.Module):
    """[CLS]-pooled sequence classifier. Bidirectional attention + padding mask only."""

    def __init__(self, vocab, n_classes, pad_id, d_model=128, n_layers=2, n_heads=4, d_ff=512,
                 max_len=128, dropout=0.1):
        super().__init__()
        self.pad_id = pad_id
        self.embed = Embed(vocab, d_model, max_len, dropout)
        self.layers = nn.ModuleList(EncoderLayer(d_model, n_heads, d_ff, dropout) for _ in range(n_layers))
        self.ln = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, n_classes)

    def forward(self, ids):                       # ids: (B,T), ids[:,0] is the <bos>/[CLS] token
        mask = make_padding_mask(ids, self.pad_id)  # (B,1,1,T)
        x = self.embed(ids)
        for l in self.layers:
            x = l(x, mask)
        return self.head(self.ln(x)[:, 0])         # (B,n_classes)


# ------------------------------------------------------------------ 2) Decoder-only (GPT-style)
class DecoderLM(nn.Module):
    def __init__(self, vocab, pad_id, d_model=192, n_layers=3, n_heads=4, d_ff=768,
                 max_len=128, dropout=0.1):
        super().__init__()
        self.pad_id, self.max_len = pad_id, max_len
        self.embed = Embed(vocab, d_model, max_len, dropout)
        self.layers = nn.ModuleList(DecoderLayer(d_model, n_heads, d_ff, dropout) for _ in range(n_layers))
        self.ln = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab, bias=False)
        self.head.weight = self.embed.tok.weight   # weight tying

    def forward(self, ids):
        T = ids.size(1)
        mask = make_causal_mask(T, ids.device) & make_padding_mask(ids, self.pad_id)  # (B,1,T,T)
        x = self.embed(ids)
        for l in self.layers:
            x = l(x, mask)
        return self.head(self.ln(x))               # (B,T,V)

    @torch.no_grad()
    def generate(self, ids, max_new, eos_id, stop_after=None):
        """Greedy decoding. ids:(B,T0) (no padding assumed -> use B=1 or equal-length prompts)."""
        self.eval()
        for _ in range(max_new):
            if ids.size(1) >= self.max_len:
                break
            nxt = self(ids)[:, -1].argmax(-1, keepdim=True)
            ids = torch.cat([ids, nxt], 1)
            if (nxt == eos_id).all():
                break
        return ids


# ------------------------------------------------------------------ 3) Encoder-Decoder (T5-style)
class Seq2Seq(nn.Module):
    def __init__(self, vocab, pad_id, bos_id, eos_id, d_model=192, n_layers=3, n_heads=4, d_ff=768,
                 max_src=256, max_tgt=32, dropout=0.1):
        super().__init__()
        self.pad_id, self.bos_id, self.eos_id, self.max_tgt = pad_id, bos_id, eos_id, max_tgt
        self.src_embed = Embed(vocab, d_model, max_src, dropout)
        self.tgt_embed = Embed(vocab, d_model, max_tgt, dropout)
        self.enc = nn.ModuleList(EncoderLayer(d_model, n_heads, d_ff, dropout) for _ in range(n_layers))
        self.dec = nn.ModuleList(DecoderLayer(d_model, n_heads, d_ff, dropout, cross=True) for _ in range(n_layers))
        self.enc_ln, self.dec_ln = nn.LayerNorm(d_model), nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab, bias=False)

    def encode(self, src):
        src_mask = make_padding_mask(src, self.pad_id)                 # (B,1,1,Ts)
        x = self.src_embed(src)
        for l in self.enc:
            x = l(x, src_mask)
        return self.enc_ln(x), src_mask

    def decode(self, tgt_in, enc_out, src_mask):
        T = tgt_in.size(1)
        self_mask = make_causal_mask(T, tgt_in.device) & make_padding_mask(tgt_in, self.pad_id)
        x = self.tgt_embed(tgt_in)
        for l in self.dec:
            x = l(x, self_mask, enc_out, src_mask)                     # cross-mask = source padding
        return self.head(self.dec_ln(x))

    def forward(self, src, tgt_in):
        enc_out, src_mask = self.encode(src)
        return self.decode(tgt_in, enc_out, src_mask)                  # (B,Tt,V)

    @torch.no_grad()
    def generate(self, src):
        self.eval()
        enc_out, src_mask = self.encode(src)
        ys = torch.full((src.size(0), 1), self.bos_id, dtype=torch.long, device=src.device)
        for _ in range(self.max_tgt - 1):
            nxt = self.decode(ys, enc_out, src_mask)[:, -1].argmax(-1, keepdim=True)
            ys = torch.cat([ys, nxt], 1)
            if (nxt == self.eos_id).all():
                break
        return ys


def count_params(m):
    return sum(p.numel() for p in m.parameters() if p.requires_grad)

"""Run:  python -m pytest -q tests   (or)   python tests/test_masks.py
These tests are the evidence for the Phase-1 viva on masking/attention correctness."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch, torch.nn.functional as F
from src.layers import (MultiHeadAttention, scaled_dot_product_attention,
                        make_causal_mask, make_padding_mask)
from src.models import EncoderClassifier, DecoderLM, Seq2Seq
from src.tokenizer import CharTokenizer

tok = CharTokenizer(); V, PAD = len(tok), tok.pad_id
torch.manual_seed(0)


def test_sdpa_matches_torch_reference():
    q, k, v = (torch.randn(2, 4, 7, 16) for _ in range(3))
    m = make_causal_mask(7)
    ours, _ = scaled_dot_product_attention(q, k, v, m)
    ref = F.scaled_dot_product_attention(q, k, v, attn_mask=m)   # reference only used in tests
    assert torch.allclose(ours, ref, atol=1e-5)


def test_attention_rows_sum_to_one_and_causal_zeros():
    mha = MultiHeadAttention(32, 4, 0.0).eval()
    x = torch.randn(2, 6, 32); mha(x, x, make_causal_mask(6))
    a = mha.last_attn
    assert torch.allclose(a.sum(-1), torch.ones_like(a.sum(-1)), atol=1e-5)
    assert torch.all(a.triu(1) == 0), "future positions must get exactly 0 attention"


def test_decoder_is_causal():
    m = DecoderLM(V, PAD, 64, 2, 4, 128, 32, 0.0).eval()
    a = torch.randint(4, V, (1, 12)); b = a.clone(); b[0, 8:] = torch.randint(4, V, (4,))  # change future
    assert torch.allclose(m(a)[:, :8], m(b)[:, :8], atol=1e-5), "logits at t<8 must not see tokens >=8"


def test_encoder_ignores_padding():
    m = EncoderClassifier(V, 3, PAD, 64, 2, 4, 128, 32, 0.0).eval()
    x = torch.randint(4, V, (1, 6))
    p1 = torch.cat([x, torch.full((1, 5), PAD)], 1)
    assert torch.allclose(m(x), m(p1), atol=1e-5), "adding PAD tokens must not change the output"


def test_seq2seq_padding_and_causality():
    m = Seq2Seq(V, PAD, tok.bos_id, tok.eos_id, 64, 2, 4, 128, 32, 16, 0.0).eval()
    src = torch.randint(4, V, (1, 10)); srcp = torch.cat([src, torch.full((1, 4), PAD)], 1)
    t = torch.randint(4, V, (1, 8)); t2 = t.clone(); t2[0, 5:] = 7
    assert torch.allclose(m(src, t), m(srcp, t), atol=1e-5)            # cross-attn ignores src PAD
    assert torch.allclose(m(src, t)[:, :5], m(src, t2)[:, :5], atol=1e-5)  # decoder self-attn causal


def test_shapes():
    assert EncoderClassifier(V, 3, PAD)(torch.randint(4, V, (5, 20))).shape == (5, 3)
    assert DecoderLM(V, PAD)(torch.randint(4, V, (5, 20))).shape == (5, 20, V)
    assert Seq2Seq(V, PAD, 1, 2)(torch.randint(4, V, (5, 30)), torch.randint(4, V, (5, 6))).shape == (5, 6, V)


if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"):
            f(); print("PASS", n)

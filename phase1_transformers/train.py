"""
Phase 1 trainer.   python train.py --task {encoder,decoder,seq2seq,all}  [--epochs N --seed S]
Writes to outputs/<task>/ : loss_curve.png, attention_<task>.png, metrics.json, sanity_checks.txt, model.pt
"""
import argparse, json, math, os, random, re, time
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.tokenizer import CharTokenizer
from src import data_gen as dg
from src.models import EncoderClassifier, DecoderLM, Seq2Seq, count_params

tok = CharTokenizer()
dev = "cuda" if torch.cuda.is_available() else "cpu"

# d_model 128-256 | layers 2-4 | heads 2-4 | max_seq_len 128-256   (handout constraints)
CFG = {
    "encoder": dict(d_model=128, n_layers=2, n_heads=4, d_ff=512, max_len=128, epochs=8, lr=1e-3, bs=64, n_train=6000, n_test=600),
    "decoder": dict(d_model=192, n_layers=3, n_heads=4, d_ff=768, max_len=128, epochs=25, lr=1e-3, bs=128, n_train=20000, n_test=500),
    "seq2seq": dict(d_model=192, n_layers=3, n_heads=4, d_ff=768, max_src=256, max_tgt=16, epochs=20, lr=1e-3, bs=64, n_train=12000, n_test=500),
}


def seed_all(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


def batches(items, bs, shuffle):
    idx = list(range(len(items)))
    if shuffle: random.shuffle(idx)
    for i in range(0, len(idx), bs):
        yield [items[j] for j in idx[i:i + bs]]


def T(x): return torch.tensor(x, dtype=torch.long, device=dev)


def schedule(opt, total, warm):
    f = lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))) * 0.95 + 0.05
    return torch.optim.lr_scheduler.LambdaLR(opt, f)


def plot_curves(tr, va, ylabel, title, path, extra=None):
    plt.figure(figsize=(5.5, 3.6))
    plt.plot(range(1, len(tr) + 1), tr, label="train loss"); plt.plot(range(1, len(va) + 1), va, label="val loss")
    if extra: plt.plot(range(1, len(extra[1]) + 1), extra[1], "--", label=extra[0])
    plt.xlabel("epoch"); plt.ylabel(ylabel); plt.title(title); plt.legend(); plt.grid(alpha=.3); plt.tight_layout()
    plt.savefig(path, dpi=150); plt.close()


def plot_attn(attn, labels, title, path):
    """attn: (Tq,Tk) tensor from layer 0, head 0."""
    n = len(labels)
    plt.figure(figsize=(6, 5)); plt.imshow(attn[:n, :n].cpu(), cmap="viridis")
    plt.xticks(range(n), labels, fontsize=6); plt.yticks(range(n), labels, fontsize=6)
    plt.xlabel("key (attended to)"); plt.ylabel("query"); plt.title(title); plt.colorbar(); plt.tight_layout()
    plt.savefig(path, dpi=150); plt.close()


def fit(model, train, val, step_fn, cfg, tag):
    """Generic loop. step_fn(model, batch)->(loss, n_correct, n_items). Returns history dict."""
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=0.01)
    steps = cfg["epochs"] * math.ceil(len(train) / cfg["bs"])
    sch = schedule(opt, steps, warm=max(1, steps // 20))
    H = {"train_loss": [], "val_loss": [], "val_metric": []}
    for ep in range(1, cfg["epochs"] + 1):
        model.train(); tot, n = 0.0, 0
        for b in batches(train, cfg["bs"], True):
            loss, _, _ = step_fn(model, b)
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sch.step()
            tot += loss.item() * len(b); n += len(b)
        model.eval(); vl, vc, vn = 0.0, 0, 0
        with torch.no_grad():
            for b in batches(val, 256, False):
                l, c, k = step_fn(model, b); vl += l.item() * len(b); vc += c; vn += k
        H["train_loss"].append(tot / n); H["val_loss"].append(vl / len(val)); H["val_metric"].append(vc / max(1, vn))
        print(f"[{tag}] ep {ep:02d}  train {H['train_loss'][-1]:.4f}  val {H['val_loss'][-1]:.4f}  val_tok/acc {H['val_metric'][-1]:.3f}", flush=True)
    return H


# =============================================================================== Task 1
def run_encoder(a, out):
    c = CFG["encoder"]; c.update({k: v for k, v in vars(a).items() if k in c and v is not None})
    data = dg.make_classification(c["n_train"] + c["n_test"], seed=a.seed)
    train, test = data[:c["n_train"]], data[c["n_train"]:]
    # hold out disjoint TEXTS: drop test sentences that also appear in train
    seen = {t for t, _ in train}; test = [x for x in test if x[0] not in seen]
    enc = lambda t: tok.encode(t, add_bos=True, max_len=c["max_len"])   # <bos> acts as [CLS]
    model = EncoderClassifier(len(tok), 3, tok.pad_id, c["d_model"], c["n_layers"], c["n_heads"], c["d_ff"], c["max_len"]).to(dev)
    print("trainable params:", count_params(model), "| test items (deduped):", len(test))

    def step(m, b):
        x = T(tok.pad_batch([enc(t) for t, _ in b], c["max_len"])); y = T([l for _, l in b])
        lg = m(x); return F.cross_entropy(lg, y), (lg.argmax(-1) == y).sum().item(), len(b)

    H = fit(model, train, test, step, c, "encoder"); torch.save(model.state_dict(), f"{out}/model.pt")
    plot_curves(H["train_loss"], H["val_loss"], "cross-entropy", "Encoder-only classifier", f"{out}/loss_curve.png", ("val accuracy", H["val_metric"]))

    # per-class accuracy / confusion matrix
    model.eval(); cm = np.zeros((3, 3), int)
    with torch.no_grad():
        for b in batches(test, 256, False):
            p = model(T(tok.pad_batch([enc(t) for t, _ in b], c["max_len"]))).argmax(-1).tolist()
            for (_, y), q in zip(b, p): cm[y, q] += 1
    # sanity checks: hand-written, unseen phrasing
    probes = ["Evaluate the integral of 3x^2 from 0 to 2.",
              "Write a Python function to check whether a string is a palindrome.",
              "All mammals are warm-blooded. A whale is a mammal. Is a whale warm-blooded?"]
    lines = []
    for s in probes:
        with torch.no_grad(): pr = F.softmax(model(T(tok.pad_batch([enc(s)], c["max_len"]))), -1)[0]
        lines.append(f"INPUT: {s}\n  -> predicted: {dg.LABELS[pr.argmax()]}   probs={[round(v, 3) for v in pr.tolist()]}")
    # attention heatmap on one example (layer0, head0)
    s = test[0][0]; x = T(tok.pad_batch([enc(s)], c["max_len"])); model(x)
    plot_attn(model.layers[0].attn.last_attn[0, 0], ["[CLS]"] + list(s), "Encoder L0 H0 (bidirectional, full square)", f"{out}/attention_encoder.png")
    return dict(params=count_params(model), test_acc=H["val_metric"][-1], confusion_matrix=cm.tolist(), labels=dg.LABELS, history=H), lines


# =============================================================================== Task 2
def run_decoder(a, out):
    c = CFG["decoder"]; c.update({k: v for k, v in vars(a).items() if k in c and v is not None})
    train, test = dg.make_lm_split(c["n_train"], c["n_test"], seed=a.seed)
    enc = lambda t: tok.encode(t, add_bos=True, add_eos=True, max_len=c["max_len"])
    model = DecoderLM(len(tok), tok.pad_id, c["d_model"], c["n_layers"], c["n_heads"], c["d_ff"], c["max_len"]).to(dev)
    print("trainable params:", count_params(model))

    def step(m, b):
        ids = tok.pad_batch([enc(e["text"]) for e in b], c["max_len"]); x = T([s[:-1] for s in ids]); y = T([s[1:] for s in ids])
        lg = m(x); loss = F.cross_entropy(lg.reshape(-1, lg.size(-1)), y.reshape(-1), ignore_index=tok.pad_id)
        keep = y != tok.pad_id; return loss, ((lg.argmax(-1) == y) & keep).sum().item(), keep.sum().item()

    H = fit(model, train, test, step, c, "decoder"); torch.save(model.state_dict(), f"{out}/model.pt")
    plot_curves(H["train_loss"], H["val_loss"], "next-token CE", "Decoder-only causal LM", f"{out}/loss_curve.png", ("val token acc", H["val_metric"]))

    def gen(exs):   # batched greedy generation, grouped by prompt length (no padding needed)
        res = {}
        groups = {}
        for i, e in enumerate(exs): groups.setdefault(len(e["prompt"]), []).append(i)
        for L, idx in groups.items():
            p = T([tok.encode(exs[i]["prompt"], add_bos=True) for i in idx])
            o = model.generate(p, 80, tok.eos_id)
            for i, row in zip(idx, o.tolist()): res[i] = tok.decode(row)
        return [res[i] for i in range(len(exs))]

    outs = gen(test); ok_ans = ok_trace = 0
    for e, o in zip(test, outs):
        m = re.search(r"<answer>(-?\d+)</answer>", o)
        ok_ans += bool(m and int(m.group(1)) == e["answer"]); ok_trace += (o == e["text"])
    print(f"[decoder] answer acc {ok_ans/len(test):.3f} | exact-trace acc {ok_trace/len(test):.3f}")
    lines = [f"PROMPT: {e['prompt']}\n  GENERATED: {o}\n  GROUND TRUTH: {e['text']}\n  answer correct: {bool(re.search(r'<answer>(-?\d+)</answer>', o) and int(re.search(r'<answer>(-?\d+)</answer>', o).group(1)) == e['answer'])}"
             for e, o in list(zip(test, outs))[:3]]
    e = test[0]; x = T([tok.encode(e["text"], add_bos=True)[:40]]); model(x)
    plot_attn(model.layers[0].self_attn.last_attn[0, 0], ["<bos>"] + list(e["text"])[:39], "Decoder L0 H0 (causal: lower-triangular)", f"{out}/attention_decoder.png")
    return dict(params=count_params(model), answer_acc=ok_ans / len(test), exact_trace_acc=ok_trace / len(test), history=H), lines


# =============================================================================== Task 3
def run_seq2seq(a, out):
    c = CFG["seq2seq"]; c.update({k: v for k, v in vars(a).items() if k in c and v is not None})
    train, test = dg.make_seq2seq_split(c["n_train"], c["n_test"], seed=a.seed)
    mx = max(len(e["src"]) for e in train + test) + 2
    assert mx <= c["max_src"], f"longest source {mx} > max_src {c['max_src']}"
    es = lambda t: tok.encode(t, add_bos=True, add_eos=True, max_len=c["max_src"])
    model = Seq2Seq(len(tok), tok.pad_id, tok.bos_id, tok.eos_id, c["d_model"], c["n_layers"], c["n_heads"], c["d_ff"], c["max_src"], c["max_tgt"]).to(dev)
    print("trainable params:", count_params(model), "| longest src:", mx)

    def step(m, b):
        src = T(tok.pad_batch([es(e["src"]) for e in b], c["max_src"]))
        tin = T(tok.pad_batch([tok.encode(e["tgt"], add_bos=True) for e in b], c["max_tgt"]))
        tout = T(tok.pad_batch([tok.encode(e["tgt"], add_eos=True) for e in b], c["max_tgt"]))
        lg = m(src, tin); loss = F.cross_entropy(lg.reshape(-1, lg.size(-1)), tout.reshape(-1), ignore_index=tok.pad_id)
        keep = tout != tok.pad_id; return loss, ((lg.argmax(-1) == tout) & keep).sum().item(), keep.sum().item()

    H = fit(model, train, test, step, c, "seq2seq"); torch.save(model.state_dict(), f"{out}/model.pt")
    plot_curves(H["train_loss"], H["val_loss"], "target-token CE", "Encoder-Decoder CoT compressor", f"{out}/loss_curve.png", ("val token acc", H["val_metric"]))
    preds = []
    for b in batches(test, 128, False):
        src = T(tok.pad_batch([es(e["src"]) for e in b], c["max_src"]))
        preds += [tok.decode(r[1:]) for r in model.generate(src).tolist()]
    em = sum(p == e["tgt"] for p, e in zip(preds, test)) / len(test)
    print(f"[seq2seq] exact-match {em:.3f}")
    lines = [f"VERBOSE COT ({len(e['src'])} chars): {e['src']}\n  PREDICTED: {p!r}   TARGET: {e['tgt']!r}   compression: {len(e['src'])}x->{len(p)} chars"
             for e, p in list(zip(test, preds))[:3]]
    e = test[0]; src = T([es(e["src"])]); model.generate(src)
    ca = model.dec[-1].cross_attn.last_attn[0, 0]            # (Ttgt, Tsrc) last decode step, last layer
    plt.figure(figsize=(8, 2)); plt.imshow(ca.cpu(), aspect="auto", cmap="viridis")
    plt.xlabel("source char position"); plt.ylabel("target step"); plt.title("Cross-attention (last layer, head 0)"); plt.colorbar(); plt.tight_layout()
    plt.savefig(f"{out}/attention_seq2seq_cross.png", dpi=150); plt.close()
    return dict(params=count_params(model), exact_match=em, history=H), lines


RUN = {"encoder": run_encoder, "decoder": run_decoder, "seq2seq": run_seq2seq}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="all", choices=["all", *RUN]); ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--epochs", type=int); ap.add_argument("--n_train", type=int); ap.add_argument("--lr", type=float)
    ap.add_argument("--out", default="outputs")
    a = ap.parse_args()
    for t in (RUN if a.task == "all" else [a.task]):
        seed_all(a.seed); out = f"{a.out}/{t}"; os.makedirs(out, exist_ok=True); t0 = time.time()
        res, lines = RUN[t](a, out); res.update(seed=a.seed, device=dev, minutes=round((time.time() - t0) / 60, 2), config=CFG[t])
        json.dump(res, open(f"{out}/metrics.json", "w"), indent=2)
        open(f"{out}/sanity_checks.txt", "w").write("\n\n".join(f"[{i+1}] {l}" for i, l in enumerate(lines)))

        print(f"\n=== {t} sanity checks ===\n" + "\n\n".join(lines) + "\n")

"""Character-level tokenizer with a FIXED vocabulary (deterministic across runs/machines)."""
import string

PAD, BOS, EOS, UNK = "<pad>", "<bos>", "<eos>", "<unk>"
SPECIALS = [PAD, BOS, EOS, UNK]
# letters, digits, punctuation, space, newline  -> ~100 symbols
CHARSET = string.ascii_letters + string.digits + string.punctuation + " \n"


class CharTokenizer:
    def __init__(self):
        self.itos = SPECIALS + list(CHARSET)
        self.stoi = {t: i for i, t in enumerate(self.itos)}
        self.pad_id, self.bos_id = self.stoi[PAD], self.stoi[BOS]
        self.eos_id, self.unk_id = self.stoi[EOS], self.stoi[UNK]

    def __len__(self):
        return len(self.itos)

    def encode(self, text, add_bos=False, add_eos=False, max_len=None):
        ids = [self.stoi.get(c, self.unk_id) for c in text]
        if add_bos:
            ids = [self.bos_id] + ids
        if add_eos:
            ids = ids + [self.eos_id]
        if max_len is not None:
            ids = ids[:max_len]
        return ids

    def decode(self, ids, skip_special=True):
        out = []
        for i in ids:
            i = int(i)
            if i == self.eos_id and skip_special:
                break
            if skip_special and i in (self.pad_id, self.bos_id):
                continue
            out.append(self.itos[i])
        return "".join(out)

    def pad_batch(self, seqs, max_len):
        """Right-pad a list of id-lists to the longest sequence (<= max_len). Returns list of lists."""
        L = min(max(len(s) for s in seqs), max_len)
        return [s[:L] + [self.pad_id] * (L - len(s[:L])) for s in seqs]

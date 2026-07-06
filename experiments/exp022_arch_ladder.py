#!/usr/bin/env python3
"""exp022: TRAINED-architecture ladder — Titans LTM built-in vs vanilla, scaled.

Prior work (exp009/exp018) established the INFERENCE-wrapper ladder and its ceiling.
This experiment trains the mechanism INTO the weights at three small scales and asks:
does the architectural advantage persist/grow with scale? (The trained-arch analogue
of our observational-scaling extrapolation.)

Task (synthetic long-range recall, needle-style but trainable from scratch):
  sequence = many "K<i>=<v>" pairs in chunks; total length L_SEQ >> window W.
  query at the end: "Q K<i> ?" -> model must emit <v> planted many chunks earlier.

Arms (identical parameter budget per scale):
  vanilla : windowed transformer — only the final W tokens are visible at query time
            (physically cannot see early needles; expected ~chance).
  ltm     : same trunk + differentiable memory: mean-pooled chunk states are written
            to a memory bank; at query time a cross-attention read over the bank is
            fused into the trunk (Titans HM read path, trained end-to-end).

Ladder: d=64/128/256, layers=2/4/6  (~0.2M / 1.5M / 9M params).
Output: JSON accuracy per (scale, arm) -> stdout + gs://blaze-ml-models/experiments/exp022.json
"""
import json, math, random, time
import torch
import torch.nn as nn
import torch.nn.functional as F

DEV = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
V = 64            # vocab: 0-9 digits, K, =, ;, Q, ?, pad, keys...
N_KEYS = 40
L_CHUNK = 64      # window = one chunk
N_CHUNKS = 16     # total seq 1024, needle can be in any chunk
TRAIN_STEPS = 3000
BATCH = 32
EVAL_N = 400

TOK_PAD, TOK_K, TOK_EQ, TOK_SEP, TOK_Q, TOK_QM = 0, 1, 2, 3, 4, 5
DIGIT0 = 6          # 6..15 are digits
KEY0 = 16           # 16..16+N_KEYS keys

def make_batch(bs, rng):
    """Return (chunks[bs, N_CHUNKS, L_CHUNK], query[bs, 4], answer[bs, 2])."""
    X = torch.full((bs, N_CHUNKS, L_CHUNK), TOK_PAD, dtype=torch.long)
    Q = torch.zeros(bs, 4, dtype=torch.long)
    Y = torch.zeros(bs, 2, dtype=torch.long)
    for b in range(bs):
        assign = {}
        for c in range(N_CHUNKS):
            pos = 0
            while pos + 5 <= L_CHUNK:
                k = rng.randrange(N_KEYS)
                v = (rng.randrange(10), rng.randrange(10))
                assign[k] = v  # later chunks overwrite (recency semantics)
                X[b, c, pos:pos+5] = torch.tensor(
                    [TOK_K, KEY0 + k, TOK_EQ, DIGIT0 + v[0], DIGIT0 + v[1]])
                pos += 5
                if rng.random() < 0.3: break  # variable density
        # query a key that was assigned in an EARLY chunk region (first half) and
        # never reassigned afterwards -> guaranteed out-of-window for vanilla
        early_keys = []
        seen_late = set()
        for c in range(N_CHUNKS - 1, N_CHUNKS // 2, -1):
            row = X[b, c]
            for p in range(0, L_CHUNK - 4, 5):
                if row[p] == TOK_K: seen_late.add(int(row[p+1]) - KEY0)
        for c in range(N_CHUNKS // 2):
            row = X[b, c]
            for p in range(0, L_CHUNK - 4, 5):
                if row[p] == TOK_K:
                    k = int(row[p+1]) - KEY0
                    if k not in seen_late: early_keys.append((k, (int(row[p+3])-DIGIT0, int(row[p+4])-DIGIT0)))
        if not early_keys:   # rare; fall back to any key
            k, v = next(iter(assign.items())); early_keys = [(k, v)]
        k, v = early_keys[rng.randrange(len(early_keys))]
        Q[b] = torch.tensor([TOK_Q, KEY0 + k, TOK_QM, TOK_PAD])
        Y[b] = torch.tensor([v[0], v[1]])
    return X.to(DEV), Q.to(DEV), Y.to(DEV)

class Block(nn.Module):
    def __init__(self, d, h=4):
        super().__init__()
        self.at = nn.MultiheadAttention(d, h, batch_first=True)
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, 4*d), nn.GELU(), nn.Linear(4*d, d))
    def forward(self, x):
        a, _ = self.at(self.n1(x), self.n1(x), self.n1(x))
        x = x + a
        return x + self.ff(self.n2(x))

class Model(nn.Module):
    def __init__(self, d, L, use_ltm):
        super().__init__()
        self.use_ltm = use_ltm
        self.emb = nn.Embedding(V, d)
        self.pos = nn.Parameter(torch.randn(1, L_CHUNK + 8, d) * 0.02)
        self.blocks = nn.ModuleList([Block(d) for _ in range(L)])
        if use_ltm:
            self.mem_read = nn.MultiheadAttention(d, 4, batch_first=True)
        self.fuse = nn.Linear(2*d, d)   # both arms fuse context: ltm=memory read, vanilla=recent window
        self.head1 = nn.Linear(d, 10)
        self.head2 = nn.Linear(d, 10)
        self.d = d
    def encode(self, toks):
        x = self.emb(toks) + self.pos[:, :toks.shape[1]]
        for b in self.blocks: x = b(x)
        return x
    def forward(self, X, Q):
        bs = X.shape[0]
        slots = []          # paper-faithful LTM: PER-PAIR (k_i, v_i) slots, not chunk gists
        last_h = None
        for c in range(N_CHUNKS):
            h = self.encode(X[:, c])            # [bs, L_CHUNK, d]
            last_h = h
            # write one slot per KV pair: hidden state at the '=' position (pos 2,7,12,...)
            eq_pos = torch.arange(2, L_CHUNK, 5, device=h.device)
            slots.append(h[:, eq_pos])          # [bs, n_pairs_per_chunk, d]
        qh = self.encode(Q)
        q = qh.mean(1, keepdim=True)
        if self.use_ltm:
            M = torch.cat(slots, 1)             # [bs, ~192 slots, d]  KV-store LTM
            r, _ = self.mem_read(q, M, M)       # associative read
        else:
            r = last_h.mean(1, keepdim=True)    # vanilla: recency window = last chunk only
        q = self.fuse(torch.cat([q, r], -1))
        return self.head1(q.squeeze(1)), self.head2(q.squeeze(1))

def run(d, L, use_ltm, seed):
    torch.manual_seed(seed); rng = random.Random(seed)
    m = Model(d, L, use_ltm).to(DEV)
    n_params = sum(p.numel() for p in m.parameters())
    opt = torch.optim.AdamW(m.parameters(), lr=3e-4)
    m.train()
    for step in range(TRAIN_STEPS):
        X, Q, Y = make_batch(BATCH, rng)
        h1, h2 = m(X, Q)
        loss = F.cross_entropy(h1, Y[:, 0]) + F.cross_entropy(h2, Y[:, 1])
        opt.zero_grad(); loss.backward(); opt.step()
        if (step+1) % 500 == 0:
            print(f"    step {step+1} loss {loss.item():.3f}", flush=True)
    m.eval(); ok = tot = 0
    with torch.no_grad():
        for _ in range(EVAL_N // BATCH):
            X, Q, Y = make_batch(BATCH, rng)
            h1, h2 = m(X, Q)
            hit = (h1.argmax(-1) == Y[:, 0]) & (h2.argmax(-1) == Y[:, 1])
            ok += int(hit.sum()); tot += BATCH
    return ok/tot, n_params

if __name__ == "__main__":
    results = {}
    for (d, L) in [(64, 2), (128, 4), (256, 6)]:
        for arm in ("vanilla", "ltm"):
            t0 = time.time()
            acc, np_ = run(d, L, arm == "ltm", seed=2025)
            key = f"d{d}L{L}-{arm}"
            results[key] = {"acc": round(acc, 4), "params": np_, "min": round((time.time()-t0)/60, 1)}
            print(f"[exp022] {key}: acc={acc:.3f} params={np_/1e6:.2f}M ({results[key]['min']}min)", flush=True)
    print(json.dumps(results, indent=2))
    try:
        from google.cloud import storage
        storage.Client().bucket("blaze-ml-models").blob("experiments/exp022.json") \
            .upload_from_string(json.dumps(results, indent=2))
        print("[exp022] uploaded to GCS", flush=True)
    except Exception as e:
        print(f"[exp022] gcs skip: {e}", flush=True)

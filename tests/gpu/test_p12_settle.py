"""The hot slots' escape store under loads (kt_kv_hot_lend._p12_settle), on a made-up layer: loads that fill the
store are compacted and taken again before any of them enters the table, the slots hold the BF16 bits after every
step, and a store too small for what stands stops with the size it needs.

Needs CUDA and libyuzuri_p11b.so. Run: PYTHONPATH=python python tests/gpu/test_p12_settle.py
"""
import types

import torch

from yuzuri.tree.srt.layers.moe import kt_kv_hot_lend as hot
from yuzuri.tree.srt.layers.quantization import p12_runtime as rt

dev = torch.device("cuda")
g = torch.Generator().manual_seed(3)
H, I, X = 1024, 256, 12


def bits_of(w):
    u = w.view(torch.int16).to(torch.int32) & 0xFFFF
    return torch.where(u == 0x8000, torch.zeros_like(u), u)  # -0 may come back as +0


def decode(slot, lut, ring, off_sm, off_ex, off_rs, R, C):
    sm = slot[off_sm:off_sm + R * C].to(torch.int32).view(R, C)
    ex = slot[off_ex:off_ex + R * (C // 2)].to(torch.int32).view(R, C // 2)
    code = torch.stack([ex & 15, ex >> 4], dim=-1).reshape(R, C)
    e = lut.to(torch.int32)[code.clamp(max=15)]
    b = ((sm & 0x80) << 8) | (e << 7) | (sm & 0x7F)
    b = torch.where(code == 15, torch.zeros_like(b), b)
    rs = slot[off_rs:off_rs + R * 8].contiguous().view(torch.int32).view(R, 2).to(torch.int64) & 0xFFFFFFFF
    n = 0
    for r in torch.nonzero(rs[:, 1]).flatten().tolist():
        o, l = int(rs[r, 0]), int(rs[r, 1])
        ent = ring[o:o + l].to(torch.int64) & 0xFFFFFFFF
        b[r, ent & 0xFFFF] = (ent >> 16).to(torch.int32)
        n += l
    return b, n


def check_slot(blob, luts, ring, layout, j, w13, w2):
    _, o13ex, o2sm, o2ex, o13rs, o2rs = layout
    b13, n13 = decode(blob[j], luts[j, 0], ring, 0, o13ex, o13rs, *w13.shape)
    b2, n2 = decode(blob[j], luts[j, 1], ring, o2sm, o2ex, o2rs, *w2.shape)
    bad = int((b13 != bits_of(w13)).sum()) + int((b2 != bits_of(w2)).sum())
    return bad, n13 + n2


def expert():
    out = []
    for shape in ((2 * I, H), (H, I)):
        w = torch.randn(shape, generator=g) * 0.02
        m = torch.rand(shape, generator=g) < 0.003
        out.append(torch.where(m, w * 2.0 ** -20, w).to(torch.bfloat16))
    return out


def layer(cap):
    L = types.SimpleNamespace()
    L.idx, L.x, L.k, L.b, L.n = 0, X, X, X, 0
    L.p12_hot, L.p12_dims, L.p12_layout = True, (2 * I, H, I), rt.hot_slot_layout(2 * I, H, I)
    L.slots = {"p12_blob": torch.empty((X, L.p12_layout[0]), dtype=torch.uint8, device=dev).random_(0, 256)}
    L.p12_luts = torch.zeros((X, 2, 16), dtype=torch.uint8, device=dev)
    L.p12_esc_ring = torch.empty(cap, dtype=torch.int32, device=dev)
    L.p12_esc_cursor = torch.zeros(2, dtype=torch.int32, device=dev)
    ws = [expert() for _ in range(X)]
    L.p12_bank_bf16 = (torch.stack([w[0] for w in ws]).pin_memory(), torch.stack([w[1] for w in ws]).pin_memory())
    L.held = [-1] * X
    return L


def wrong(L):
    n = 0
    for j in range(L.k):
        if L.held[j] >= 0:
            n += check_slot(L.slots["p12_blob"], L.p12_luts, L.p12_esc_ring, L.p12_layout, j,
                              L.p12_bank_bf16[0][j].to(dev), L.p12_bank_bf16[1][j].to(dev))[0]
    return n


hot.DYN["on"] = False
logs = []
hot._log = lambda m: logs.append(m)
L = layer(1 << 20)
for j in range(X):
    L.held[j] = j; hot._p12_load_from_bank(L, j)
hot._p12_settle([(L, j) for j in range(X)])
per = hot._p12_read([L])[0][0] // X

cap = int(per * X * 1.25)                      # room for what stands and a quarter more
L = layer(cap)
for j in range(8):                             # 8 of 12 slots held, 4 empty with arbitrary bytes
    L.held[j] = j; hot._p12_load_from_bank(L, j)
hot._p12_settle([(L, j) for j in range(8)])
assert wrong(L) == 0 and hot._p12_read([L])[0][1] == 0
bad = 0
for step in range(60):                         # swaps: 3 slots take a new expert a step, one read a step
    js = [(step * 3 + i) % X for i in range(3)]
    for j in js:
        w = expert()
        L.p12_bank_bf16[0][j].copy_(w[0]); L.p12_bank_bf16[1][j].copy_(w[1])
        L.held[j] = j; hot._p12_load_from_bank(L, j)
    hot._p12_settle([(L, j) for j in js])
    bad += wrong(L)
assert bad == 0, f"{bad} wrong elements"
assert logs, "the store never filled: the test did not reach the path"
print(f"[PASS] 60 steps of 3 loads into a store of {cap}: the store filled {len(logs)} times, every slot held its bits after every step")

L = layer(int(per * 5.5))                      # holds 5 experts; 8 asked
for j in range(8):
    L.held[j] = j; hot._p12_load_from_bank(L, j)
try:
    hot._p12_settle([(L, j) for j in range(8)])
    raise AssertionError("a store too small for the slots did not stop")
except RuntimeError as e:
    assert "KT_KV_HOT_P12_RING_CAP" in str(e)
    print(f"[PASS] a store too small stops: {e}")

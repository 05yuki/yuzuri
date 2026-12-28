"""Koyori split-b3 boundaries and per-slot LoRA ABI."""
from types import SimpleNamespace

import torch
import torch.nn.functional as F

from yuzuri.hooks import lora_kt
from yuzuri.tree.srt.layers.quantization import p12_runtime as rt


def test_dense_escapes():
    from yuzuri.hooks import p12_linear
    layer = torch.nn.Linear(512, 256, bias=False, device="cuda", dtype=torch.bfloat16)
    bits = torch.arange(1, 65, device="cuda", dtype=torch.int16).mul_(128).repeat(256, 8)
    w = layer.weight.data
    w.copy_(bits.view(torch.bfloat16))
    assert not p12_linear._pack_and_register_p12(layer, w, only_if_smaller=True)
    assert not hasattr(layer, "_p12_packed") and torch.equal(w.view(torch.int16), bits)
    w.fill_(1)
    assert p12_linear._pack_and_register_p12(layer, w, only_if_smaller=True)
    assert layer._p12_packed


def test_tiles():
    for cols in (1040, 1024):
        _check_tiles(cols)


def _check_tiles(cols):
    torch.manual_seed(17)
    w = torch.randn(cols, 803, device="cuda", dtype=torch.bfloat16).T
    w[::7, ::3] = 0
    w[:, 7] = 1e-20
    sm, ex, rp, ec, ev, lut, _ = rt.pack_linear_bf16_gpu(w, chunk_rows=17)
    assert ex.flatten()[:8].view(torch.int64).item() == 8 + 400 * ((w.numel()+1023)//1024)
    assert torch.equal(rt.unpack_linear_bf16(sm, ex, rp, ec, ev, lut, *w.shape), w)
    from unittest.mock import patch
    with patch.dict("os.environ", YUZURI_P12_TILE_MB="1"):
        for dtype in (torch.bfloat16, torch.float16):
            x = torch.randn(32, w.shape[1], device="cuda", dtype=dtype)
            y = rt.linear_forward(sm, ex, rp, ec, ev, lut, *w.shape, x)
            ref = torch.cat([F.linear(x, t.contiguous().to(dtype)) for t in w.split(384 if cols == 1040 else 512)], dim=1)
            assert torch.equal(y, ref), (dtype, (y - ref).abs().max())


def test_decode_graph():
    torch.manual_seed(31)
    for cols in (512, 640, 1024, 1040, 1280, 1536, 2048, 2112, 2560, 2816, 3072, 3584, 4096, 4608, 5120, 5632, 6128, 6144, 6160):
        for flat in ((False, True) if cols == 2048 else (False,)):
            w = torch.randn(257, cols, device="cuda", dtype=torch.bfloat16)
            w[:, :24] = 2.0 ** torch.arange(-24, 0, device="cuda")
            w[:, 24::17] = 0
            packed = rt.pack_linear_bf16_gpu(w, flat_ex=flat)
            assert packed[3].numel()
            assert packed[1].storage_offset() == 0
            assert packed[1].untyped_storage().nbytes() == packed[1].nbytes
            args = (*packed[:6], *w.shape)
            x = torch.randn(1, cols, device="cuda", dtype=w.dtype)
            rt.linear_forward(*args, x)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                y = rt.linear_forward(*args, x)
            x.normal_()
            graph.replay()
            ref = x.float() @ w.float().T
            torch.testing.assert_close(y.float(), ref, atol=0.002, rtol=0.005)
            # Isolate one escape column to catch dropped corrections.
            x.zero_()
            x[:, 0] = 1
            graph.replay()
            assert torch.equal(y[0], w[:, 0])


def test_lora():
    torch.manual_seed(27)
    kw = dict(device="cuda", dtype=torch.bfloat16)
    a = torch.randn(2, 16, 1044, **kw)
    b = torch.randn(2, 516, 16, **kw)
    a[:, :, 31] = 1e-20
    state = lora_kt._alloc_p12_lora_state(a, b)
    for i in range(2):
        lora_kt._pack_slot_into_p12_state(state, i, a[i], b[i])
    x = torch.randn(2, 1044, **kw)
    bi = SimpleNamespace(bs=2, req_weight_indices=torch.tensor([1, 0], device="cuda", dtype=torch.int32),
                         lora_ranks=torch.tensor([16, 16], device="cuda", dtype=torch.int32),
                         scalings=torch.ones(2, device="cuda"))
    layer = SimpleNamespace(_yuzuri_p12_lora=state, lora_backend=SimpleNamespace(get_batch_info=lambda: bi))
    out = lora_kt._run_p12_lora_decode(layer, torch.zeros(2, 516, **kw), x, 0)
    ref = torch.stack([b[1-i].float() @ (a[1-i].float() @ x[i].float()) for i in range(2)])
    torch.testing.assert_close(out.float(), ref, atol=0.002, rtol=0.005)


if __name__ == "__main__":
    test_dense_escapes()
    test_tiles()
    test_decode_graph()
    test_lora()
    print("P11B tiles and LoRA passed")

"""DeepSeek-V4.1 indexer hooks: live decode top-k, SM12x DeepGEMM guard, small-card score budget, and deterministic top-k order.

Consolidates:
  - live decode top-k (`v41_indexer.scoring`, `v41_indexer.dense_blocks`)
  - SM12x torch indexer fallback where SGLang's DeepGEMM lacks arch-12 kernels (`v41_indexer`)
  - MQA logits static budget floor + in-place score reduction (`mqa_logits_utils`, `dsv41_sparse`)
  - deterministic ascending prefill top-k index order (`v41_indexer.scoring`, `dense_blocks`, `sparse_table`)
"""
import os

from yuzuri._finder import after_import
from yuzuri.hooks._seam import define, rewrite, wrap

REPLACES = [
    "srt/layers/attention/dsv4/v41_indexer/__init__.py",
    "srt/layers/attention/dsv4/v41_indexer/dense_blocks.py",
    "srt/layers/attention/dsv4/v41_indexer/scoring.py",
    "srt/layers/attention/mqa_logits_utils.py",
    "srt/layers/attention/dsv4/dsv41_sparse.py",
]

_SCORING = "sglang.srt.layers.attention.dsv4.v41_indexer.scoring"

_LIVE = '''from sglang.kernels.ops.attention.dsv4.live_topk import (
    live_decode_slots,
    live_topk_among_blocks,
    live_topk_enabled,
    live_topk_full,
)


class LiveDecodeScores(DecodeScores, frozen=True):
    # slots hold [0, lens) only; select with the live kernels
    live: bool = False
'''

_TOPK_ORDER_FLAG = '''import os as _yuzuri_os

_YUZURI_TOPK_ORDER = _yuzuri_os.environ.get("KT_IDX_TOPK_ORDER", "1") == "1"
'''


def _order(indent: str) -> str:
    return "".join(indent + line + "\n" for line in (
        "# yuzuri (indexer_topk_order): picks in index order, -1 pads last",
        "if _YUZURI_TOPK_ORDER:",
        "    pad = torch.iinfo(out.dtype).max",
        "    picks = out.masked_fill(out < 0, pad).sort(dim=1).values",
        "    out.copy_(picks.masked_fill_(picks == pad, -1))",
    ))


def _install_scoring(m):
    # 1. Live decode top-k
    define(m, _LIVE, "v41_indexer.scoring live top-k")
    rewrite(m, "decode_scores", [
        ("""    j = torch.arange(lmax, device=pos.device)
    valid = j[None, :] < lens[:, None]
    slots = req_to_token[req[:, None], (j * ratio)[None, :]].to(torch.int64) // ratio
    slots = slots.masked_fill(~valid, 0)
""", """    live = live_topk_enabled(lmax, pos.device)
    if live:
        slots = live_decode_slots(req_to_token, req, lens, ratio, lmax)
    else:
        j = torch.arange(lmax, device=pos.device)
        valid = j[None, :] < lens[:, None]
        slots = req_to_token[req[:, None], (j * ratio)[None, :]].to(torch.int64) // ratio
        slots = slots.masked_fill(~valid, 0)
"""),
        ("    return DecodeScores(bs=bs, lmax=lmax, lens=lens, slots=slots, scores=scores)",
         "    return LiveDecodeScores(bs=bs, lmax=lmax, lens=lens, slots=slots, scores=scores, live=live)"),
    ], adds=("live_topk",))
    import inspect

    sel_src = inspect.getsource(m.select_decode)
    dense_tail = (
        "write_decode(inputs, d, selector.dense(d.scores, k)[1])"
        if "selector.dense(d.scores, k)[1]" in sel_src
        else "write_decode(inputs, d, d.scores.topk(k, dim=-1, sorted=False).indices)"
    )
    rewrite(m, "select_decode", [
        (f"""    else:
        {dense_tail}""",
         f"""    elif getattr(d, "live", False):
        live_topk_full(d.scores, d.slots, d.lens, k, inputs.out_page_indices[: d.bs])
    else:
        {dense_tail}"""),
    ], adds=("live_topk",))

    # 2. Deterministic prefill top-k index order
    if hasattr(m, "topk_ragged"):
        define(m, _TOPK_ORDER_FLAG, "v41_indexer.scoring top-k order")
        rewrite(m, "topk_ragged", [
            ("""            idx_oob_fill_value=-1,
        )
        return
""", """            idx_oob_fill_value=-1,
        )
""" + _order(" " * 8) + """        return
"""),
            ("""    topk_transform_ragged_v2(logits, lens, out_offsets=offsets, out_indices=out)
""", """    topk_transform_ragged_v2(logits, lens, out_offsets=offsets, out_indices=out,
                             deterministic=_YUZURI_TOPK_ORDER and logits.shape[1] <= 1 << 20)
""" + _order(" " * 4)),
        ], adds=("indexer_topk_order",))
    else:
        import importlib

        sel = importlib.import_module("sglang.srt.layers.attention.dsv4.v41_indexer.selector")
        define(sel, _TOPK_ORDER_FLAG, "v41_indexer.selector top-k order")
        rewrite(sel, "_sgl_kernel_ragged", [
            ("""            idx_oob_fill_value=-1,
        )
        return
""", """            idx_oob_fill_value=-1,
        )
""" + _order(" " * 8) + """        return
"""),
            ("""    topk_transform_ragged_v2(scores, lens, out_offsets=offsets, out_indices=out)
""", """    topk_transform_ragged_v2(scores, lens, out_offsets=offsets, out_indices=out,
                             deterministic=_YUZURI_TOPK_ORDER and scores.shape[1] <= 1 << 20)
""" + _order(" " * 4)),
        ], adds=("indexer_topk_order",))


def _point_at_new(m):
    import sys

    scoring = sys.modules.get(_SCORING)
    if scoring is not None and hasattr(scoring, "topk_ragged") and getattr(m, "topk_ragged", None) is not scoring.topk_ragged:
        m.topk_ragged = scoring.topk_ragged


def _install_blocks(m):
    owners = [c for c in vars(m).values() if isinstance(c, type) and c.__module__ == m.__name__
              and "consume_decode" in vars(c)]
    from yuzuri.hooks._seam import SeamError

    if len(owners) != 1:
        raise SeamError(f"yuzuri: {m.__name__} has {len(owners)} classes with consume_decode, the live top-k hook "
                        f"was written for one")
    rewrite(owners[0], "consume_decode", [
        ("""    k = min(inputs.indexer.index_topk, d.lmax)
""", """    k = min(inputs.indexer.index_topk, d.lmax)
    if getattr(d, "live", False):
        from sglang.kernels.ops.attention.dsv4.live_topk import live_topk_among_blocks

        live_topk_among_blocks(d.scores, d.slots, d.lens, published.blocks, k, self.block_size,
                               inputs.out_page_indices[: d.bs])
        return
"""),
    ], adds=("live_topk",))
    _point_at_new(m)


def _install_no_deepgemm_sm12x(m):
    import functools
    import inspect

    import torch

    def make(orig):
        @functools.cache
        def is_sm100_or_newer() -> bool:
            return orig() and torch.cuda.get_device_capability()[0] != 12

        return is_sm100_or_newer

    fn = getattr(m, "is_sm100_or_newer", None)
    try:
        src = inspect.getsource(inspect.unwrap(fn)) if fn is not None else ""
    except (OSError, TypeError):
        src = ""
    if "torch.cuda.get_device_capability()[0] >= 10" not in src:
        return
    wrap(m, "is_sm100_or_newer", [], make, adds=("major != 12",))


def _install_budget(m):
    def make(orig):
        def mqa_logits_static_budget_bytes(*, device_index):
            mb = int(os.environ.get("KT_INDEXER_LOGITS_MB", "0") or 0)
            if mb > 0:
                return mb << 20
            budget = orig(device_index=device_index)
            if budget > 1:
                return budget
            total = m.get_device_module().get_device_properties(device_index).total_memory
            return max(1, int(total * m.MQA_LOGITS_TOTAL_MEM_FRACTION))

        return mqa_logits_static_budget_bytes

    wrap(m, "mqa_logits_static_budget_bytes", ["device_index"], make)


def _install_scores(m):
    import torch

    def make(orig):
        def scores(self, q, k, weights):
            """q [t, H, d], k [n, d], weights [t, H] -> [t, n], summed over all heads."""
            s = torch.einsum("bhd,nd->bhn", q, k)
            s.relu_().mul_(weights.unsqueeze(-1))
            return s.sum(dim=1).float()

        return scores

    wrap(m.DeepseekV41Indexer, "scores", ["self", "q", "k", "weights"], make)


after_import(_SCORING, _install_scoring)
after_import("sglang.srt.layers.attention.dsv4.v41_indexer.dense_blocks", _install_blocks)
after_import("sglang.srt.layers.attention.dsv4.v41_indexer.sparse_table", _point_at_new)
after_import("sglang.srt.layers.attention.dsv4.v41_indexer", _install_no_deepgemm_sm12x)
after_import("sglang.srt.layers.attention.mqa_logits_utils", _install_budget)
after_import("sglang.srt.layers.attention.dsv4.dsv41_sparse", _install_scores)

"""The V4.1 indexer's prefill top-k in index order, the same picks on every run.

  scoring.topk_ragged   each row's picks come back ascending with the -1 pads last, as DeepInfer's prefill
                        indexer asks DeepSelect for them (sorted_index=True); the fp32 scores go through top-k v2's
                        deterministic build (the same set when scores tie at the k-th place, the lower index kept)

SGLang returns the picks unordered, and the sparse attention adds the selected keys in the order it is given them:
the same prompt then gave logits that moved run to run (by up to 1.6 nats in the gap of two first tokens on V4.1 1017)
as soon as a row selects (more compressed keys than index_topk). In index order the same ids give the same logits.
dense_blocks and sparse_table import the function by name: they are pointed at the new one when they load.

KT_IDX_TOPK_ORDER=0 leaves SGLang's selection as it is (for a measurement); the hook stays attached.
"""
from yuzuri._finder import after_import
from yuzuri.hooks._seam import define, rewrite

REPLACES = []

_SCORING = "sglang.srt.layers.attention.dsv4.v41_indexer.scoring"

_FLAG = '''import os as _yuzuri_os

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
    define(m, _FLAG, "v41_indexer.scoring top-k order")
    rewrite(m, "topk_ragged", [
        ("""            idx_oob_fill_value=-1,
        )
        return
""", """            idx_oob_fill_value=-1,
        )
""" + _order(" " * 8) + """        return
"""),
        # top-k v2's deterministic build keeps a row's index in 20 bits (topk_v2.cuh, kDeterministicIdxBits); a
        # wider row takes the ordinary build and is still put in order
        ("""    topk_transform_ragged_v2(logits, lens, out_offsets=offsets, out_indices=out)
""", """    topk_transform_ragged_v2(logits, lens, out_offsets=offsets, out_indices=out,
                             deterministic=_YUZURI_TOPK_ORDER and logits.shape[1] <= 1 << 20)
""" + _order(" " * 4)),
    ], adds=("indexer_topk_order",))


def _point_at_new(m):
    import sys

    scoring = sys.modules.get(_SCORING)
    if scoring is not None and hasattr(scoring, "topk_ragged") and getattr(m, "topk_ragged", None) is not scoring.topk_ragged:
        m.topk_ragged = scoring.topk_ragged


after_import(_SCORING, _install_scoring)
after_import("sglang.srt.layers.attention.dsv4.v41_indexer.dense_blocks", _point_at_new)
after_import("sglang.srt.layers.attention.dsv4.v41_indexer.sparse_table", _point_at_new)

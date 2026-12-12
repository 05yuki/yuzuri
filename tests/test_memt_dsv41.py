import importlib.util
import tempfile
import unittest
from pathlib import Path


for dependency in ("torch", "safetensors", "numpy"):
    if importlib.util.find_spec(dependency) is None:
        raise unittest.SkipTest(f"{dependency} is required for MemT tensor tests")

import torch

from yuzuri.memt.format import (
    DSV41_ARCH_SIGNATURE,
    DSV41_BLOCK_SIZE,
    DSV41_COMPRESS_RATIOS,
    DSV41_KV_SOURCE_LAYERS,
    DSV41_LATENT_DIM,
    Dsv41LayerState,
    FLAG_PIN_EVENT,
    FLAG_PIN_PERMANENT,
    MemtError,
    MemtV2Meta,
    QSASparseBudget,
    evict_dsv41_layer_state_v2,
    load_and_verify_memt_v2_snapshot,
    manifest_sparse_kv_meta,
    normalize_pinned_terms,
    save_dsv41_memt_v2_snapshot,
    sha256_bytes,
)
from yuzuri.memt.runtime import _reconstruct_dsv41_layers_from_snapshot


def _make_dsv41_layers(nb: int, start_pos: int = 0, seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    layers = []
    for lid, ratio in zip(DSV41_KV_SOURCE_LAYERS, DSV41_COMPRESS_RATIOS):
        spb = 1 if ratio == 2 else DSV41_BLOCK_SIZE
        lat = torch.randn((nb * spb, DSV41_LATENT_DIM), generator=g, dtype=torch.float32).to(torch.bfloat16)
        orig = torch.arange(start_pos, start_pos + nb * DSV41_BLOCK_SIZE, DSV41_BLOCK_SIZE, dtype=torch.int64)
        sc = torch.linspace(0.1, 1.0, nb, dtype=torch.float32)
        fl = torch.zeros(nb, dtype=torch.uint8)
        layers.append(
            Dsv41LayerState(
                layer_id=lid,
                compress_ratio=ratio,
                latent_pre=lat,
                orig_block_starts=orig,
                scores=sc,
                flags=fl,
                pin_terms=[None] * nb,
            )
        )
    return layers


class TestMemtDsv41(unittest.TestCase):
    def test_save_verify_load_roundtrip_and_size(self):
        # M = 1040 tokens -> nb = 520 (block_size = 2)
        nb = 520
        layers = _make_dsv41_layers(nb=nb, start_pos=0, seed=42)
        norm_pins, _, pin_sha = normalize_pinned_terms([{"term": "黒崎玲奈", "tier": "permanent"}])
        budget = QSASparseBudget(block_size=DSV41_BLOCK_SIZE)
        meta = MemtV2Meta(
            project_id="test-dsv41",
            chapter_id="ch1-1",
            base_model_id="deepseek-v41-flash-1017",
            base_model_config_sha256="a" * 64,
            source_final_sha256="b" * 64,
            committed_tokens=4096,
            arch_signature=DSV41_ARCH_SIGNATURE,
            weight_quant_mode="mxfp4-kt",
            pinned_terms=norm_pins,
            pinned_terms_sha256=pin_sha,
            budget=budget,
        )
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td) / "ch1-1.memt"
            manifest = save_dsv41_memt_v2_snapshot(out_dir, meta, layers)
            self.assertEqual(manifest["arch_signature"], DSV41_ARCH_SIGNATURE)
            self.assertFalse(manifest["gdn"]["enabled"])
            self.assertFalse(manifest["qsa_sparse_kv"]["enabled"])
            self.assertTrue(manifest["dsv41_sparse_kv"]["enabled"])
            self.assertEqual(manifest_sparse_kv_meta(manifest)["kept_tokens"], 1040)

            st_bytes = (out_dir / "dsv41_sparse_kv.safetensors").stat().st_size
            # 2600 slots * 512 bytes int8 + scales/meta -> ~1.35 MB
            self.assertLess(st_bytes, 1_800_000)

            loaded_man, loaded_gdn, loaded_dsv41 = load_and_verify_memt_v2_snapshot(
                out_dir,
                expected_sha256=manifest["snapshot_sha256"],
                expected_arch_signature=DSV41_ARCH_SIGNATURE,
            )
            self.assertEqual(loaded_gdn, {})
            self.assertEqual(loaded_man["snapshot_sha256"], manifest["snapshot_sha256"])

            rec = _reconstruct_dsv41_layers_from_snapshot(loaded_man, loaded_dsv41)
            self.assertEqual(len(rec), 4)
            for orig_ly, rec_ly in zip(layers, rec):
                self.assertEqual(orig_ly.layer_id, rec_ly.layer_id)
                self.assertEqual(orig_ly.compress_ratio, rec_ly.compress_ratio)
                self.assertEqual(orig_ly.latent_pre.shape, rec_ly.latent_pre.shape)
                # Symmetric per-slot int8 quantization stays within small relative error
                diff = (orig_ly.latent_pre.float() - rec_ly.latent_pre.float()).abs().max().item()
                self.assertLess(diff, 0.08)

            # Tamper check must fail closed (409)
            (out_dir / "dsv41_sparse_kv.safetensors").write_bytes(b"corrupted")
            with self.assertRaises(MemtError) as ctx:
                load_and_verify_memt_v2_snapshot(out_dir)
            self.assertEqual(ctx.exception.status_code, 409)

    def test_evict_four_lane_and_two_chapter_chain(self):
        budget = QSASparseBudget(
            sink_tokens=16,
            recent_tokens=64,
            salient_tokens=120,
            max_pin_blocks=25,
            block_size=DSV41_BLOCK_SIZE,
        )
        # max_blocks = 100 (200 tokens)
        ch1 = _make_dsv41_layers(nb=150, start_pos=0, seed=1)
        ch2 = _make_dsv41_layers(nb=150, start_pos=300, seed=2)
        pin_hits_1 = {100: ("黒崎玲奈", "permanent"), 120: ("赤い鍵", "event")}
        pin_hits_2 = {400: ("黒崎玲奈", "permanent")}  # refresh same term

        for l1, l2 in zip(ch1, ch2):
            e1 = evict_dsv41_layer_state_v2(None, l1, budget, new_chunk_pin_hits=pin_hits_1)
            self.assertEqual(e1.num_blocks, budget.total_blocks)
            self.assertEqual(e1.latent_pre.shape[0], budget.total_blocks * e1.slots_per_block)
            self.assertTrue(torch.all(e1.orig_block_starts[:-1] < e1.orig_block_starts[1:]))
            self.assertIn(100, e1.orig_block_starts.tolist())

            e2 = evict_dsv41_layer_state_v2(e1, l2, budget, new_chunk_pin_hits=pin_hits_2)
            self.assertEqual(e2.num_blocks, budget.total_blocks)
            self.assertEqual(e2.latent_pre.shape[0], budget.total_blocks * e2.slots_per_block)
            self.assertTrue(torch.all(e2.orig_block_starts[:-1] < e2.orig_block_starts[1:]))
            # Permanent term refreshed to latest position 400; old position 100 deduplicated
            pos_list = e2.orig_block_starts.tolist()
            self.assertIn(400, pos_list)
            pin_count = sum(1 for f in e2.flags.tolist() if f in (FLAG_PIN_PERMANENT, FLAG_PIN_EVENT))
            self.assertLessEqual(pin_count, budget.max_pin_blocks)


if __name__ == "__main__":
    unittest.main()

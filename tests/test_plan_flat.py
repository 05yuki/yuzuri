"""The prefill plan's cost: read from the forwards a server measured, by chunk size and by sequence. The forwards
are the ones V4.1 measured (11-18, 11-19). No torch, no SGLang, no GPU.
"""
import importlib.util
import os
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PLAN = os.path.join(ROOT, "python", "yuzuri", "tree", "srt", "layers", "moe", "kt_prefill_plan.py")
M = 1 << 20


def plan(runs=()):
    for k in ("KT_PREFILL_PLAN_COST", "KT_PREFILL_PLAN_ROW_KB"):
        os.environ.pop(k, None)
    spec = importlib.util.spec_from_file_location("kt_prefill_plan_under_test", PLAN)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    for run in runs:
        for r, s, g, _ in run:
            m._fold(r, s, g * M, 0)
    m._refresh()
    return m


# (rows, sequence, MiB grown, MiB allocated) of each forward
# a 131K prompt on two cards: flat from its third chunk
R131 = [(22016, 22016, 7282, 4807), (22016, 44032, 8601, 5744), (22016, 66048, 8799, 5949),
        (22016, 88064, 8010, 5927), (22016, 110080, 8784, 5918), (20992, 131072, 8592, 5831)]
# a launch's first prompts on one card: two probes, then a 65K prompt still growing at its end
PROBE = [(1024, 1024, 632, 569), (4096, 4096, 1553, 1281), (8192, 8192, 2914, 2353), (8192, 16384, 2921, 2360)]
R65 = [(16384, 16384, 5601, 4390), (16384, 32768, 5676, 4395), (16384, 49152, 7220, 4733), (16384, 65536, 7739, 5250)]

# a 524K prompt on one card of one socket, 5,120-row chunks: (sequence, MiB grown, MiB allocated) of each forward.
# The allocation grew from 36K to 205K tokens and stayed, in steps as the rows scored at once changed (11-18)
R524 = [(5120, 2250, 1881), (10240, 2194, 1882), (15360, 2195, 1883), (20480, 2194, 1883), (25600, 2188, 1883),
        (30720, 2197, 1884), (35840, 2541, 1884), (40960, 2602, 1910), (46080, 2646, 1961), (51200, 2703, 2013),
        (56320, 2748, 2062), (61440, 2800, 2114), (66560, 2847, 2164), (71680, 2901, 2214), (76800, 2949, 2265),
        (81920, 3002, 2315), (87040, 3046, 2367), (92160, 3103, 2417), (97280, 3148, 2468), (102400, 3206, 2518),
        (107520, 3274, 2570), (112640, 3307, 2619), (117760, 3383, 2671), (122880, 3406, 2721), (128000, 3458, 2772),
        (133120, 3527, 2822), (138240, 3605, 2873), (143360, 3630, 2923), (148480, 3706, 2975), (153600, 3727, 3026),
        (158720, 3803, 3076), (163840, 3830, 3126), (168960, 3924, 3177), (174080, 3929, 3228), (179200, 4028, 3280),
        (184320, 4035, 3329), (189440, 4100, 3380), (194560, 4135, 3431), (199680, 4211, 3481), (204800, 4254, 3533),
        (209920, 4291, 3550), (215040, 4209, 3487), (220160, 4264, 3533), (225280, 4300, 3582), (230400, 4244, 3504),
        (235520, 4271, 3548), (240640, 4203, 3465), (245760, 4228, 3506), (250880, 4275, 3549), (256000, 4177, 3453),
        (261120, 4198, 3491), (266240, 4242, 3531), (271360, 4291, 3569), (276480, 4173, 3463), (281600, 4228, 3497),
        (286720, 4246, 3533), (291840, 4300, 3570), (296960, 4175, 3448), (302080, 4208, 3482), (307200, 4242, 3516),
        (312320, 4276, 3550), (317440, 4310, 3581), (322560, 4161, 3442), (327680, 4200, 3474), (332800, 4223, 3505),
        (337920, 4261, 3535), (343040, 4283, 3565), (348160, 4325, 3597), (353280, 4159, 3438), (358400, 4195, 3466),
        (363520, 4214, 3494), (368640, 4254, 3521), (373760, 4282, 3550), (378880, 4294, 3579), (384000, 4151, 3401),
        (389120, 4144, 3426), (394240, 4203, 3451), (399360, 4192, 3477), (404480, 4249, 3502), (409600, 4260, 3528),
        (414720, 4269, 3553), (419840, 4309, 3577), (424960, 4321, 3604), (430080, 4131, 3399), (435200, 4136, 3421),
        (440320, 4174, 3445), (445440, 4192, 3467), (450560, 4239, 3490), (455680, 4244, 3512), (460800, 4268, 3534),
        (465920, 4290, 3557), (471040, 4312, 3578), (476160, 4338, 3601), (481280, 4098, 3367), (486400, 4101, 3387),
        (491520, 4138, 3407), (496640, 4160, 3426), (501760, 4181, 3446), (506880, 4177, 3466), (512000, 4222, 3487),
        (517120, 4219, 3507), (522240, 4257, 3526)]
R524 = [(5120, q, g, a) for q, g, a in R524]
R16 = [(16384, 16384, 5188, 4488), (16384, 32768, 5193, 4493), (16384, 49152, 5531, 4831),
       (16384, 65536, 6049, 5349)]


class Measured(unittest.TestCase):
    def test_a_measured_size_costs_the_most_it_grew_up_to_a_sequence(self):
        m = plan([R131[:5]])
        self.assertEqual(m._own(22016, 22016), 7282 * M)
        self.assertEqual(m._own(22016, 44032), 8601 * M)
        self.assertEqual(m._own(22016, 110080), 8799 * M)   # the fourth chunk grew less than the third

    def test_a_flat_run_costs_the_same_past_its_sequence(self):
        m = plan([R131])
        self.assertEqual(m._own(22016, 524288), 8799 * M)
        self.assertEqual(m._own(22016, 1000000), 8799 * M)

    def test_a_run_still_growing_goes_on_growing(self):
        m = plan([PROBE, R65])
        # 7,220 to 7,739 MiB over its last third, 16,384 tokens
        self.assertAlmostEqual(m._own(16384, 131072) / M, 7739 + 519 * 4, delta=1)

    def test_a_long_run_that_went_flat_stays(self):
        m = plan([R524])
        self.assertGreaterEqual(m._own(5120, 204800), 4254 * M)
        self.assertLess(m._own(5120, 204800), 4300 * M)
        self.assertEqual(m._own(5120, 522240), 4338 * M)
        self.assertEqual(m._own(5120, 1000000), 4338 * M)
        self.assertLessEqual(len(m.TABLE[5120]), m.POINTS)
        self.assertEqual(m.TABLE[5120][0], (5120, 2250 * M))
        self.assertEqual(max(g for _, g in m.TABLE[5120]), 4338 * M)    # the costliest forward stays
        self.assertEqual(m.TABLE[5120][-1][0], 522240)

    def test_another_size_rises_as_the_longest_measured_one_did(self):
        m = plan([R524, R65])
        self.assertEqual(m.REF[0], 5120)
        # the 5,120-row run rose 4,338 - 2,800 MiB past 65,536, and a 16,384-row forward has 3.2 times its rows
        self.assertAlmostEqual(m._own(16384, 524288) / M, 7739 + (4338 - 2800) * 16384 / 5120, delta=64)

    def test_nothing_measured_costs_nothing(self):
        m = plan()
        self.assertEqual(m._own(4096, 4096), 0)
        self.assertEqual(m.online_cap(32768), 32768)


class Sizes(unittest.TestCase):
    def test_between_two_sizes_the_line(self):
        m = plan([PROBE])
        self.assertEqual(m._own(2560, 1024), (632 + 1553) / 2 * M)

    def test_under_the_smallest_its_cost_a_row(self):
        m = plan([PROBE])
        self.assertEqual(m._own(512, 512), 316 * M)
        self.assertEqual(m.ROW, 632 * M / 1024)

    def test_past_the_largest_no_less_than_its_cost_a_row(self):
        m = plan([PROBE, R65])
        self.assertAlmostEqual(m._own(20480, 65536) / M, 7739 * 20480 / 16384, delta=1)

    def test_past_the_largest_the_last_slope_where_it_is_steeper(self):
        m = plan([[(4096, 4096, 1000, 0), (8192, 8192, 4000, 0)]])
        self.assertEqual(m._own(12288, 8192), 7000 * M)

    def test_a_larger_chunk_costs_no_less_than_a_smaller_one(self):
        m = plan([PROBE, R65, R131])
        last = 0
        for c in range(1024, 30000, 1024):
            v = m._own(c, 131072)
            self.assertGreaterEqual(v, last)
            last = v

    def test_the_cap_is_the_largest_measured(self):
        # a larger size is tried by the probes before ready only, one doubling at a time
        m = plan([PROBE])
        self.assertEqual(m.online_cap(65536), 8192)

    def test_many_sizes_fold_into_the_next_larger(self):
        m = plan([[(1024 * k, 1024 * k, 100 * k, 0) for k in range(1, 80)]])
        self.assertEqual(len(m.TABLE), m.SIZES)
        self.assertEqual(m._own(79 * 1024, 79 * 1024), 7900 * M)


class Logprobs(unittest.TestCase):
    def test_logprob_rows_are_priced_past_a_plain_row(self):
        m = plan([PROBE])
        m._fold(1024, 1024, 1656 * M, 1024)
        m._refresh()
        self.assertEqual(m.LP, 1024 * M / 1024)
        self.assertEqual(m._own(1024, 1024, m.LP), 1656 * M)

    def test_logprob_forwards_alone_are_no_table(self):
        m = plan()
        m._fold(668, 668, 1900 * M, 668)
        m._refresh()
        self.assertFalse(m.TABLE)


class Carried(unittest.TestCase):
    def test_the_table_comes_back_as_it_went(self):
        m = plan([PROBE, R65, R131])
        m._fold(1024, 1024, 1656 * M, 1024)
        m._refresh()
        rec = m._table_out()
        n = plan()
        n._table_in(rec)
        self.assertEqual(n.TABLE, m.TABLE)
        self.assertEqual(n.LP, m.LP)
        # the table's price (a launch's line is its own windows' and is not written out)
        for c, s in ((16384, 65536), (22016, 524288), (19456, 131072)):
            self.assertEqual(n._table_own(c, s), m._table_own(c, s))

    def test_a_forward_that_grew_more_raises_its_size(self):
        m = plan([R131])
        m._fold(22016, 66048, 9100 * M, 0)
        m._refresh()
        self.assertEqual(m._own(22016, 524288), 9100 * M)

    def test_a_forward_enters_without_the_scratch_kept(self):
        # the same forward in two launches: 7,364 MiB over 1,232 MiB kept, 6,689 MiB over 570 MiB (11-19)
        m = plan()
        m.observe_window(20224, 20224, 7364 * M, kept=1232 * M)
        m.observe_window(20224, 20224, 6689 * M, kept=570 * M)
        self.assertEqual([p[2] // M for p in m.PENDING], [6132, 6119])


class PlannedAgain(unittest.TestCase):
    # three forwards up to sequence 49,152, and the fourth, at 65,536, which came in after the next prompt's plan
    CAL = [(16384, 16384, 4846, 0), (16384, 32768, 5898, 0), (16384, 49152, 6920, 0), (1024, 1024, 590, 0)]

    def test_three_rising_forwards_price_a_small_chunk_past_ten_gib(self):
        m = plan([self.CAL])
        self.assertGreater(m._own(1024, 131072), 10000 * M)

    def test_a_plan_past_the_measured_sequence_is_made_again_once(self):
        m = plan([self.CAL])
        m.PLAN["r"], m.AHEAD["r"] = 3072, m.longest()
        self.assertFalse(m.rid_ahead("r", 128000))  # nothing further along yet
        m._fold(16384, 65536, 6277 * M, 0)
        m._refresh()
        self.assertLess(m._own(16384, 131072), 7000 * M)
        self.assertTrue(m.rid_ahead("r", 128000))
        self.assertFalse(m.rid_ahead("r", 128000))  # until a forward reaches further again

    def test_the_last_chunk_and_a_plan_within_the_measured_sequence_stay(self):
        m = plan([self.CAL])
        m.PLAN["r"], m.AHEAD["r"] = 3072, 1024
        self.assertFalse(m.rid_ahead("r", 3072))
        m.PLAN["q"] = 3072
        self.assertFalse(m.rid_ahead("q", 128000))


class FakePrefixAndNodeHeadroom(unittest.TestCase):
    def test_fake_prefix_rid_parsing(self):
        m = plan()

        class Req:
            def __init__(self, rid):
                self.rid = rid

        self.assertEqual(m._probe_rows(Req("kt-probe-up-fake-114688")), 0)
        self.assertEqual(m._fake_prefix_len(Req("kt-probe-up-fake-114688")), 114688)
        self.assertEqual(m._probe_rows(Req("kt-probe-8192-fake-122880")), 8192)
        self.assertEqual(m._fake_prefix_len(Req("kt-probe-8192-fake-122880")), 122880)
        self.assertEqual(m._fake_prefix_len(Req("kt-probe-4096-0")), 0)
        self.assertEqual(m._fake_prefix_len(Req("normal-req")), 0)

    def test_seed_fake_prefix_skips_mamba_and_disabled(self):
        m = plan()

        class FakeTree:
            def __init__(self, mamba=False, disable=False):
                self.disable = disable
                self._mamba = mamba
                self.page_size = 16

            def supports_mamba(self):
                return self._mamba

        class FakeAlloc:
            def available_size(self):
                return 200000

        class FakeSched:
            def __init__(self, tree):
                self.tree_cache = tree
                self.token_to_kv_pool_allocator = FakeAlloc()

        class FakeReq:
            def __init__(self, rid, n):
                self.rid = rid
                self.origin_input_ids = list(range(n))

        self.assertEqual(m._seed_fake_prefix(FakeSched(FakeTree(mamba=True)), FakeReq("kt-probe-4096-fake-8192", 12288)), 0)
        self.assertEqual(m._seed_fake_prefix(FakeSched(FakeTree(disable=True)), FakeReq("kt-probe-4096-fake-8192-d", 12288)), 0)

    def test_node_headroom_caps_chunk_when_tight(self):
        m = plan()
        m.NODE_ON, m.NODE_MARGIN = True, 4 << 30
        m.NODE_STATE["pts"] = {}
        # windows of 4096 and 8192 rows took 4 and 8 GiB on their fullest node at their peak
        m.observe_node_window(4096, 4 << 30)
        m.observe_node_window(8192, 8 << 30)
        # 20 GiB the node can give less 4 GiB kept: 16 GiB, room for 8192 rows
        self.assertEqual(m._node_cap(None, 8192, avail_override=20 << 30), 8192)
        # 8 GiB less 4 GiB: 4096 rows
        self.assertEqual(m._node_cap(None, 8192, avail_override=8 << 30), 4096)
        # less than the smallest size measured needs: nothing says a smaller window fits, the floor
        self.assertEqual(m._node_cap(None, 8192, avail_override=7 << 30), m.ALIGN)

    def test_node_need_keeps_a_window_s_fixed_part_out_of_the_rows(self):
        m = plan()
        m.NODE_STATE["pts"] = {}
        # 1 GiB fixed, 64 KiB a row: 1024 rows 1.0625 GiB, 8192 rows 1.5 GiB
        for rows in (1024, 8192):
            m.observe_node_window(rows, (1 << 30) + rows * (64 << 10))
        # 32768 rows: the line through the two sizes, 1 GiB + 2 GiB; not 1024 rows' cost a row (34 GiB)
        self.assertEqual(m._node_need(32768), (1 << 30) + 32768 * (64 << 10))
        # a size below a measured one is priced by it
        self.assertEqual(m._node_need(4096), (1 << 30) + 8192 * (64 << 10))

    def test_node_need_records_zero_growth_larger_windows(self):
        m = plan()
        m.NODE_ON, m.NODE_MARGIN = True, 4 << 30
        m.NODE_STATE["pts"] = {}
        # first 1024-row window incurs one-time 10 GiB host allocation; larger windows take 0 bytes
        m.observe_node_window(1024, 10 << 30)
        m.observe_node_window(2048, 0)
        m.observe_node_window(4096, 0)
        # must not extrapolate 10 GiB/1024 * 32768 = 320 GiB
        self.assertEqual(m._node_need(32768), 0)
        self.assertEqual(m._node_cap(None, 32768, avail_override=120 << 30), 32768)
        for rows in (1024, 2048, 4096, 4097):
            self.assertEqual(m._node_need(rows), 0)
        m.observe_node_window(1024, 3 << 30)
        self.assertEqual(m._node_need(4097), 3 << 30)
        self.assertEqual(m._node_cap(None, 8192, avail_override=6 << 30), m.ALIGN)

    def test_node_need_never_drops_beyond_largest_window(self):
        m = plan()
        m.NODE_STATE["pts"] = {}
        for rows, gib in ((1024, 2), (2048, 5), (4096, 1)):
            m.observe_node_window(rows, gib << 30)
        self.assertEqual(m._node_need(4096), 5 << 30)
        self.assertEqual(m._node_need(4097), 5 << 30)

    def test_node_margin_is_the_min_watermark_unless_set(self):
        m = plan()
        m.NODE_ON, m.NODE_MARGIN = True, -1
        m.NODE_STATE.pop("watermark", None)
        m._node_min_watermark = lambda: 300 << 20
        m.NODE_STATE["pts"] = {4096: 4 << 30}
        self.assertEqual(m._node_margin(), 300 << 20)
        # 4 GiB + 300 MiB the node can give: 4096 rows fit, the watermark kept
        self.assertEqual(m._node_cap(None, 8192, avail_override=(4 << 30) + (300 << 20)), 4096)

    def test_node_room_leaves_out_locked_and_dirty_file_pages(self):
        m = plan()
        m.NODE_ON = True
        info = {"MemFree": 10 << 30, "FilePages": 50 << 30, "Shmem": 20 << 30, "Unevictable": 25 << 30,
                "Dirty": 1 << 30, "Writeback": 0}
        m._node_meminfo = lambda n: dict(info)
        self.assertEqual(m._node_avail_map([0]), {0: (10 << 30) + (4 << 30)})
        info["Unevictable"] = 40 << 30
        self.assertEqual(m._node_avail_map([0]), {0: 10 << 30})

    def test_node_watch_takes_the_peak_inside_a_window(self):
        m = plan()
        m.NODE_ON = True
        reads = iter([{0: 100, 1: 100}, {0: 40, 1: 90}, {0: 95, 1: 97}])
        m._node_avail_map = lambda nodes=None: next(reads)
        w = m.NodeWatch()
        w._thread = object()  # no sampling thread: the readings are folded by hand
        self.assertTrue(w.open())
        w._fold(m._node_avail_map())  # a reading while the window runs: node 0 down by 60
        # at the end node 0 is back to 95: the ends alone would say 5
        self.assertEqual(w.close(), 60)

    def test_chunk_for_checks_fits_on_page_evened_chunk(self):
        # 35,000 tokens with page_size=64: 2 evened chunks are 17,536 (not ALIGN-rounded 18,432).
        # When 17,536 fits the room (including hot memory) and 18,432 does not, chunk_for must pick 2 x 17,536.
        import sys
        import types

        m = plan([[
            (16384, 16384, 4228, 0),
            (16384, 32768, 4985, 0),
            (16384, 49152, 4985, 0),
            (18432, 30720, 5518, 0),
        ]])
        m.ENABLED = True
        m.LIVE = False
        m.FREE = 6200 * M
        m._margin = lambda: 128 * M
        m._stream_from = lambda: 1024
        m._sync = lambda s: None
        m._reduce = lambda s, vals, low=False: list(vals)
        m._max_over_ranks = lambda s, v: int(v)
        m._node_cap = lambda s, c: c

        fake_lend = types.SimpleNamespace(STATE={"phase": "decode", "fw": None, "scratch_kept": 0},
                                          hot_standing=lambda: 0)
        fake_kpl = types.SimpleNamespace(loan_estimate=lambda s, r: 0, swa_terms=lambda: None,
                                         bind_tree=lambda s: None, swa_room=lambda *a, **k: None)
        fake_vmm = types.SimpleNamespace(prompt_rows_need=lambda t, p=None: 0,
                                         prompt_rows_idle=lambda: 0,
                                         prompt_rows_room=lambda: 0,
                                         prompt_rows=lambda *a, **k: 0)
        fake_moe = types.SimpleNamespace(kt_lend=fake_lend, kt_kv_prefill_lend=fake_kpl, kt_kv_vmm=fake_vmm)
        saved = {k: sys.modules.get(k) for k in ("sglang", "sglang.srt", "sglang.srt.layers", "sglang.srt.layers.moe", "sglang.srt.mem_cache", "sglang.srt.mem_cache.common")}
        sys.modules["sglang"] = types.SimpleNamespace()
        sys.modules["sglang.srt"] = types.SimpleNamespace()
        sys.modules["sglang.srt.layers"] = types.SimpleNamespace()
        sys.modules["sglang.srt.layers.moe"] = fake_moe
        sys.modules["sglang.srt.mem_cache"] = types.SimpleNamespace()
        sys.modules["sglang.srt.mem_cache.common"] = types.SimpleNamespace(match_kv_cache=lambda *a, **k: None)

        class FakeReq:
            rid = "r35k"
            origin_input_ids = list(range(35000))
            output_ids = []
            prefix_len = 0
            prefix_indices = None
            return_logprob = False

        class FakeSched:
            chunked_req = None
            waiting_queue = [FakeReq()]
            page_size = 64
            tree_cache = None

        try:
            c = m.chunk_for(FakeSched(), 35840)
        finally:
            for k, v in saved.items():
                if v is None:
                    sys.modules.pop(k, None)
                else:
                    sys.modules[k] = v
        # 18,432 priced ~6370 MiB > 6072 MiB room, while evened 17,536 priced <= 6072 MiB room
        self.assertEqual(c, 17536)

    def test_extrapolated_entry_bounded_by_nearby_size_measured_at_sequence(self):
        # 35K #1 measured 17,536 at seq 17,536 (4,632 MiB) and 17,464 at seq 35,000 (5,060 MiB),
        # while 16,384 jumped 4,228 -> 4,985. At seq 35,000, 17,536 must stay near 5,060 * (17536/17464) ~ 5,081 MiB,
        # not jump to 5,442 MiB and knock 35K #2 back to 3 chunks.
        m = plan([[
            (16384, 16384, 4228, 0),
            (16384, 32768, 4985, 0),
            (16384, 49152, 4985, 0),
            (17536, 17536, 4632, 0),
            (17464, 35000, 5060, 0),
        ]])
        self.assertLessEqual(m._own(17536, 35000), 5090 * M)
        self.assertGreaterEqual(m._own(17536, 35000), 5060 * M)

    def test_extrapolated_entry_preserves_monotonicity_for_superlinear_larger_size(self):
        # fngguf1 regression: 24,576 measured superlinearly at seq 24,576 (6,800 MiB) while 16,384 was
        # measured to seq 49,152 (3,980 MiB). Extrapolating 24,576 to seq 35,000 must NEVER clamp down
        # using 16,384's linear slope below 24,576's own measured peak, nor drag 17,536 at 35,000 below
        # its own cost at 17,536.
        m = plan([[
            (16384, 16384, 3800, 0),
            (16384, 35000, 3980, 0),
            (16384, 49152, 3980, 0),
            (24576, 24576, 6800, 0),
        ]])
        self.assertGreaterEqual(m._entry(24576, 35000), 6800 * M)
        self.assertGreaterEqual(m._own(17536, 35000), m._own(17536, 17536))


    def _run_host_kv_after_case(self, free_mib, cap, kv_asked_mib, idle_mib, own_per_1k_mib, prompt_len=131072):
        import sys, types
        # Build synthetic linear cost table up to cap
        pts = [(r, prompt_len, int(r * own_per_1k_mib / 1000.0), 0) for r in (4096, 8192, 16384, 32768, cap) if r <= cap]
        m = plan([pts])
        m.HOST_KV_AFTER = True
        m.ENABLED = True
        m.MARGIN = 128 * M
        m._free_now = lambda s: free_mib * M
        m._stream_from = lambda: 1024
        m._max_over_ranks = lambda s, v: int(v)
        m._node_cap = lambda s, c: c
        m._carry_in = lambda s: None
        m._sync = lambda s: None
        m._reduce = lambda s, v, **k: list(v)
        placed = []
        fake_lend = types.SimpleNamespace(
            STATE={"phase": "decode", "fw": None, "scratch_kept": 0, "dec_free": 0, "rows_in_window": 0},
            MARGIN=0,
            hot_standing=lambda: 0,
        )
        fake_kpl = types.SimpleNamespace(
            loan_estimate=lambda s, r: 0,
            swa_terms=lambda: None,
            bind_tree=lambda s: None,
            swa_room=lambda *a, **k: None,
        )
        fake_vmm = types.SimpleNamespace(
            prompt_rows_need=lambda t, p=None: kv_asked_mib * M,
            prompt_rows_idle=lambda: idle_mib * M,
            prompt_rows_room=lambda: (free_mib + 1024) * M,
            prompt_rows=lambda t, b, p=None: (placed.append(b), b)[1],
            margin_standing=lambda: 0,
        )
        fake_ledger = types.SimpleNamespace(predict_chunk=lambda *a, **k: None)
        fake_torch = types.SimpleNamespace(cuda=types.SimpleNamespace(current_device=lambda: 0))
        fake_moe = types.SimpleNamespace(
            kt_lend=fake_lend, kt_kv_prefill_lend=fake_kpl, kt_kv_vmm=fake_vmm, kt_ledger=fake_ledger
        )
        saved = {k: sys.modules.get(k) for k in (
            "torch", "sglang", "sglang.srt", "sglang.srt.layers",
            "sglang.srt.layers.moe", "sglang.srt.mem_cache", "sglang.srt.mem_cache.common",
        )}
        sys.modules["torch"] = fake_torch
        sys.modules["sglang"] = types.SimpleNamespace()
        sys.modules["sglang.srt"] = types.SimpleNamespace()
        sys.modules["sglang.srt.layers"] = types.SimpleNamespace()
        sys.modules["sglang.srt.layers.moe"] = fake_moe
        sys.modules["sglang.srt.mem_cache"] = types.SimpleNamespace()
        sys.modules["sglang.srt.mem_cache.common"] = types.SimpleNamespace(match_kv_cache=lambda *a, **k: None)
        class FakeReq:
            rid = "r_kv_after"
            origin_input_ids = list(range(prompt_len))
            output_ids = []
            prefix_len = 0
            prefix_indices = []
            extend_input_len = prompt_len
            return_logprob = False
            fill_ids = list(range(prompt_len))
        class FakeSched:
            chunked_req = None
            waiting_queue = [FakeReq()]
            page_size = 64
            tree_cache = None
        try:
            c = m.chunk_for(FakeSched(), cap)
            return c, placed
        finally:
            for k, v in saved.items():
                if v is None:
                    sys.modules.pop(k, None)
                else:
                    sys.modules[k] = v

    def test_host_kv_after_adds_chunk_to_fit_prompt_kv(self):
        # 1-1 case: 3x43691 uses all 7090 MiB leaving 0 MiB for 1210 MiB net KV; 4x32768 fits all KV
        c, placed = self._run_host_kv_after_case(
            free_mib=7218, cap=49152, kv_asked_mib=1860, idle_mib=650, own_per_1k_mib=162.2
        )
        self.assertEqual(c, 32768)
        self.assertEqual(placed, [1860 * M])

    def test_host_kv_after_adds_two_chunks_on_tight_room(self):
        # 6-3 case: 6x21846 uses all 3354 MiB leaving 0 MiB for 640 MiB net KV; 8x16384 fits all KV
        c, placed = self._run_host_kv_after_case(
            free_mib=3482, cap=32768, kv_asked_mib=960, idle_mib=320, own_per_1k_mib=153.5
        )
        self.assertLessEqual(c, 16448)
        self.assertEqual(placed, [960 * M])

    def test_host_kv_after_does_not_double_chunks_when_kv_exceeds_budget(self):
        # 7ed201e guard: Flash-Next NVFP4 TP=1 131K (n=9, 14592) where fitting 2500 MiB net KV
        # would require doubling chunks to 18; must keep n=9 instead of regressing throughput.
        c, _ = self._run_host_kv_after_case(
            free_mib=5128, cap=16384, kv_asked_mib=2500, idle_mib=0, own_per_1k_mib=328.9
        )
        self.assertGreaterEqual(c, 14528)

    def test_host_kv_after_keeps_35k_above_16k_floor(self):
        # Flash-Next NVFP4 TP=1 35K (2x17536): shrinking to 3x11712 drops below 16384 and
        # adds +50% CPU MoE sweeps (-34% throughput); must stay at 2x17536.
        c, _ = self._run_host_kv_after_case(
            free_mib=5258, cap=18432, kv_asked_mib=1120, idle_mib=0, own_per_1k_mib=289.0, prompt_len=35000
        )
        self.assertGreaterEqual(c, 17472)

    def test_sparse_small_tail_chunk_gap_does_not_inflate_131k_slope_3x(self):
        # Regression test for 128g/64g 131K shrinking to 18x7424:
        # 1,024-row probe ran at 1K..4K (416..430 MiB) and once at 33,792 (480 MiB), while large chunks
        # (13,993 @ 6,120 MiB, 17,408 @ 7,664 MiB) had <3 sequence points under FAKE_PREFIX=1 so REF[0]=1024.
        # Dividing +50 MiB by `third` (10,923) instead of actual span (33,792 - 2,048 = 31,744) and scaling by
        # 14,336/1,024 inflated 14,336 rows @ 131K above 14 GiB (actual: 8,541 MiB).
        sparse_1k = [(1024, 1024, 416, 0), (1024, 2048, 430, 0), (1024, 4096, 428, 0), (1024, 33792, 480, 0)]
        large_probes = [(7424, 7424, 3282, 0), (13993, 13993, 6120, 0), (17408, 17408, 7664, 0), (24576, 40960, 11048, 0)]
        m = plan([sparse_1k, large_probes])
        self.assertEqual(m.REF[0], 1024)
        est_14k = m._own(14336, 131072) / M
        # Must stay near ~9 GiB (fits inside 11.4 GiB room for 10 chunks), not inflated >13 GiB (18 chunks)
        self.assertLess(est_14k, 9600)
        self.assertGreaterEqual(est_14k, 6120)


if __name__ == "__main__":
    unittest.main()

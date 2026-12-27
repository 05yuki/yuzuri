#!/usr/bin/env python3
"""host (hostprobe) + model (modelprobe) + intent -> the launch knobs, with the arithmetic shown.

usage: plan-launch.py <model dir> [--gguf DIR] [--tp N] [--context TOKENS] [--max-context TOKENS] [--min-hot N]
                      [--free-min-gb G] [--kv-dtype bf16|fp8] [--mamba-slots N] [--embed-host 0|1] [--draft-bytes B]
                      [--host-json FILE] [--model-json FILE] [--env]
The context is the model's (max_position_embeddings, or --max-context where the profile serves another) unless
--context is given, and the KV pool is the context: it is never made smaller to make room for anything else.
Per rank, the VRAM card is split as
  card = static + CUDA graphs + free memory decode keeps (--free-min-gb)
  static = what the server holds besides its weights when it sizes the pool (CUDA context, NCCL; "overhead" when
           calibrated) + dense weights (sharded by TP; the hyper-connection mixes and norms replicated) + lm_head
           (sharded) + the token table (0 if it lives in pinned host memory) + the MTP draft + the KV pool for the
           context + the linear-attention states for --mamba-slots sequences + hot expert slots
and what static leaves after everything but the slots is hot expert slots (the slot is the model's mean expert
size). SGLang's --mem-fraction-static is not a knob: it is static / card, printed for the command line. When not
even --min-hot slots a layer fit beside the model's context, the context is the largest that leaves them, and
the plan says so. Threads for the CPU
  expert pools are each node's physical cores minus two; the prefill chunk is what the free VRAM after the pool
  allows for the streamed prefill (~365 KB a token with the chunk-sized scratch, measured 10-13). The constants
  (CUDA context, graphs, workspace, per-token scratch) are the measured ones of the Flash-Next GGUF stack and are
  printed, so a different model can be corrected from its own launch log. --env prints the launcher's env line.
"""
import argparse
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
GiB = 2**30
# measured on the 5070 Ti / Flash-Next GGUF launches (native-ubuntu/GGUF-EXPERTS-20261007.md, 10-13 logs)
CUDA_CONTEXT = 0.50 * GiB      # driver + context per process
GRAPHS = 0.35 * GiB            # target verify + draft extend graphs
PREFILL_SCRATCH_PER_TOKEN = 365 * 1024   # streamed prefill: scratch per chunk token
CHUNK_MAX = 16384


def load(cmd, path):
    if path:
        return json.load(open(path))
    out = subprocess.run(cmd, capture_output=True, text=True)
    if out.returncode:
        raise SystemExit(out.stderr)
    return json.loads(out.stdout)


def plan(host, model, a):
    c = model["config"]
    tp = a.tp
    gpus = sorted(host["gpus"], key=lambda g: g["numa_node"])
    if len(gpus) < tp:
        raise SystemExit(f"{len(gpus)} GPUs for tp {tp}")
    ranks = gpus[:tp]
    # what each card has for this server: its memory less what other processes hold at the launch (a desktop, another
    # server), the smallest over the ranks
    vram = min(g["vram_total"] - g.get("vram_used", 0) for g in ranks)
    notes = []
    b = model["buckets"]
    dense = b.get("dense", {}).get("bytes", 0) / tp + b.get("hc", {}).get("bytes", 0)  # hc replicated
    lm_head = b.get("lm_head", {}).get("bytes", 0) / tp
    if c.get("tie_word_embeddings") and not lm_head and a.embed_host:
        lm_head = model["embed_bytes"] / tp  # tied, table in host memory: a GPU copy still serves as lm_head
    # tied with the table on the GPU: one tensor, already counted as the token table
    embed = 0 if a.embed_host else model["embed_bytes"] / tp
    draft = a.draft_bytes if a.draft_bytes is not None else (model["draft_bytes"] / tp or (0.84 * GiB if c["mtp_layers"] else 0))
    if a.draft_bytes is None and model["draft_bytes"] == 0 and c["mtp_layers"]:
        notes.append("draft bytes not in this checkpoint: 0.84 GiB assumed (the Flash-Next draft dir, Q2_0 experts); --draft-bytes 0 if no draft is served")
    # MLA keeps the whole compressed KV on every rank; head-sharded KV splits by tp
    kv_tok = (c.get("kv_bytes_per_token_bf16") or 0) / (1 if c.get("kv_layout") == "mla" else tp)
    if a.kv_dtype == "fp8":
        kv_tok /= 2
    kv = a.context * kv_tok + (c.get("kv_window_bytes_bf16") or 0) / tp * (0.5 if a.kv_dtype == "fp8" else 1)
    lin = (c.get("linear_state_bytes_per_seq_bf16") or 0) / tp * a.mamba_slots
    cal = a.constants_dict
    if cal:
        # constants calibrated from a launch log of this profile: the measured fixed
        # weights (dense, hc, lm_head, token table, draft as that launch had them), the real bytes a token takes
        # (index pools included), the states, and what the server keeps beside the pool
        kv_scale = 1.0 if cal.get("kv_dtype", "bf16") == a.kv_dtype else (0.5 if a.kv_dtype == "fp8" else 2.0)
        kv_tok = cal["kv_bytes_per_token"] * kv_scale
        kv = a.context * kv_tok
        lin = cal["states_bytes"] / max(1, cal.get("states_slots") or 1) * a.mamba_slots
        graphs = cal.get("graphs") or GRAPHS
        budget = vram - graphs - a.free_min_gb * GiB
        fixed = cal["weights_fixed"] + kv + lin + cal["overhead"] + (0 if cal.get("includes_draft") else draft)
        notes.append(f"constants from {os.path.basename(os.path.dirname(cal['from']['log']))}: fixed weights "
                     f"{cal['weights_fixed'] / GiB:.2f} GiB, {kv_tok / 1024:.2f} KiB a token, overhead {cal['overhead'] / GiB:.2f} GiB")
    else:
        graphs = GRAPHS
        budget = vram - graphs - a.free_min_gb * GiB
        fixed = CUDA_CONTEXT + dense + lm_head + embed + draft + kv + lin
    e = model.get("experts")
    slot = e["bytes_per_expert_mean"] / tp if e else 0  # the experts are tensor-parallel too: a rank holds 1/tp of a slot
    layer_slots = slot * (e["moe_layers"] if e else 0)
    # the context is the model's and the pool is the context, whatever the card holds: the KV past the GPU
    # lives in host memory (host KV), and on a card that cannot hold it the plan says so
    # instead of cutting it
    fit = a.context
    if kv_tok > 0:
        room = budget - (fixed - kv) - a.min_hot * layer_slots
        fit = int(room // kv_tok) // 4096 * 4096
        if fit < a.context:
            notes.append(f"the model's context {a.context} needs {(a.context * kv_tok) / GiB:.2f} GiB of KV a rank; "
                         f"with {a.min_hot} hot experts a layer the card holds {max(0, fit)} tokens of it: the rest "
                         f"of the KV goes to host memory (host KV; sparse-attention models), or more cards")
    left = budget - fixed
    # the resident hot experts are the profile's minimum; every other slot is the hot lend's, in the KV pool's
    # free pages, as many as the free memory holds at the time (nothing to size here)
    hot = a.min_hot if e else 0
    # KT_HOT_KV_LEND: the empty pool's pages carry slots as well (~90% of the pool), given back as the KV grows;
    # the fixed KT_GPU_EXPERTS is the plan minus those (the TP1 default takes them, TP2 measured no gain)
    lent = int(kv * 0.9 // slot // e["moe_layers"]) if e and slot else 0
    # CPU pools: one node per rank at TP2 (rank i on node i's card), the card's node at TP1. Only the nodes this
    # process may run and allocate on count (numactl -N/-m, a cpuset, a container): a rank whose card's node is
    # outside them takes the first node inside
    al = host.get("allowed") or {}
    usable = [x for x in sorted(host["numa"], key=lambda x: x["node"])
              if (not al.get("cpus") or set(x["cpus"]) & set(al["cpus"]))
              and (not al.get("mem_nodes") or x["node"] in al["mem_nodes"])] or list(host["numa"])
    by_node = {x["node"]: x for x in usable}
    pools = []
    for g in ranks:
        x = by_node.get(g["numa_node"]) or usable[0]
        if x["node"] in {q["node"] for q in pools}:
            continue
        pools.append({"node": x["node"], "threads": max(4, x["physical_cores"] - 2),
                      "ram_free": x["mem_free"], "page_cache": x["file_pages"]})
    # GGUF experts are in RAM twice when they are all in RAM: kt-kernel's copy of them and the ranks' pinned banks
    # the streamed prefill reads (measured 11-18: 123 GiB of experts, 131 GiB anonymous + 100 GiB pinned).
    # When 2-copy RAM does not fit on the serving node(s), GGUF can stream prefill directly from NVMe
    # (KT_GGUF_STREAM_SOURCE=nvme, KT_GGUF_ZEROCOPY=0) and hold only 1 copy in 2 MiB THP RAM arenas
    # (plus IQ1_M 76/56 repack overhead when IQ1_M tensors are present).
    iq1m_bytes = model["buckets"]["experts"]["types"].get("IQ1_M", 0) if (a.gguf and e) else 0
    iq1s_bytes = model["buckets"]["experts"]["types"].get("IQ1_S", 0) if (a.gguf and e) else 0
    iq1m_extra = (iq1m_bytes * (76 - 56) / 56 if iq1m_bytes else 0.0) + (iq1s_bytes * (76 - 50) / 50 if iq1s_bytes else 0.0)
    # GGUF bank mode keeps a pinned host copy beside kt-kernel arenas; non-gated MXFP4
    # (kt_stream_prefill_mxfp4_ng) defaults to KT_GPU_STREAM_PIN_MODE=bounce (1-copy mmap + small bounce).
    _pin_mode = (os.environ.get("KT_GPU_STREAM_PIN_MODE", "bounce") or "bounce").strip().lower()
    held_times = 2 if (a.gguf or (c.get("non_gated_moe") and _pin_mode != "bounce")) else 1
    gguf_nvme_prefill = False
    # BF16 CPU experts with KT_BF16_P12_ARENA=1 (default in FORMAT_ENV["BF16"]) pack into 12-bit P12B arenas
    # (~0.76x raw BF16 bytes plus small escape headers; 0.76x conservative).
    exp_types = (b.get("experts") or {}).get("types") or {}
    bf16_bytes = float(exp_types.get("BF16", 0))
    bf16_p12_arena = (
        bool(e)
        and not a.gguf
        and bf16_bytes > 0
        and bf16_bytes >= e["bytes_total"] * 0.99
        and os.environ.get("KT_BF16_P12_ARENA", "1") != "0"
    )
    # a per-layer token table the launch reads from a file is page cache, which the kernel takes back: not RAM held
    table = 0 if a.table_in_file else model["ple_bytes"]
    expert_bytes_eff = e["bytes_total"] * 0.76 if bf16_p12_arena else (e["bytes_total"] if e else 0.0)
    expert_ram = (held_times * expert_bytes_eff + iq1m_extra) if e else 0.0
    ram_need = expert_ram + table
    # the experts' arenas are bound to their pools' nodes: when the ranks' nodes hold less RAM than the experts take
    # (one card on a two-socket machine, 269 GiB of experts against a 251 GiB node: the kernel killed the rank at
    # 230 GiB, 11-17), the other usable nodes carry pools as well, in node order, until the experts fit
    # Each node on its own, not the nodes' sum: kt-kernel splits the arenas evenly over the pools and binds each part
    # to its pool's node, and a rank's own host memory (--host-reserve-gb, --host-extra-gb) is on its card's node
    # beside that part. Four nodes of 198 GiB, one card, 269 GiB of experts passed "269 <= 0.9 x 396" with two
    # pools; the card's node then had 135 GiB of arenas and the rank's own to hold and the kernel killed the rank
    # at arena page faults (12-01). The ranks' own and the token table are on the ranks' nodes unless the pools reach
    # past them, where both go over the pools' nodes in turn (hooks/host_tensor_nodes.py).
    # Automatic host reserve from physical checkpoint & pool footprint (zero model hardcoding):
    # dense/hc/lm_head host copy + host embed + multimodal vision copy + kt-kv-hot pinned banks
    # + lazy host-KV growth reserve (capped at 4 GiB/rank since kv_vmm_malloc_split maps host chunks
    # lazily on demand). Pre-launch planning adds a modest process base; live post-init sizing in
    # loader_seams.py measures actual Node MemFree after Python/SGLang/adapters are resident.
    vision_bytes = float(b.get("vision", {}).get("bytes", 0))
    hot_banks_bytes = float(2 * layer_slots * tp)
    gguf_staging_bytes = float((6 * 16 + 52) * slot * tp + 768 * (1 << 20) * tp) if a.gguf else 0.0
    host_kv_total = kv * tp if (a.context > 0 and fit < a.context) else 0.0
    card_kv_share = (kv * (max(0, min(a.context, fit)) / a.context) * tp) if (a.context > 0 and fit < a.context) else 0.0
    # kv_vmm_malloc_split maps host KV chunks lazily on demand past card_context; reserve the active
    # host runtime/VMM window proportional to rank VRAM rather than pre-charging all 1M unmapped tokens.
    host_kv_reserve = min(max(0.0, host_kv_total - card_kv_share), float(vram) * 0.25 * tp)
    extra_bytes = float(a.host_extra_gb) * GiB
    post_load_bytes = (float(model["gpu_resident_bytes"] + model["embed_bytes"])
                       + vision_bytes + hot_banks_bytes + gguf_staging_bytes
                       + float((CUDA_CONTEXT + GRAPHS) * tp)
                       + host_kv_reserve + extra_bytes)
    if a.host_reserve_gb is None:
        host_reserve_bytes = post_load_bytes + float(6 * GiB * tp)
        host_reserve_gb = host_reserve_bytes / GiB
    else:
        host_reserve_gb = float(a.host_reserve_gb)
        host_reserve_bytes = host_reserve_gb * GiB
    rank_nodes = [(by_node.get(g["numa_node"]) or usable[0])["node"] for g in ranks]
    own_rank = (host_reserve_gb + (a.host_extra_gb if a.host_reserve_gb is not None else 0.0)) * GiB / max(1, len(rank_nodes))

    def node_room(x):
        frac = 1.0 if a.host_reserve_gb is not None else 0.9
        return frac * x["mem_total"] - x.get("mem_held", x.get("mem_kernel", 0)) - x.get("watermark_high", 0)

    def node_need(ps):
        on = [q["node"] for q in ps]
        spread = bool(set(on) - set(rank_nodes))
        need = {}
        for n in set(on) | set(rank_nodes):
            v = expert_ram / len(on) if e and n in on else 0.0
            # a rank whose pools reach past its card's node takes its own host memory from the pools' nodes in turn
            # (hooks/host_tensor_nodes.py); otherwise it is on the card's node
            v += own_rank * len(rank_nodes) / len(on) if spread and n in on else (0.0 if spread else own_rank * rank_nodes.count(n))
            if table:
                v += table / len(on) if spread and n in on else (0.0 if spread else table * rank_nodes.count(n) / len(rank_nodes))
            need[n] = v
        return need

    def short(ps):
        need = node_need(ps)
        return {n: v - node_room(by_node[n]) for n, v in need.items() if n in by_node and v > node_room(by_node[n])}

    # If 2-copy GGUF RAM does not fit on the serving node(s), drop to 1-copy RAM + NVMe streamed prefill
    # before spilling to other nodes or falling back to KtExpertCache (4 KiB slabs + cold SSD decode misses).
    if a.gguf and e and short(pools):
        held_times = 1
        gguf_nvme_prefill = True
        expert_ram = e["bytes_total"] + iq1m_extra
        ram_need = expert_ram + table
        if not short(pools) and (not al.get("memory_max") or ram_need + own_rank <= al["memory_max"]):
            notes.append(f"GGUF experts fit in 1-copy RAM ({expert_ram / GiB:.0f} GiB"
                         + (f", incl. {iq1m_extra / GiB:.0f} GiB IQ1_M repack" if iq1m_extra else "")
                         + ") with NVMe streamed prefill (KT_GGUF_STREAM_SOURCE=nvme, KT_GGUF_ZEROCOPY=0)")

    # kt-kernel takes a pool count that divides the experts' intermediate size
    inter = int(c.get("moe_intermediate_size") or 0)
    if e and short(pools):
        first = [dict(q) for q in pools]
        for x in usable:
            if x["node"] in {q["node"] for q in pools}:
                continue
            pools.append({"node": x["node"], "threads": max(4, x["physical_cores"] - 2),
                          "ram_free": x["mem_free"], "page_cache": x["file_pages"]})
            if inter and inter % len(pools):
                continue
            if not short(pools):
                break
        if short(pools) or (inter and inter % len(pools)):
            # no set of nodes holds it: the pools stay the ranks' and the expert cache below (or the stop) answers
            pools = first
        else:
            # past the ranks' nodes, every usable node that still fits takes a pool: a pool's threads and its node's
            # memory channels serve the CPU experts' decode. The fewest nodes that fit made the count turn on what the
            # nodes held at the launch: one card on four nodes was given two pools at one boot and three at another,
            # 42.1 against 50.2 to 53.0 tok/s (05yuki/yuzuri-deepseek-v4.1-flash-1017#4, 12-04)
            wider = list(pools)
            for x in usable:
                if x["node"] in {q["node"] for q in wider}:
                    continue
                wider = wider + [{"node": x["node"], "threads": max(4, x["physical_cores"] - 2),
                                  "ram_free": x["mem_free"], "page_cache": x["file_pages"]}]
                if short(wider):
                    break
                if not inter or inter % len(wider) == 0:
                    pools = list(wider)
            need = node_need(pools)
            notes.append(f"the experts take {ram_need / GiB:.0f} GiB of RAM, and with the ranks' own "
                         f"{own_rank / GiB:.0f} GiB a rank that is more than the ranks' nodes hold: CPU pools on nodes "
                         f"{[q['node'] for q in pools]}, "
                         + ", ".join(f"node {n} {need[n] / GiB:.0f} of {node_room(by_node[n]) / GiB:.0f} GiB" for n in sorted(need)))

    # If experts + RAM-resident PLE table still exceed all usable nodes (e.g. 1-socket 256 GiB host),
    # spill the PLE table to direct safetensors NVMe pread (KT_PLE_NVME_DIRECT=1) when experts alone fit.
    auto_ple_file = False
    if table > 0 and e and short(pools):
        saved_table = table
        table = 0
        ram_need = expert_ram
        if not short(pools):
            auto_ple_file = True
            notes.append(
                f"PLE table ({saved_table / GiB:.0f} GiB) spilled to file-backed NVMe mmap "
                f"(--ple-offload-backend file) so experts ({expert_ram / GiB:.0f} GiB) fit in node RAM"
            )
        else:
            table = saved_table
            ram_need = expert_ram + table
    # the memory this server may take: its usable nodes, under the cgroup's limit when there is one
    # less what is held there now and cannot be reclaimed (mem_held: the kernel's own, and another server's
    # arenas, pinned buffers and anonymous memory when this one starts beside it)
    held_now = sum(x["mem_held"] if "mem_held" in x else x.get("mem_kernel", 0) for x in usable)
    ram_usable = sum(x["mem_total"] for x in usable) - held_now
    if al.get("memory_max"):
        ram_usable = min(ram_usable, al["memory_max"])
    # a server that can park keeps, while it waits, a host copy of what it had on the cards and does not have in
    # RAM already: its fixed weights and its KV rows (the experts on the cards are copies of the arenas')
    # (never more than the cards hold: a pool larger than a card is in host memory already)
    park_host = int(min(fixed, vram) * tp) if a.park else 0
    stop = None
    # beside other servers nothing is left over to be generous with: the server's own share counts as well
    # (--host-reserve-gb, --host-extra-gb) and so do the zones' watermarks. V4.1-1017 up and parked held 383 GiB of
    # 499; Flash-Next with its table in a file passed "63 + 21 of nine tenths of 96", took over 100 GiB, and its
    # load crawled in reclaim (11-22)
    own = int((host_reserve_gb + (a.host_extra_gb if a.host_reserve_gb is not None else 0.0)) * GiB)
    floor = sum(x.get("watermark_high", 0) for x in usable)
    kept = floor
    if al.get("memory_max") and al["memory_max"] < sum(x["mem_total"] for x in usable):
        kept = min(kept, 4 * GiB)
    iq1_repack_extra_bytes = None
    if a.gguf and e:
        # 2 MiB THP arenas + cudaHostRegister carry ~2% page-table/IOMMU overhead vs 3% on 4 KiB cache slabs.
        cap_1copy = (ram_usable - kept - park_host - own - table) / 1.02
        # If 2-copy GGUF RAM fits physical node_room but exceeds cgroup/host ram_usable, drop to 1-copy first.
        if held_times > 1 and (ram_need + park_host > (ram_usable - own if a.host_reserve_gb is not None else min(ram_usable * 0.9, ram_usable - kept - own))):
            held_times = 1
            gguf_nvme_prefill = True
            expert_ram = e["bytes_total"] + iq1m_extra
            ram_need = expert_ram + table
        # When raw 1-copy GGUF experts fit in RAM (e.g. 91 GiB on 128 GiB) even though full IQ1 repack
        # (+24 GiB) would overflow into cold demand-paged KtExpertCache, keep 1-copy THP RAM and cap
        # load-time IQ1 repack expansion to the remaining safe RAM budget.
        if held_times == 1 and iq1m_extra > 0 and (expert_ram > cap_1copy or short(pools)) and e["bytes_total"] <= cap_1copy:
            iq1_used = max(0.0, min(iq1m_extra, cap_1copy - e["bytes_total"]))
            expert_ram = e["bytes_total"] + iq1_used
            ram_need = expert_ram + table
            if not short(pools):
                iq1_repack_extra_bytes = int(iq1_used)
                notes.append(
                    f"GGUF experts kept in 1-copy THP RAM ({expert_ram / GiB:.1f} GiB; "
                    f"IQ1 repack capped to +{iq1_used / GiB:.1f} of +{iq1m_extra / GiB:.1f} GiB to avoid cold cache)"
                )
            else:
                expert_ram = e["bytes_total"] + iq1m_extra
                ram_need = expert_ram + table
    if a.beside and ram_need + park_host + own > ram_usable - floor:
        stop = (f"this model beside the servers that are up does not fit in RAM: it takes {ram_need / GiB:.0f} GiB "
                f"(experts" + (" and token table" if table else "") + f"), {own / GiB:.0f} GiB of its own beside them"
                + (f" and {park_host / GiB:.0f} GiB while parked" if park_host else "")
                + f", and {held_now / GiB:.0f} GiB of this machine's {sum(x['mem_total'] for x in usable) / GiB:.0f} are held now: "
                f"{(ram_usable - floor) / GiB:.0f} GiB are left")
        if table and ram_need - table + park_host + own <= ram_usable - floor:
            stop += f". With its token table ({table / GiB:.0f} GiB) read from a file it fits"
    # the experts do not fit in it: they stay on the drive and the RAM left after the server's own share is a cache
    # of them (kt-kernel's expert cache, one CPU pool), the routed ones read from the checkpoint as they are used.
    # The server's own share: --host-reserve-gb (dense weights' host copies, pinned streamer buffers, host KV,
    # Python) and what the caller says it adds (--host-extra-gb: HiCache, a model's own tables)
    cache, repack, hot_repack_frac, hot_repack_hits = 0, False, 0.0, 3
    fit_lim = (ram_usable - own) if a.host_reserve_gb is not None else min(ram_usable * 0.9, ram_usable - kept - own)
    if e and not stop and (ram_need + park_host > fit_lim or short(pools)):
        # and what no process can fill: the kernel's own memory on those nodes and their zones' high watermarks.
        # A cache sized to the last byte leaves the node at its low watermark with nothing reclaimable (shared and
        # pinned memory, no swap), and the next allocation there is an out-of-memory kill
        cache = int(ram_usable - kept - park_host - own)
        what = ""
        if a.gguf:
            # kt-kernel's GGUF cache stores IQ1_M tensors repacked for CPU decode (76 B/block vs 56 B raw,
            # no duplicate raw copy: 1.35x bytes for 2.8x faster IQ1_M CPU decode on Zen 2).
            # Enable eager repack-on-miss only when all experts fit in the cache; on partial caches,
            # repacking every evicted/re-read miss stalls the IO reader threads.
            iq1m = model["buckets"]["experts"]["types"].get("IQ1_M", 0)
            iq1s = model["buckets"]["experts"]["types"].get("IQ1_S", 0)
            extra = iq1m * (76 - 56) / 56 + iq1s * (76 - 50) / 50
            repack = bool(iq1m or iq1s) and cache >= e["bytes_total"] + extra + 4 * GiB
            # On partial GGUF caches, NVMe-streamed prefill shares the same KtExpertCache via
            # kt_gguf_cache_peek (raw blocks only). Hot-repacking evicts ~450 resident experts and
            # drops raw pointers to NULL, hurting both 35K/131K prefill (-17%..-22%) and cache hits.
            if not repack and (iq1m + iq1s) > 0:
                hot_repack_frac = 0.0
            cache = int(min(cache, e["bytes_total"] + (extra if repack else 0) + 4 * GiB))
            what = ", with IQ1 repack" if repack else (", with auto hot-repack" if hot_repack_frac < 0 else "")
        first = max(pools, key=lambda q: q["threads"])
        pools = [dict(first, threads=sum(q["threads"] for q in pools))]
        share = min(1.0, cache / e["bytes_total"])
        notes.append(f"the experts take {ram_need / GiB:.0f} GiB of RAM as this format is served from RAM and this server may use {(ram_usable - kept) / GiB:.0f}: "
                     f"an expert cache of {cache / GiB:.0f} GiB{what} ({100 * share:.0f}% of the experts' {e['bytes_total'] / GiB:.0f} GiB)"
                     + (", the rest read from the drive when routed" if share < 1 else "; the prefill reads them from the drive"))
    threads = sum(p["threads"] for p in pools)
    # the prefill chunk from what stays free after the pool and the hot slots (the lend returns hot VRAM for the
    # prefill, so the scratch may also take the hot slots' share: counted at half)
    hot_bytes = hot * slot * (e["moe_layers"] if e else 0)
    free_after = left - hot_bytes
    chunk = int(min(CHUNK_MAX, max(2048, (free_after + hot_bytes / 2) // PREFILL_SCRATCH_PER_TOKEN)))
    chunk -= chunk % 1024
    for p in pools:
        if p["page_cache"] > 32 * GiB:
            notes.append(f"node {p['node']} holds {p['page_cache'] / GiB:.0f} GiB of page cache: drop it before the launch (another model's files) or the arenas spill to the other node")
    m = host["memory"]
    if m["swap_total"]:
        notes.append("swap is on: swapoff before a streamed-prefill launch")
    if m["thp_enabled"] != "madvise":
        notes.append(f"THP enabled={m['thp_enabled']}: madvise expected")
    if m["min_free_kbytes"] < 4 * 1024 * 1024:
        notes.append(f"min_free_kbytes {m['min_free_kbytes'] // 1024} MiB: 8 GiB on this host for the pinned arenas")
    busy = host.get("gpu_in_use", [])
    if busy:
        notes.append("GPUs in use: " + ", ".join(f"{u['name']}({u['pid']})" for u in busy))
    return {"tp": tp, "gpus": [g["uuid"] for g in ranks], "gpu_nodes": [g["numa_node"] for g in ranks],
            "vram_per_rank": vram, "mem_fraction": 1.0, "budget": budget,
            "graphs": graphs, "free_min": a.free_min_gb * GiB,
            "terms": ({"weights_fixed": cal["weights_fixed"], "draft": 0 if cal.get("includes_draft") else draft, "kv_pool": kv, "linear_states": lin, "overhead": cal["overhead"]} if cal else
                      {"dense+hc": dense, "lm_head": lm_head, "token_table": embed, "draft": draft, "kv_pool": kv,
                       "linear_states": lin, "cuda_context": CUDA_CONTEXT}),
            "pool_predicted_tokens": int((budget - fixed + kv - hot * slot * (e["moe_layers"] if e else 0)) / max(1, kv / max(1, a.context))) if cal else None,
            "left_for_hot": left, "hot_experts_per_layer": hot, "lent_from_empty_pool": lent, "moe_layers": e["moe_layers"] if e else 0,
            "hot_fixed_with_kv_lend": max(0, hot - lent), "expert_slot_per_rank": slot,
            "context": a.context, "model_context": a.model_context,
            # without the package's pool (kv-vmm, host KV off): the tokens of KV the card itself holds, and SGLang's
            # static share of the card that leaves the graphs and the decode's free memory
            "card_context": max(4096, min(a.context, fit)), "card_fraction": round(budget / vram, 3), "kv_bytes_per_token": kv_tok, "kv_dtype": a.kv_dtype, "mamba_slots": a.mamba_slots, "chunk": chunk,
            "cpu_pools": pools, "node_need": {str(n): int(v) for n, v in sorted(node_need(pools).items())}, "threads": threads, "expert_cache_bytes": cache, "expert_cache_iq1m_copy": repack, "expert_cache_hot_repack_frac": hot_repack_frac, "expert_cache_hot_repack_hits": hot_repack_hits, "expert_cache_post_load_bytes": int(post_load_bytes), "gguf_nvme_prefill": gguf_nvme_prefill, "gguf_page_cache_fits": bool(gguf_nvme_prefill and not cache and e and (ram_usable - kept - park_host - own - ram_need) >= e["bytes_total"]), "gguf_iq1m_repack": bool(iq1m_extra and not cache), "gguf_iq1_repack_extra_bytes": (iq1_repack_extra_bytes if not cache else None), "ram_usable": ram_usable, "ram_held_now": held_now, "ram_need_experts_ple": ram_need, "vision_bytes": int(vision_bytes), "ram_park_host": park_host, "table_in_file": bool(a.table_in_file or auto_ple_file), "auto_ple_file": bool(auto_ple_file), "stop": stop, "notes": notes}


def table(p):
    g = lambda x: f"{x / GiB:6.2f} GiB"
    lines = [f"tp {p['tp']} on nodes {p['gpu_nodes']}: VRAM {g(p['vram_per_rank'])} - graphs {g(p['graphs'])} - free kept {g(p['free_min'])} "
             f"= static {g(p['budget'])} per rank (--mem-fraction-static {p['mem_fraction']})"]
    for k, v in p["terms"].items():
        lines.append(f"  {k:14s} {g(v)}")
    lines.append(f"  left for hot  {g(p['left_for_hot'])} -> {p['hot_experts_per_layer']} hot experts per layer (slot {p['expert_slot_per_rank'] / 2**20:.2f} MiB per rank); "
                 f"with KT_HOT_KV_LEND the empty pool lends ~{p['lent_from_empty_pool']} more, so KT_GPU_EXPERTS={p['hot_fixed_with_kv_lend']} then")
    lines.append(f"context {p['context']}" + (f" of the model's {p['model_context']}" if p['context'] != p['model_context'] else "")
                 + f" ({p['kv_dtype']} KV, pool = context), mamba slots {p['mamba_slots']}, prefill chunk {p['chunk']}"
                 + (f"; pool predicted at this hot: {p['pool_predicted_tokens']} tokens" if p.get("pool_predicted_tokens") else ""))
    lines.append("cpu pools: " + ", ".join(f"node {q['node']} x {q['threads']} threads (free {q['ram_free'] / GiB:.0f} GiB, page cache {q['page_cache'] / GiB:.0f})" for q in p["cpu_pools"])
                 + f"; experts + PLE in RAM {g(p['ram_need_experts_ple'])}" + (" (the token table in a file)" if p.get("table_in_file") else ""))
    for n in p["notes"]:
        lines.append(f"! {n}")
    return "\n".join(lines)


def env_line(p):
    # the names your launcher maps to sglang's --tp, --kt-num-gpu-experts, --mem-fraction-static, --context-length,
    # --chunked-prefill-size, --kt-cpuinfer, --max-mamba-cache-size, --kv-cache-dtype
    return (f"TP={p['tp']} KT_GPU_EXPERTS={p['hot_experts_per_layer']} KT_GPU_EXPERTS_WITH_KV_LEND={p['hot_fixed_with_kv_lend']} "
            f"MEM_FRACTION={p['mem_fraction']} CONTEXT={p['context']} CHUNK={p['chunk']} KT_CPU_THREADS={p['threads']} "
            f"MAMBA_SLOTS={p['mamba_slots']} KV_DTYPE={'fp8_e4m3' if p['kv_dtype'] == 'fp8' else 'bfloat16'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir")
    ap.add_argument("--gguf")
    ap.add_argument("--experts-from")
    ap.add_argument("--tp", type=int, default=2)
    ap.add_argument("--context", type=int, help="tokens (default: the model's context, see --max-context)")
    ap.add_argument("--max-context", type=int, help="the context the profile serves when it is not max_position_embeddings")
    ap.add_argument("--min-hot", type=int, default=0, help="hot experts a layer the model needs (Flash-Next: 1)")
    ap.add_argument("--free-min-gb", type=float, default=1.0, help="free memory decode keeps beside the graphs, GiB")
    ap.add_argument("--kv-dtype", choices=["bf16", "fp8"], default="bf16")
    ap.add_argument("--mamba-slots", type=int, default=8)
    ap.add_argument("--embed-host", type=int, default=1)
    ap.add_argument("--draft-bytes", type=float)
    ap.add_argument("--host-reserve-gb", type=float, default=None,
                    help="RAM the server takes beside the experts, GiB (default: auto-sized from dense, embed, host KV, and per-rank runtime)")
    ap.add_argument("--host-extra-gb", type=float, default=0.0, help="more RAM the launch takes beside that, GiB")
    ap.add_argument("--table-in-file", action="store_true", help="the launch reads the per-layer token table from a file: it is not counted as RAM")
    ap.add_argument("--park", action="store_true", help="the server can park (YUZURI_PARK=1): the host copy it keeps while it waits is counted")
    ap.add_argument("--beside", action="store_true", help="other servers are up: stop when this one does not fit in the RAM they leave")
    ap.add_argument("--host-json")
    ap.add_argument("--model-json")
    ap.add_argument("--env", action="store_true")
    ap.add_argument("--constants", help="a profile JSON with \"constants\", or a JSON of the constants")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    a.constants_dict = None
    if a.constants:
        cj = json.load(open(a.constants))
        a.constants_dict = cj.get("constants", cj)
    host = load([sys.executable, os.path.join(HERE, "hostprobe.py"), "--json"], a.host_json)
    mcmd = [sys.executable, os.path.join(HERE, "modelprobe.py"), a.model_dir, "--json"] + (["--gguf", a.gguf] if a.gguf else []) \
        + (["--experts-from", a.experts_from] if a.experts_from else [])
    model = load(mcmd, a.model_json)
    a.model_context = a.max_context or int(model["config"].get("max_position_embeddings") or 0) or 65536
    a.context_auto = a.context is None
    if a.context is None:
        a.context = a.model_context
    p = plan(host, model, a)
    if a.env:
        print(env_line(p))
    elif a.json:
        print(json.dumps(p, indent=1))
    else:
        print(table(p))


if __name__ == "__main__":
    sys.exit(main())

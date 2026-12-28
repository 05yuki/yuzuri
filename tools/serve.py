#!/usr/bin/env python3
"""Serve a model with Yuzuri: probe the host, size the launch, set the profile's knobs, start SGLang.

usage: serve.py --package --venv SERVER_VENV [--profile auto|FILE.json] --config-dir DIR [--experts DIR | --gguf DIR]
                [--draft-dir DIR] [--tp 1|2] [--context T] [--host 127.0.0.1] [--port 8080]
                [--max-running-requests auto|N] [--hot N] [--chunk C]
                [--kv-dtype bf16|fp8] [--mamba-slots N] [--threads N] [--placement FILE] [--hot-seed JSON]
                [--draft-hot FILE] [--log-dir DIR] [--cache-dir DIR] [--env KEY=VALUE ...] [--background] [--dry-run]
                [--no-plan]

  --package --venv   the server's venv, with Yuzuri installed into it by ./setup.sh (yuzuri.pth): the SGLang and
                 kt-kernel installed there serve, with Yuzuri's hooks on
  --recipe       instead of --package: a deepseek-v4.1-flash-1017-ktransformers checkout whose tree carries the
                 same changes as patches: its .venv, third_party/sglang, prebuilt/lib and build/cuda-home serve
  --host         the address the server listens on (default 127.0.0.1, this machine only; SGLang asks for no key
                 unless --server-arg="--api-key KEY")
  --profile      auto (the default): the command line and environment built from the checkpoint (auto_profile.py);
                 or FILE.json, a launch captured with tools/profile-from-launch.py (command line, env, weights layout)
  --config-dir   the model directory SGLang loads (config + tokenizer; for a GGUF serve, tools/make-config-dir.py)
  --gguf / --experts   where the experts are (a GGUF dir, or a second checkpoint dir); default: the config dir
  --draft-dir    the MTP draft directory when the profile serves one (tools/make-draft-dir.py)
  --context      default: the model's context (the profile's max_context, else max_position_embeddings); the KV
                 pool is the context, never cut to fit: the KV the card cannot hold goes to host memory
  --env KEY=VALUE   override profile defaults. A conflicting final setting stops the launch.
  --hot / --chunk / --threads   override the plan (tools/plan-launch.py prints the arithmetic). There is no memory
                 fraction to set (--mem-fraction-static 1.0: the pool's pages are mapped as they are used)
  --plan         the prefill chunk planned per request over the KV pool's free pages (kv-vmm/; README, "The chunk
                 per request"): the launch chunk becomes --plan-cap, the lend's own chunk the fallback; a setup's
                 first launch runs the lend at its chunk and measures, the next ones plan
The server log and a manifest (command, env, plan, package versions) go to --log-dir/<timestamp>/.
"""
import argparse
import datetime
import glob
import importlib.metadata as md
import json
import os
import shlex
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
PACKAGE_TREE = os.path.join(os.path.dirname(HERE), "python", "yuzuri", "tree")
FEATURES = os.path.join(os.path.dirname(HERE), "python", "yuzuri", "features.json")


# the chunk ceiling before this setup has measured a window: SGLang sizes some buffers by its chunked-prefill size at
# startup (the sliding-window and linear-attention pools, DeepSeek V4's hyper-connection buffers), so it needs one
FIRST_CEILING = 36864


def measured_ceiling(cache_dir, key, context, align=1024):
    """The most rows a prefill window on these cards has room for, from the lend's records of an earlier launch
    (lend-hint-<key>-rank<N>.json: each measured window's free memory, the KV loan it could borrow and its cost a
    row): per rank the largest over its windows, the smallest over the ranks, in whole steps of align and no longer
    than the context; None before a launch has measured one. The free memory is measured before the loan goes out,
    so without the loan the ceiling could never exceed the loan-less room (GLM 36864 -> 16384, 11-09)."""
    per_rank = []
    for f in sorted(glob.glob(os.path.join(cache_dir, f"lend-hint-{key}-rank*.json"))):
        try:
            with open(f) as fh:
                h = json.load(fh)
        except (OSError, ValueError):
            continue
        margin = int(h.get("margin_mb", 256)) << 20
        best = 0
        for p in (h.get("points") or {}).values():
            room = p.get("free", 0) + p.get("loan_room", 0)
            if p.get("per_row", 0) > 0 and room > margin:
                best = max(best, int((room - margin) // p["per_row"]))
        if best:
            per_rank.append(best)
    if not per_rank:
        return None
    return max(4 * align, min(min(per_rank) // align * align, context))


def plan_carried(cache_dir, key, moe_dir, stream_auto=False):
    """Whether the server will plan its first window from an earlier launch's forwards (kt_prefill_plan._carry_in):
    every rank's hint file holds them, measured with this package's code (the stamp kt_prefill_plan._stamp makes)."""
    import hashlib

    h = hashlib.sha1()
    try:
        for n in sorted(os.listdir(moe_dir)):
            if n.endswith(".py"):
                with open(os.path.join(moe_dir, n), "rb") as fh:
                    h.update(n.encode() + fh.read())
    except OSError:
        return False
    files = sorted(glob.glob(os.path.join(cache_dir, f"lend-hint-{key}-rank*.json")))
    for f in files:
        try:
            with open(f) as fh:
                plan = json.load(fh).get("plan") or {}
        except (OSError, ValueError):
            return False
        if plan.get("stamp") != h.hexdigest()[:16] or len({p[0] for p in plan.get("points", [])}) < 2:
            return False
    if files and stream_auto:
        # the length a prefill streams from, measured by the same prompts (kt_stream_threshold)
        try:
            with open(os.path.join(cache_dir, f"lend-hint-{key}.stream.json")) as fh:
                rec = json.load(fh)
        except (OSError, ValueError):
            return False
        if rec.get("stamp") != h.hexdigest()[:16] or not rec.get("threshold") or not rec.get("streamed"):
            return False
    return bool(files)


def feature_table():
    with open(FEATURES) as f:
        return json.load(f)


def list_features():
    t = feature_table()
    for f in t["features"]:
        need = f", needs {', '.join(f['requires'])}" if f["requires"] else ""
        rec = f", recipe tier 1 {f['recipe']}" if f.get("recipe") else ""
        tag = " (opt-in)" if f.get("opt_in") else (" (in base)" if f.get("base") else "")
        print(f"{f['name']:<20} {f['for']}{need}{rec}{tag}")
    for f in t["always"]:
        rec = f", recipe {f['recipe']}" if f.get("recipe", "-") != "-" else ""
        print(f"{f['name']:<20} {f['for']} (always on: no switch{rec})")


def pick_features(on_arg, without_arg):
    """(the features off, the names on): every feature on unless --features names the ones wanted (or none);
    --without drops some. A feature on whose prerequisite is off stops the launch with what to add."""
    t = feature_table()
    by = {f["name"]: f for f in t["features"]}

    alias = {f["recipe"]: f["name"] for f in t["features"] if f.get("recipe")}

    def names(arg):
        got = {alias.get(n.strip(), n.strip()) for n in (arg or "").split(",") if n.strip()}
        if "base" in got:
            got = got - {"base"} | {f["name"] for f in t["features"] if f.get("base")}
        bad = got - set(by) - {"all", "none"}
        if bad:
            raise SystemExit(f"unknown feature {', '.join(sorted(bad))} (serve.py --list-features)")
        return got

    default_on = {f["name"] for f in t["features"] if not f.get("opt_in")}
    want = names(on_arg)
    if not want:
        want = set(default_on)
    elif want == {"none"}:
        want = set()
    elif "all" in want:
        want = (want - {"all"}) | default_on
    drop = names(without_arg)
    want -= drop
    for n in sorted(want):
        miss = [r for r in by[n]["requires"] if r not in want]
        if miss:
            raise SystemExit(f"feature {n} needs {', '.join(miss)}: add them, or --without {n}")
    feat_off = [by[n] for n in by if n not in want and (not by[n].get("opt_in") or n in drop)]
    return feat_off, [n for n in by if n in want]


def sh(cmd, **kw):
    r = subprocess.run(cmd, capture_output=True, text=True, **kw)
    if r.returncode:
        raise SystemExit(f"{' '.join(cmd[:3])} failed:\n{r.stderr[-2000:]}")
    return r.stdout


def wait_for_leaving(probe, limit_s=180.0, unlisted_min=1 << 30):
    """The host as hostprobe reads it, once no card holds memory for a server on its way out.

    A server that was just stopped leaves nvidia-smi's listing several seconds before the driver frees its memory:
    that waits for the last process with the card's device file open (its launcher). A plan made in between reads
    the memory as taken and sizes the launch from what is left. So when a card holds more than unlisted_min that no
    listed process accounts for, and no listed process is using the cards, this waits for the processes on their
    way out (hostprobe's exiting) to end, or, with none, for the driver to give the memory back, then probes again.
    The processes holding the card's device file are not waited for by themselves: on a card that drives a display
    the desktop's processes hold it for good (11-27: ibus-x11 and mutter named while a stopped server exited).
    After limit_s it stops with the cards, the memory and the processes that hold them."""
    t0 = time.time()
    said = set()
    while True:
        host = probe()
        if host["gpu_in_use"]:
            return host  # a server is on the cards: the check after this says so, or --beside starts next to it
        held = [g for g in host.get("gpu_leaving", []) if g["unlisted"] > unlisted_min]
        if not held:
            return host
        leaving = {p["pid"]: p["name"] for p in host.get("exiting", [])}
        pids = sorted(leaving)
        key = (tuple(pids), len(held))
        what = ", ".join("%.1f GiB" % (g["unlisted"] / (1 << 30)) for g in held)
        if key not in said:
            said.add(key)
            print(f"! the cards hold {what} for no listed process: waiting for "
                  + (", ".join(f"{leaving[p]}({p})" for p in pids) + " to finish exiting" if pids
                     else "the driver to free it"), flush=True)
        if time.time() - t0 > limit_s:
            holders = sorted({f"{p['name']}({p['pid']})" for g in held for p in g["pids"]})
            raise SystemExit(f"the cards still hold {what} for no listed process after {limit_s:.0f} s "
                             f"(processes with the cards open: {', '.join(holders) or 'none readable'})")
        end = time.time() + 5.0
        while time.time() < end and any(os.path.exists(f"/proc/{p}") for p in pids):
            time.sleep(0.1)
        if not pids:
            time.sleep(1.0)


def wait_for_exiting(probe, host, limit_s=180.0):
    """The host once no process is on its way out.

    A server leaves the cards before its process has given back its RAM: a scheduler unmapping a few hundred GiB of
    expert arenas is in do_exit for seconds after its CUDA context is gone (11-27: 340 GiB over 10 s, falling in
    steps with pauses of 5 s). A plan made in between counts those arenas as another server's and serves the experts
    from a cache, or stops for lack of RAM. hostprobe lists the processes with a thread still exiting; with no server
    on the cards this waits for them to end and probes again. After limit_s it plans from what is held then."""
    t0, said = time.time(), set()
    while not host["gpu_in_use"] and host.get("exiting"):
        names = ", ".join(f"{p['name']}({p['pid']})" for p in host["exiting"])
        pids = {p["pid"] for p in host["exiting"]}
        if not pids <= said:
            said |= pids
            print(f"! waiting for {names} to finish exiting: the RAM it gives back is the next plan's", flush=True)
        if time.time() - t0 > limit_s:
            print(f"! {names} still exiting after {limit_s:.0f} s: planning from what is held now", flush=True)
            break
        end = time.time() + 5.0
        while time.time() < end and any(os.path.exists(f"/proc/{p}") for p in pids):
            time.sleep(0.1)
        host = probe()
    return host

def model_layers(config_dir):
    c = json.load(open(os.path.join(config_dir, "config.json")))
    t = c.get("text_config", c)
    return int(t.get("num_hidden_layers") or 1)


def fill(items, vals):
    out = []
    for it in items:
        s = it
        for k, v in vals.items():
            s = s.replace("{" + k + "}", str(v))
        out.append(s)
    return out


def _cache_reads(pieces, expert_bytes):
    """Estimate one cache miss in waves of parallel reads, including the last partial wave."""
    import math

    candidates = []
    for kib, spec in pieces.items():
        for sample in spec["curve"]:
            readers, latency = sample["threads"], sample["read_ms"]
            if expert_bytes > 0 and readers > 0 and latency > 0 and sample["gb_per_s"] > 0:
                waves = math.ceil(expert_bytes / (int(kib) * 1024 * readers))
                candidates.append((waves * latency, readers, int(kib)))
    return min(candidates, default=None)


def io_threads(env: dict, checkpoint: str, cache_dir: str, nodes, expert_bytes=0) -> str:
    """The drive's reader pools when a feature reads the checkpoint while serving (kt-kernel's MXFP4 expert cache,
    the GGUF NVMe streamer). For MXFP4 misses minimize estimated single-expert latency. For streams use as many readers as reach 90% of the drive's best rate (tools/io-probe.py, measured once
    a drive and kept in cache_dir), on the second hardware threads of the serving nodes' cores (KT_IO_CPUS; none
    without SMT). Variables already set stay. Returns the line to print, '' when nothing reads the drive."""
    mxc = env.get("KT_MXFP4_EXPERT_CACHE_GIB", "0") not in ("", "0")
    nvme = env.get("KT_GGUF_STREAM_SOURCE") == "nvme"
    if not (mxc or nvme):
        return ""
    import importlib.util

    here = os.path.dirname(os.path.abspath(__file__))
    spec = importlib.util.spec_from_file_location("io_probe", os.path.join(here, "io-probe.py"))
    probe = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(probe)
    files = sorted([os.path.join(d, f) for d, _, fs in os.walk(checkpoint) for f in fs
                    if f.endswith((".gguf", ".safetensors"))], key=os.path.getsize, reverse=True)
    if not files:
        return f"drive reads: no checkpoint files under {checkpoint} to probe; the reader pools keep their defaults"
    dev = probe.block_device(files[0])
    key = "".join(c if c.isalnum() else "-" for c in f"{dev['device']}-{dev.get('model') or ''}").strip("-")
    out = os.path.join(cache_dir, f"io-probe-{key}.json")
    if not os.path.exists(out):
        os.makedirs(cache_dir, exist_ok=True)
        print(f"probing the drive under {checkpoint} ({dev['device']}, {dev.get('model')}): about a minute, once",
              flush=True)
        subprocess.run([sys.executable, os.path.join(here, "io-probe.py"), checkpoint, out,
                        "--piece-kib", "1024,2048"], check=True)
    pieces = json.load(open(out))["pieces"]
    said = []
    piece_var = "KT_MXFP4_CACHE_PIECE_KIB"
    reader_var = "KT_MXFP4_CACHE_READERS"
    if mxc and expert_bytes and piece_var not in env and reader_var not in env:
        # Keep stream throughput calibration independent from cache miss latency.
        latency_file = os.path.join(cache_dir, f"io-cache-v1-{key}.json")
        if not os.path.exists(latency_file):
            subprocess.run([sys.executable, os.path.join(here, "io-probe.py"), checkpoint, latency_file,
                            "--piece-kib", "128,256,512,1024,2048", "--seconds", "1"], check=True)
        with open(latency_file) as f:
            choice = _cache_reads(json.load(f)["pieces"], expert_bytes)
        if choice:
            ms, readers, kib = choice
            env[piece_var], env[reader_var] = str(kib), str(readers)
            said.append(f"estimated {ms:.2f} ms per expert miss")
    if mxc and piece_var in env:
        said.append(f"{piece_var}={env[piece_var]}")
    for var, kib, on in (
        ("KT_MXFP4_STREAM_READERS", "1024", mxc),
        ("KT_MXFP4_CACHE_READERS", "1024", mxc),
        ("KT_GGUF_STREAM_READERS", "2048", nvme),
    ):
        if on and var in env:
            said.append(f"{var}={env[var]} (configured)")
        elif on and kib in pieces:
            env[var] = str(pieces[kib]["saturating_threads"])
            said.append(f"{var}={env[var]} ({pieces[kib]['best_gb_per_s']:.1f} GB/s at {kib} KiB)")
    if "KT_IO_CPUS" not in env:
        rows = [ln.split(",") for ln in subprocess.run(["lscpu", "-p=CPU,CORE,NODE"], capture_output=True,
                                                         text=True).stdout.splitlines() if not ln.startswith("#")]
        seen, second = set(), []
        for cpu, core, node in rows:
            if node.isdigit() and int(node) in set(nodes):
                if (node, core) in seen:
                    second.append(cpu)
                seen.add((node, core))
        if second:
            env["KT_IO_CPUS"] = ",".join(second)
            said.append(f"KT_IO_CPUS on the {len(second)} second hardware threads of nodes {sorted(set(nodes))}")
    return f"drive reads ({dev['device']}): " + ("; ".join(said) if said else "everything already set")


_SECRET_ENV_SUBSTRS = ("API_KEY", "TOKEN", "SECRET", "PASSWORD")


def redact_cmd(cmd: list[str]) -> list[str]:
    """Return a copy of argv with --api-key / --admin-api-key values replaced by <redacted>."""
    out = []
    hide_next = False
    for tok in cmd:
        if hide_next:
            out.append("<redacted>")
            hide_next = False
            continue
        if tok in ("--api-key", "--admin-api-key"):
            out.append(tok)
            hide_next = True
        elif tok.startswith("--api-key="):
            out.append("--api-key=<redacted>")
        elif tok.startswith("--admin-api-key="):
            out.append("--admin-api-key=<redacted>")
        else:
            out.append(tok)
    return out


def redact_env(env: dict[str, str]) -> dict[str, str]:
    """Return filtered manifest env with secret-looking keys redacted."""
    out = {}
    for k, v in env.items():
        if not k.startswith(("KT_", "SGLANG_", "CUDA_", "OMP_", "NCCL_", "TORCH")):
            continue
        ku = k.upper()
        out[k] = "<redacted>" if any(s in ku for s in _SECRET_ENV_SUBSTRS) else v
    return out


def check_launch_env(inherited, overrides, effective):
    """Catch mislabeled runs after all profile, feature and memory-plan adjustments."""
    conflicts = sorted(k for k, v in overrides.items() if effective.get(k, "") != v)
    if conflicts:
        raise SystemExit("launch settings conflict with --env for " + ", ".join(conflicts))
    # Report names only. The inherited environment can include credentials.
    shadowed = sorted(k for k, v in inherited.items()
                      if k.startswith(("KT_", "SGLANG_")) and k not in overrides
                      and effective.get(k) != v)
    if shadowed:
        print("warning: launch settings override inherited " + ", ".join(shadowed)
              + ". Use --env KEY=VALUE for an explicit override.", file=sys.stderr)


def auto_max_running_requests(plan: dict, cap: int = 4,
                              graph_step: int = 256 << 20,
                              headroom_min: int = 2 << 30,
                              max_share: float = 0.15,
                              *,
                              host_kv: bool = True,
                              offload_graphs: bool = True,
                              offload_mamba: bool = True,
                              active_floor: int = 512 << 20) -> int:
    """Choose 1..cap concurrent requests from a single-request launch plan without hardcoding model names.

    When host KV (kv-vmm + host-kv) and multi-graph offload (KT_MULTI_GRAPH_OFFLOAD=1) are active, idle bs>=2
    decode graphs and extra Mamba slots (KT_MAMBA_SLOT_OFFLOAD=1) stay in host RAM while kt_prefill_plan sizes
    prefill chunks to live VRAM, so cap (4) is selected by default unless the card's total dynamic room
    (left_for_hot + kv_pool) cannot hold the active restore footprint (one bs=n decode graph plus active linear
    states). When host KV or graph offload is disabled, falls back to the static VRAM-only headroom budget.
    """
    cap_n = max(1, int(cap))
    terms = plan.get("terms") or {}
    left_1 = float(plan.get("left_for_hot") or 0.0)
    lin_1 = float(terms.get("linear_states") or 0.0)

    if host_kv and offload_graphs:
        if not offload_mamba and lin_1 > 0:
            if left_1 <= float(headroom_min):
                return 1
            for n in range(cap_n, 1, -1):
                extra = (n - 1) * lin_1
                if extra <= left_1 * float(max_share) and left_1 - extra >= float(headroom_min):
                    return n
            return 1
        kv_pool = terms.get("kv_pool")
        if kv_pool is None:
            return cap_n
        # Without hot-lend (hot_experts_per_layer == 0), promoting offloaded Mamba slots cannot
        # borrow VRAM by shrinking hot expert slots, so extra linear_states must stay within the
        # static headroom_min budget (2 GiB left) on left_1.
        has_hot = plan.get("hot_experts_per_layer")
        if lin_1 > 0 and has_hot is not None and int(has_hot) <= 0:
            if left_1 <= float(headroom_min):
                return 1
            for n in range(cap_n, 1, -1):
                extra = float(graph_step) + (n - 1) * lin_1
                if left_1 - extra >= float(headroom_min):
                    return n
            return 1
        dynamic_room = left_1 + float(kv_pool)
        for n in range(cap_n, 1, -1):
            active_need = float(graph_step) + (n - 1) * lin_1
            if dynamic_room - active_need >= float(active_floor):
                return n
        return 1

    ctx = int(plan.get("context") or 0)
    card_ctx = int(plan.get("card_context") if plan.get("card_context") is not None else ctx)
    if ctx > 0 and card_ctx < ctx:
        return 1
    if left_1 <= float(headroom_min):
        return 1
    for n in range(cap_n, 1, -1):
        extra = (n - 1) * (lin_1 + float(graph_step))
        if extra <= left_1 * float(max_share) and left_1 - extra >= float(headroom_min):
            return n
    return 1


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--profile", default="auto", help="auto (built from the checkpoint), or a JSON captured with tools/profile-from-launch.py")
    ap.add_argument("--venv", help="the server's Python venv (SGLang and kt-kernel installed in it)")
    ap.add_argument("--recipe", help="a recipe checkout (deepseek-v4.1-flash-1017-ktransformers): its .venv, "
                                     "third_party/sglang, prebuilt/lib and build/ when --venv is not given")
    ap.add_argument("--config-dir", required=True)
    ap.add_argument("--gguf")
    ap.add_argument("--experts")
    ap.add_argument("--draft-dir")
    ap.add_argument("--tp", type=int)
    ap.add_argument("--context", type=int)
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--host", default="127.0.0.1",
                    help="address the server listens on (default 127.0.0.1: this machine only). SGLang has no "
                         "authentication unless --server-arg=\"--api-key KEY\" sets one: give 0.0.0.0 only on a "
                         "network where every machine may use the model")
    ap.add_argument("--max-running-requests", default="auto",
                    help="requests SGLang runs at once ('auto' chooses 1..4 from VRAM headroom, or an explicit integer); "
                         "a long prompt holds the others while it prefills")
    ap.add_argument("--hot", type=int)
    ap.add_argument("--free-min-gb", type=float,
                    help="GiB of each card the plan keeps free of weights and pool (default: the profile's, 1)")
    ap.add_argument("--chunk", type=int)
    ap.add_argument("--kv-dtype", choices=["bf16", "fp8"])
    ap.add_argument("--mamba-slots", type=int)
    ap.add_argument("--threads", type=int)
    ap.add_argument("--placement")
    ap.add_argument("--hot-seed")
    ap.add_argument("--draft-hot")
    ap.add_argument("--served-model-name")
    ap.add_argument("--log-dir", default=os.path.join(os.getcwd(), "logs"))
    ap.add_argument("--cache-dir", default=os.path.expanduser("~/.cache/kt-serve"))
    ap.add_argument("--env", action="append", default=[], help="KEY=VALUE, overrides any default")
    ap.add_argument("--server-arg", action="append", default=[], metavar="ARGS",
                    help="arguments passed on to sglang.launch_server as they are, e.g. --server-arg='--enable-hierarchical-cache --hicache-write-policy write_back --hicache-ratio 2'")
    ap.add_argument("--beside", action="store_true",
                    help="start although other processes hold memory on these cards (a server parked with YUZURI_PARK=1): the plan "
                         "counts what they hold now, so they must be parked before this launch and while this server runs")
    ap.add_argument("--no-calibrate", action="store_true",
                    help="a setup's first launch measures the prefill plan on the first requests, not on prompts of "
                         "its own before it reports ready")
    ap.add_argument("--wrap", default="", help="run the server under this command (a profiler: 'nsys launch ...'); "
                                              "server.pid is then the wrapper's")
    ap.add_argument("--background", action="store_true")
    ap.add_argument("--host-reserve-gb", type=float, help="RAM the server takes beside the experts, GiB (read when the experts do not fit in RAM; default 42)")
    ap.add_argument("--host-extra-gb", type=float, default=0.0, help="RAM this launch adds to that, GiB (HiCache, a model's own tables)")
    ap.add_argument("--table-in-file", action="store_true",
                    help="per-layer token/engram table is read from disk (do not count ple_bytes as anonymous RAM)")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--no-plan", action="store_true", help="the prefill lend alone: no KV loan, no chunk per request")
    ap.add_argument("--package", action="store_true",
                    help="Yuzuri as a package an unchanged SGLang loads at startup (yuzuri.pth in the venv: "
                         "tools/install-pth.py), not patches in the recipe's tree")
    ap.add_argument("--sglang", help="the SGLang checkout to serve (default: the recipe's third_party/sglang)")
    ap.add_argument("--features", help="the features on, comma-separated, or all / base / none (default: all; "
                                       "--list-features)")
    ap.add_argument("--without", help="features off, comma-separated")
    if "--list-features" in sys.argv[1:]:
        list_features()
        return 0
    a = ap.parse_args()
    for assignment in a.env:
        if "=" not in assignment or assignment.startswith("="):
            ap.error("--env requires KEY=VALUE")
    extra_env = dict(kv.split("=", 1) for kv in a.env)
    feat_off, feat_on = pick_features(a.features, a.without)

    if a.profile == "auto":
        # a model no profile names: the command and environment from what the checkpoint holds (auto_profile.py)
        sys.path.insert(0, HERE)
        import auto_profile

        pf = None
        prof = auto_profile.build(os.path.abspath(a.config_dir), a.experts and os.path.abspath(a.experts),
                                  a.gguf and os.path.abspath(a.gguf), a.tp or 2)
        print(f"profile {prof['description']}", flush=True)
    else:
        # a launch somebody captured on their own machine (tools/profile-from-launch.py); the repository keeps none
        if not os.path.isfile(a.profile):
            raise SystemExit(f"--profile {a.profile}: no such file. The default, auto, builds the launch from the "
                             f"checkpoint; a JSON written by tools/profile-from-launch.py is the only other choice.")
        pf = a.profile
        prof = json.load(open(pf))
    w = prof["weights"]
    for k in ("recipe", "config_dir", "gguf", "experts", "draft_dir", "placement", "hot_seed", "draft_hot", "log_dir", "cache_dir"):
        v = getattr(a, k)
        if v:
            setattr(a, k, os.path.abspath(os.path.expanduser(v)))
    if not a.venv and not a.recipe:
        raise SystemExit("--venv <the server's venv> (or --recipe <checkout>) is needed")
    a.venv = os.path.abspath(os.path.expanduser(a.venv)) if a.venv else os.path.join(a.recipe, ".venv")
    # a venv inside a recipe checkout (its parent holds prebuilt/lib: kt-kernel's hwloc): that checkout's libraries,
    # toolkit and caches serve, as its own serve.sh gives them
    if not a.recipe and os.path.isdir(os.path.join(os.path.dirname(a.venv), "prebuilt", "lib")):
        a.recipe = os.path.dirname(a.venv)
    # the SGLang served: --sglang, the recipe's tree, else the one installed in the venv (no PYTHONPATH)
    a.tree = (os.path.abspath(os.path.expanduser(a.sglang)) if a.sglang
              else os.path.join(a.recipe, "third_party", "sglang") if a.recipe and not a.package else None)
    py = os.path.join(a.venv, "bin", "python")
    cfg_file = os.path.join(a.config_dir, "config.json")
    if not os.path.exists(cfg_file) and os.path.exists(os.path.join(a.config_dir, "params.json")):
        cfg_file = os.path.join(a.config_dir, "params.json")
    must = [(py, "venv python"), (cfg_file, "config dir")]
    if a.tree:
        must.append((os.path.join(a.tree, "python", "sglang"), "sglang tree"))
    for p, what in must:
        if not os.path.exists(p):
            raise SystemExit(f"{what} not found: {p}")
    if a.package:
        pth = glob.glob(os.path.join(a.venv, "lib", "python3*", "site-packages", "yuzuri.pth"))
        want = os.path.join(os.path.dirname(HERE), "python")
        if not pth or want not in open(pth[0]).read().split("\n"):
            raise SystemExit(f"yuzuri.pth for {want} not in {a.venv}: run setup.sh --package {a.venv}")
    if not a.package and not a.recipe:
        raise SystemExit("without --package the recipe's patched tree serves: --recipe <checkout>")
    # libkv_vmm.so: the package's own (setup.sh --package builds it next to kt_kv_vmm.py), else the recipe's
    kv_vmm_lib = os.path.join(PACKAGE_TREE, "srt", "layers", "moe", "libkv_vmm.so")
    if not (a.package and os.path.exists(kv_vmm_lib)):
        kv_vmm_lib = os.path.join(a.recipe, "build", "libkv_vmm.so") if a.recipe else ""
    if not kv_vmm_lib or not os.path.exists(kv_vmm_lib):
        raise SystemExit("libkv_vmm.so not found: setup.sh --package builds it")
    cache_root = os.path.join(a.recipe, ".cache") if a.recipe else a.cache_dir
    experts_dir = a.gguf or a.experts or a.config_dir
    if w.get("gguf") and not a.gguf:
        raise SystemExit(f"profile {prof['name']} serves from a GGUF: pass --gguf DIR")
    if w.get("draft") == "dir" and a.draft_dir and not os.path.exists(os.path.join(a.draft_dir, "kt_mtp_gguf.json")):
        raise SystemExit(f"draft dir without kt_mtp_gguf.json: {a.draft_dir}")
    os.makedirs(a.cache_dir, exist_ok=True)
    cuda_home = os.environ.get("CUDA_HOME")
    venv_root = os.path.dirname(os.path.abspath(a.venv)) if a.venv else ""
    if not cuda_home and a.recipe and os.path.exists(os.path.join(a.recipe, "build", "cuda-home", "bin", "nvcc")):
        cuda_home = os.path.join(a.recipe, "build", "cuda-home")  # the recipe's toolkit wheels
    if not cuda_home and venv_root and os.path.exists(os.path.join(venv_root, "build", "cuda-home", "bin", "nvcc")):
        cuda_home = os.path.join(venv_root, "build", "cuda-home")
    if not cuda_home:
        nvcc = shutil.which("nvcc")
        cuda_home = os.path.dirname(os.path.dirname(nvcc)) if nvcc else None
    if not cuda_home and os.path.exists("/usr/local/cuda/bin/nvcc"):
        cuda_home = "/usr/local/cuda"
    if not cuda_home:
        # the venv's toolkit wheels last, as the recipe's serve.sh: their nvcc and the cccl headers torch's JIT reads
        # are separate wheels, and a venv may hold two minors of them (nvcc 13.4 against cccl 13.3: the all-reduce's
        # JIT stops at "CUDA compiler and CUDA toolkit headers are incompatible")
        wheels = glob.glob(os.path.join(a.venv, "lib", "python3*", "site-packages", "nvidia", "cu13"))
        cuda_home = wheels[0] if wheels and os.path.exists(os.path.join(wheels[0], "bin", "nvcc")) else "/usr/local/cuda"

    # --- host, defaults for this TP, model, plan
    probe = lambda: json.loads(sh([sys.executable, os.path.join(HERE, "hostprobe.py"), "--json", "--mounts", experts_dir]))
    host = wait_for_exiting(probe, wait_for_leaving(probe))
    vis_uuids = {g["uuid"] for g in host["gpus"]}
    in_use = [u for u in host["gpu_in_use"] if not vis_uuids or u.get("gpu_uuid") in vis_uuids]
    if in_use:
        who = ", ".join(f"{u['name']}({u['pid']}, {u['used'] / (1 << 30):.1f} GiB)" for u in in_use)
        if not a.beside:
            raise SystemExit("GPUs in use: " + who + " (--beside starts next to a parked server)")
        print(f"! beside {who}: the plan takes what the cards have free now")
    gpus = sorted(host["gpus"], key=lambda g: g["numa_node"])
    tp = a.tp or int(sorted(prof["defaults"])[0])
    if str(tp) not in prof["defaults"]:
        raise SystemExit(f"profile {prof['name']} has no measured defaults for tp {tp} (has {list(prof['defaults'])})")
    if len(gpus) < tp:
        raise SystemExit(f"{len(gpus)} GPUs, tp {tp}")
    d = prof["defaults"][str(tp)]
    kv_dtype = a.kv_dtype or d["kv_dtype"]
    raw_mrr = str(a.max_running_requests).strip().lower()
    mrr_auto = raw_mrr == "auto"
    if mrr_auto:
        max_running_requests = 1
    else:
        try:
            max_running_requests = int(raw_mrr)
        except ValueError:
            raise SystemExit(f"--max-running-requests must be 'auto' or an integer >= 1 (got {a.max_running_requests!r})")
        if max_running_requests < 1:
            raise SystemExit("--max-running-requests is 1 or more")
    # the profile's state slots are one running request's; more running requests take as many times more
    mamba_slots = a.mamba_slots or d["mamba_slots"] * max(1, max_running_requests)
    pools = d["pools"]
    ranks = gpus[:tp]

    def _build_plan_cmd(ms: int):
        c = [sys.executable, os.path.join(HERE, "plan-launch.py"), a.config_dir, "--tp", str(tp),
             "--kv-dtype", kv_dtype, "--mamba-slots", str(ms), "--embed-host", str(w.get("embed_host", 0)),
             "--min-hot", str(prof.get("min_hot", 1)), "--free-min-gb",
             str(a.free_min_gb if a.free_min_gb is not None else d.get("free_min_gb", 1.0)), "--json"]
        if a.context:
            c += ["--context", str(a.context)]
        if a.host_reserve_gb is not None:
            c += ["--host-reserve-gb", str(a.host_reserve_gb)]
        if a.host_extra_gb:
            c += ["--host-extra-gb", str(a.host_extra_gb)]
        if prof.get("max_context"):
            c += ["--max-context", str(prof["max_context"])]
        if a.gguf:
            c += ["--gguf", a.gguf]
        elif a.experts and w.get("experts_from"):
            c += ["--experts-from", a.experts]
        _has_builtin_spec = any("--speculative-algorithm" in x for x in a.server_arg)
        if w.get("draft") == "none" or (not a.draft_dir and not _has_builtin_spec):
            c += ["--draft-bytes", "0"]
        elif _has_builtin_spec and not a.draft_dir:
            c += ["--draft-bytes", str(int(1.9 * 2**30 / tp))]
        elif w.get("draft_bytes_assumed"):
            c += ["--draft-bytes", str(int(w["draft_bytes_assumed"] * 2**30 / tp))]  # the draft dir's share per rank
        # the profile's measured constants when they are for this TP:
        # they only make the plan's printed arithmetic closer; nothing sized by it moves with them
        cal_tp = str((prof.get("constants") or {}).get("from", {}).get("tp") or (list(prof["defaults"])[0] if len(prof["defaults"]) == 1 else ""))
        if prof.get("constants") and cal_tp == str(tp):
            c += ["--constants", pf]
        # the launch's own command says where the per-layer token table is: read from a file it is not RAM
        words = [str(w) for w in prof.get("command", [])] + [w for x in a.server_arg for w in shlex.split(x)]
        if a.table_in_file or any(
            w == "--ple-offload-backend=file" or (w == "--ple-offload-backend" and words[k + 1:k + 2] == ["file"])
            for k, w in enumerate(words)):
            c += ["--table-in-file"]
        if a.beside:
            c += ["--beside"]
        if extra_env.get("YUZURI_PARK", os.environ.get("YUZURI_PARK")) == "1":
            c += ["--park"]
        return c

    names_off = {f["name"] for f in feat_off}
    host_kv_on = not (names_off & {"kv-vmm", "host-kv"})

    def _flag_on(key: str, default: str = "1") -> bool:
        val = extra_env.get(key, os.environ.get(key, str(prof.get("env", {}).get(key, default))))
        return str(val) == "1"

    offload_graphs_on = _flag_on("KT_MULTI_GRAPH_OFFLOAD", "1")
    offload_mamba_on = host_kv_on and _flag_on("KT_MAMBA_SLOT_OFFLOAD", "1")

    plan = json.loads(sh(_build_plan_cmd(mamba_slots)))
    if plan.get("stop"):
        raise SystemExit(plan["stop"])
    if mrr_auto:
        max_running_requests = auto_max_running_requests(
            plan, cap=4,
            host_kv=host_kv_on,
            offload_graphs=offload_graphs_on,
            offload_mamba=offload_mamba_on,
        )
        lin_1 = (plan.get("terms") or {}).get("linear_states") or 0
        print(f"  max_running_requests: {max_running_requests} (auto: host_kv={int(host_kv_on)}, "
              f"offload_graphs={int(offload_graphs_on)}, offload_mamba={int(offload_mamba_on)}, "
              f"left_for_hot {(plan.get('left_for_hot') or 0) / (1 << 30):.2f} GiB, "
              f"linear_states {lin_1 / (1 << 30):.2f} GiB/req, "
              f"card_context {plan.get('card_context')}/{plan.get('context')})")
        if max_running_requests > 1 and not a.mamba_slots and lin_1 > 0:
            mamba_slots = d["mamba_slots"] * max_running_requests
            if not offload_mamba_on:
                plan = json.loads(sh(_build_plan_cmd(mamba_slots)))
                if plan.get("stop"):
                    raise SystemExit(plan["stop"])
    context = context_length = plan["context"]
    mem_fraction = plan["mem_fraction"]
    if names_off & {"kv-vmm", "host-kv"}:
        # the pool at the context needs both: without them it is what the card holds, sized the way SGLang does
        context = context_length = plan["card_context"]
        if "kv-vmm" in names_off:
            # the pool is allocated whole, the way SGLang does it: the share is the plan's static budget of the card
            # (what a user of SGLang passes by hand), and what the pool leaves goes to fixed hot experts below
            mem_fraction = plan["card_fraction"]
    kv_lend = prof.get("env_by_tp", {}).get(str(tp), {}).get("KT_HOT_KV_LEND") == "1"
    # the KV hot lend (kv-vmm/kt_kv_hot_lend.py): the empty pool's pages hold KT_KV_HOT_EXTRA={lent} more
    # experts a layer outside prefill; it needs the plan's KV pool and at least one resident hot expert
    kv_hot = (
        "hot-lend" not in names_off
        and extra_env.get("KT_KV_HOT_LEND", prof.get("env", {}).get("KT_KV_HOT_LEND")) == "1"
    )
    key = f"tp{tp}-ctx{context}-mamba{mamba_slots}-{os.path.basename(experts_dir.rstrip('/'))}"
    if a.hot and prof.get("no_hot"):
        # an expert on the card with nothing to fill it answers wrong, quietly (GLM, 2026-11-17: NLL 1.07 -> 1.60)
        raise SystemExit(f"--hot {a.hot}: {prof['no_hot']}. This launch keeps every expert on the CPU; drop --hot.")
    if a.hot is not None:
        hot = a.hot
    else:
        hot = plan["hot_fixed_with_kv_lend"] if kv_lend else plan["hot_experts_per_layer"]
        prof_env = prof.get("env") or {}
        prof_cmd = prof.get("command") or []
        prof_method = prof_cmd[prof_cmd.index("--kt-method") + 1] if "--kt-method" in prof_cmd[:-1] else ""
        hot0_capable = (not prof_method) or (prof_method in ("BF16", "FP8", "MXFP4", "NVFP4", "LLAMAFILE"))
        if (not prof.get("no_hot") and kv_hot and hot0_capable
                and "kv-vmm" not in names_off and prof_env.get("KT_HOT_DYNAMIC", "0") != "1"):
            hot = 0
        else:
            hot = max(hot, prof.get("min_hot", 1))
        per_layer = plan.get("expert_slot_per_rank", 0) * plan.get("moe_layers", 0)
        if "kv-vmm" in names_off and per_layer:
            # no lend: the fixed count is what the card holds beside the pool at this context, as a user sizes it
            room = plan["left_for_hot"] + (plan["context"] - context) * plan["kv_bytes_per_token"]
            hot = max(hot, int(room // per_layer))
        elif not prof.get("no_hot") and not kv_hot and not kv_lend and per_layer:
            # KT_KV_HOT_LEND is off (e.g. non-gated MXFP4): fill card VRAM that host-KV does not hold
            kv_total = float(plan.get("terms", {}).get("kv_pool") or 0.0)
            if plan.get("card_context", context) < context and kv_total > 0:
                p12_so = os.path.join(HERE, "..", "python/yuzuri/tree/srt/layers/quantization/libyuzuri_p11b.so")
                p12_on = os.path.exists(p12_so) and os.environ.get("YUZURI_P12", "1") != "0"
                # Post-P12 runtime room (KV pool reserve after host-KV offloading)
                kv_reserve = min(kv_total, (0.5 if p12_on else 2.5) * (1 << 30))
                post_room = plan["left_for_hot"] + kv_total - kv_reserve
                # Pre-P12 create_weights() peak ceiling: dense weights are allocated in full BF16
                # before P12 folds them, plus NCCL/TMS creation headroom (~1.4 GiB beyond budget).
                terms = plan.get("terms") or {}
                fixed_pre = sum(
                    float(terms.get(k) or 0.0)
                    for k in ("dense+hc", "lm_head", "token_table", "draft", "cuda_context", "weights_fixed", "overhead")
                )
                vision_pre = float(plan.get("vision_bytes") or 0.0) / max(1, tp)
                pre_room = float(plan.get("budget") or 0.0) - fixed_pre - vision_pre - 0.50 * (1 << 30)
                room = min(post_room, pre_room) if p12_on else post_room
            else:
                room = plan["left_for_hot"]
            if room > 0:
                hot = max(hot, int(room // per_layer))
        if prof.get("no_hot"):
            hot = 0
    # the first window's chunk: small enough to fit any model, measured by the plan for the windows after it
    chunk = a.chunk or d.get("chunk") or 4096
    threads = a.threads or d.get("threads") or plan["threads"]
    # the plan adds a pool on every node the experts need beyond the ranks' own (plan-launch.py)
    pools = max(pools, len(plan.get("cpu_pools") or ()))
    # the lends, the KV loan and the plan come with the profile's environment (captured from the recipe's stack);
    # --no-plan keeps the lend alone. The plan's cost before this setup has measured its own: the profile's prior
    # (the recipe's V4.1 values when a profile has none: conservative on a model with a lighter row)
    # the plan (kt_prefill_plan.py): every request's chunk from the free memory, up to the cap; its cost a row is
    # measured from the first window this server runs, or taken from the profile when one
    # gives plan_cost_prior. A hybrid sliding-window pool is sized for the cap and lent outside prefill. --no-plan
    # keeps the lend alone at the launch chunk.
    vmm = os.path.join("srt", "layers", "moe", "kt_kv_vmm.py")
    plan_on = not a.no_plan and "kv-lend-plan" not in names_off and os.path.exists(os.path.join(PACKAGE_TREE if a.package else os.path.join(a.tree, "python", "sglang"), vmm))
    plan_env, plan_note = {}, None
    if plan_on:
        key += "-plan"
        # the ceiling is what these cards hold, measured by an earlier launch; the plan picks each chunk below it
        measured = measured_ceiling(a.cache_dir, key, context)
        cap = measured or FIRST_CEILING
        plan_env = {"KT_KV_VMM": "1", "KT_PREFILL_KV_LEND": "1", "KT_PREFILL_PLAN": "1",
                    "KT_PREFILL_PLAN_SAFE": str(chunk), "KT_PREFILL_PLAN_MARGIN_MB": "128",
                    "KT_PREFILL_LEND_MAX_CHUNK": str(cap)}
        if prof.get("plan_cost_prior"):
            plan_env["KT_PREFILL_PLAN_COST"] = prof["plan_cost_prior"]
        # a hybrid sliding-window pool (as SGLang's KV cache configurator finds it) holds the cap and is lent
        # outside prefill
        plan_env["KT_PREFILL_SWA_LEND"] = "auto"
        tree_srt = os.path.join(PACKAGE_TREE if a.package else os.path.join(a.tree, "python", "sglang"), "srt")
        # a launch plans from its own windows (kt_prefill_plan.LINE): no plan is carried from an earlier one
        carried = False
        # nothing to carry: the plan measures on prompts of the launch's own before the server reports ready
        # (the prefill_plan warmup), when the tree has it
        has_warmup = False
        for path in ([os.path.join(os.path.dirname(PACKAGE_TREE), "hooks", "warmup_prefill.py")] if a.package else []) + [
                os.path.join(tree_srt, "entrypoints", "warmup.py")]:
            try:
                with open(path) as fh:
                    has_warmup = has_warmup or '@warmup("prefill_plan")' in fh.read()
            except OSError:
                pass
        calibrate = not carried and not prof.get("plan_cost_prior") and not a.no_calibrate and has_warmup
        # a carried plan measures nothing at launch, and the first long prompt then pays the kernel loads and the
        # staging of a first window (V4.1 on two cards: the first 35,000-token prompt 21.7 s, the second 19.0 s)
        warm = bool(carried) and has_warmup and not a.no_calibrate
        plan_note = ((f"prefill plan: the first window from the forwards an earlier launch measured" if carried else
                      f"prefill plan: the first window at {chunk}, the cost measured from it"
                      + (", on the launch's own prompts before it reports ready" if calibrate else ""))
                     + (f" (the profile's prior {prof['plan_cost_prior']})" if prof.get("plan_cost_prior") else "")
                     + f", chunk ceiling {cap}"
                     + (" (what an earlier launch measured these cards hold)" if measured
                        else " (the first launch's; the next takes what this one measures)"))
        chunk = cap
    else:
        plan_note = f"prefill lend at chunk {chunk}, no plan"
        calibrate = False
        warm = False
    _forced_numa = None
    for _item in (a.env or []):
        if _item.startswith("KT_NUMA_NODES="):
            _raw = _item.split("=", 1)[1].strip()
            if _raw:
                _forced_numa = [int(x) for x in _raw.split(",") if x.strip()]
    if _forced_numa:
        pools = len(_forced_numa)
        _numa_arg = " ".join(str(_forced_numa[i % len(_forced_numa)]) for i in range(tp))
    else:
        _numa_arg = " ".join(str(g["numa_node"]) for g in ranks)
    vals = {"config_dir": a.config_dir, "experts_dir": experts_dir, "draft_dir": a.draft_dir or "", "port": a.port, "host": a.host, "tp": tp,
            "numa_nodes": _numa_arg, "context": context, "context_length": context_length,
            "mem_fraction": mem_fraction,
            "kv_cache_dtype": "fp8_e4m3" if kv_dtype == "fp8" else "bfloat16", "mamba_slots": mamba_slots, "hot": hot,
            "threads": threads, "pools": pools, "chunk": chunk, "cache_dir": a.cache_dir, "key": key,
            "hot_dynamic": "1" if hot else "0", "served_model_name": a.served_model_name or prof["name"],
            "placement": a.placement or "", "hot_seed": a.hot_seed or "", "draft_hot": a.draft_hot or "", "draft_gguf": "",
            "recipe": a.recipe or "", "kv_vmm_lib": kv_vmm_lib, "cache_root": cache_root, "lent": 0}
    if a.draft_dir and (w.get("draft") == "dir" or os.path.exists(os.path.join(a.draft_dir, "kt_mtp_gguf.json"))):
        with open(os.path.join(a.draft_dir, "kt_mtp_gguf.json")) as f:
            vals["draft_gguf"] = json.load(f)["gguf"]

    # --- environment and command from the profile
    env = dict(os.environ)
    env.update({"CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": ",".join(str(g["index"]) for g in ranks),  # indices: SGLang parses this as integers
                "CUDA_HOME": cuda_home,
                # kt-kernel's hwloc and the recipe's small libraries, as its serve.sh
                "LD_LIBRARY_PATH": os.pathsep.join(([os.path.join(a.recipe, "prebuilt", "lib")] if a.recipe else [])
                                                   + ([env["LD_LIBRARY_PATH"]] if env.get("LD_LIBRARY_PATH") else [])),
                "PATH": os.path.join(a.venv, "bin") + os.pathsep + os.path.join(cuda_home, "bin") + os.pathsep + env.get("PATH", ""),
                "PYTHONPATH": os.pathsep.join(([os.path.join(a.tree, "python")] if a.tree else [])
                                              + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else [])),
                "PYTHONUNBUFFERED": "1", "OMP_NUM_THREADS": str(threads),
                "YUZURI_PACKAGE": "1" if a.package else "0",
                # the runtime JITs (the LL all-reduce, kt's kernels) build under the recipe, as its serve.sh:
                # a build dir shared with another venv keeps a dead build's lock and every later launch waits
                "TORCH_EXTENSIONS_DIR": os.path.join(cache_root, "torch_extensions"),
                "SGLANG_CACHE_DIR": os.path.join(cache_root, "sglang"),
                # a multimodal model's image processor on the CPU: on the GPU the tokenizer process holds a CUDA
                # context of its own, outside every budget
                "SGLANG_MM_PROCESSOR_DEVICE": "cpu",
                # tier-1 25 and 24 for any model: the token embedding read from pinned host memory, the RoPE tables
                # mapped as the context grows
                "SGLANG_EMBED_ON_HOST": "1", "SGLANG_ROPE_LAZY": "1",
                # tier-1 06 for any multimodal model
                "SGLANG_MM_ON_DEMAND": "1"})
    # what every model runs with (auto_profile.COMMON_ENV), under the profile's own environment: a named profile
    # writes only what differs, and a switch added for all reaches every profile
    if HERE not in sys.path:
        sys.path.insert(0, HERE)
    import auto_profile as _ap

    env.update(dict(zip(_ap.COMMON_ENV.keys(), fill(_ap.COMMON_ENV.values(), vals))))
    # the experts' format, from the command's --kt-method: its own switches (auto_profile.FORMAT_ENV) for every
    # profile, a named one's own environment over them
    args = fill(prof["command"], vals)
    method = args[args.index("--kt-method") + 1] if "--kt-method" in args[:-1] else ""
    env.update(_ap.FORMAT_ENV.get(method, {}))
    env.update(dict(zip(prof["env"].keys(), fill(prof["env"].values(), vals))))
    env.update(plan_env)
    if not plan_on:
        for k in [k for k in env if k.startswith(("KT_PREFILL_KV_LEND", "KT_PREFILL_PLAN", "KT_PREFILL_SWA"))]:
            env.pop(k)
    e_tp = prof.get("env_by_tp", {}).get(str(tp), {})
    env.update(dict(zip(e_tp.keys(), fill(e_tp.values(), vals))))
    for cond, block in (("draft_dir", "env_with_draft"), ("draft_hot", "env_with_draft_hot"), ("hot_seed", "env_with_hot_seed")):
        if getattr(a, cond) and block in prof:
            env.update(dict(zip(prof[block].keys(), fill(prof[block].values(), vals))))
    if not env.get("KT_MTP_GGUF", "x"):
        env.pop("KT_MTP_GGUF")  # a draft directory with its own safetensors
    # NVFP4 experts keep the checkpoint's one-byte e4m3 scale codes in kt-kernel's arenas when the installed
    # extension reads them (GeneralMOEConfig.scale_codes; the streamers and the hot lend then read the codes too),
    # else the scales folded to bf16: read from the venv, not set by a profile
    codes_note = None
    if method == "NVFP4":
        probe = subprocess.run(
            [py, "-c", "from kt_kernel.utils.amx import MOEConfig; print(hasattr(MOEConfig, 'scale_codes'))"],
            capture_output=True, text=True,
            env={**env, "CUDA_VISIBLE_DEVICES": "", "YUZURI_PACKAGE": "0"})
        takes = probe.stdout.strip().endswith("True")
        env["KT_SCALE_ARENA_CODES"] = "1" if takes else "0"
        if takes:
            # the arenas hold the codes already: KT_MXFP4_SCALE_CODES would build them again from fp32 scales the
            # arenas do not hold (a segmentation fault at the first CPU forward)
            env["KT_MXFP4_SCALE_CODES"] = "0"
        codes_note = ("NVFP4: kt-kernel keeps the checkpoint's e4m3 scale bytes; GPU experts and streamed groups on "
                      "cuTile from them" if takes else
                      "NVFP4: this kt-kernel reads no e4m3 scale codes, so the CPU experts' block scales are folded "
                      "to bf16; the GPU stays FP4 (streamed groups on CUTLASS with the checkpoint's scale bytes, the "
                      "hot lend's cuTile slots with the bytes recovered from the folded scales)")
    # opt-in features explicitly enabled via --features, before feat_off and --env overrides
    feat_by_name = {f["name"]: f for f in feature_table()["features"]}
    opt_in_on = [n for n in feat_on if feat_by_name[n].get("opt_in")]
    for n in opt_in_on:
        env.update(feat_by_name[n].get("on", {}))
    # a feature off: its switches at their off values, over the profile's and the plan's, under --env
    for f in feat_off:
        env.update(f["off"])
    if feat_off:  # the workers' report names them: a hook stays attached while its switch is at the off value
        env["YUZURI_FEATURES_OFF"] = ",".join(f["name"] for f in feat_off)
    hooks_off = [h for f in feat_off for h in f.get("hooks_off", [])]
    if hooks_off:
        env["YUZURI_HOOKS_OFF"] = ",".join(hooks_off)
    env.update(extra_env)
    env = {k: v for k, v in env.items() if v != ""}
    # the experts do not fit in the RAM this server may use (plan-launch.py): kt-kernel keeps a cache of them and
    # reads the rest from the checkpoint as they are routed. What can do that is the experts' format's
    cache_gib = int(plan.get("expert_cache_bytes", 0) // 2**30)
    if plan.get("expert_cache_bytes"):
        if "expert-cache" in names_off:
            raise SystemExit("the experts do not fit in this server's RAM and expert-cache is off: nothing to serve them from")
        if cache_gib < 1:
            raise SystemExit(f"the experts do not fit in this server's RAM ({plan['ram_usable'] / 2**30:.0f} GiB) and "
                             "nothing is left for a cache of them after the server's own share")
        if method == "MXFP4":
            if tp != 1:
                raise SystemExit("the MXFP4 expert cache serves one GPU: --tp 1 (CUDA_VISIBLE_DEVICES picks the card)")
            explicit_mxc = "KT_MXFP4_EXPERT_CACHE_GIB" in env
            env.setdefault("KT_MXFP4_EXPERT_CACHE_GIB", str(cache_gib))
            if not explicit_mxc and plan.get("expert_cache_post_load_bytes"):
                env.setdefault("KT_EXPERT_CACHE_POST_LOAD_BYTES", str(int(plan["expert_cache_post_load_bytes"])))
                env.setdefault("KT_EXPERT_CACHE_LIVE_SIZE", "1")
        elif method == "LLAMAFILE":
            explicit_ggc = "KT_GGUF_EXPERT_CACHE_GIB" in env
            env.setdefault("KT_GGUF_EXPERT_CACHE_GIB", str(cache_gib))
            if not explicit_ggc and plan.get("expert_cache_post_load_bytes"):
                env.setdefault("KT_EXPERT_CACHE_POST_LOAD_BYTES", str(int(plan["expert_cache_post_load_bytes"])))
                env.setdefault("KT_EXPERT_CACHE_LIVE_SIZE", "1")
            env["KT_GGUF_STREAM_SOURCE"] = "nvme"
            if plan.get("expert_cache_iq1m_copy"):
                env.setdefault("KT_GGUF_CACHE_IQ1M_T", "1")
            elif plan.get("expert_cache_hot_repack_frac", 0.0) < 0.0:
                env.setdefault("KT_GGUF_CACHE_IQ1M_T", "0")
                env.setdefault("KT_GGUF_CACHE_HOT_REPACK", "auto")
        else:
            raise SystemExit(f"the experts do not fit in this server's RAM ({plan['ram_usable'] / 2**30:.0f} GiB) and "
                             f"kt-kernel has no expert cache for {method}: more RAM, more NUMA nodes, or an MXFP4 or GGUF checkpoint")
        pools = vals["pools"] = 1
    else:
        if plan.get("gguf_nvme_prefill"):
            env["KT_GGUF_STREAM_SOURCE"] = "nvme"
            env["KT_GGUF_ZEROCOPY"] = "0"
            if plan.get("gguf_page_cache_fits"):
                # 1-copy RAM fits on the serving node(s) with enough headroom left for the OS page
                # cache to hold the GGUF shards without cgroup/node reclaim thrashing.
                env.setdefault("KT_GGUF_STREAM_DIRECT", "0")
        if plan.get("gguf_iq1m_repack"):
            env.setdefault("KT_IQ_REPACK", "1")
        if plan.get("gguf_iq1_repack_extra_bytes") is not None:
            env.setdefault("KT_IQ_REPACK_EXTRA_BYTES", str(int(plan["gguf_iq1_repack_extra_bytes"] // max(1, tp))))
    io_note = io_threads(env, experts_dir, a.cache_dir, [g["numa_node"] for g in ranks],
                         plan.get("expert_slot_per_rank", 0))
    cmd = [py]
    for arg in fill(prof["command"], vals):
        cmd += arg.split(" ") if arg == vals["numa_nodes"] else [arg]  # "--numa-node 0 1": one placeholder, two values
    if a.placement and "command_with_placement" in prof:
        cmd += fill(prof["command_with_placement"], vals)
    if a.draft_dir and "command_with_draft" in prof:
        cmd += fill(prof["command_with_draft"], vals)
    if plan.get("auto_ple_file") and not any(
        w == "--ple-offload-backend" or w.startswith("--ple-offload-backend=")
        for w in cmd + [w for x in a.server_arg for w in shlex.split(x)]
    ):
        env.setdefault("KT_PLE_NVME_DIRECT", "1")
    if warm and "--warmups" not in cmd:
        # two fresh prompts before ready: one of the plan's first chunk, and one of three chunks and eight rows (a row
        # count 16 does not divide selects other kernel variants than one it divides, and a longer one other tiles).
        # SGLANG_WARMUP_PREFILL_LENGTHS given by hand stands, and given empty there is no warmup
        given = "SGLANG_WARMUP_PREFILL_LENGTHS" in os.environ or any(
            kv.startswith("SGLANG_WARMUP_PREFILL_LENGTHS=") for kv in a.env)
        first = int(env.get("KT_PREFILL_PLAN_SAFE", "0") or 0)
        if not given and first > 0:
            env["SGLANG_WARMUP_PREFILL_LENGTHS"] = f"{first},{3 * first + 8}"
        if env.get("SGLANG_WARMUP_PREFILL_LENGTHS"):
            cmd += ["--warmups", "prefill_lengths"]
    if calibrate:
        if "--warmups" in cmd:
            cmd[cmd.index("--warmups") + 1] += ",prefill_plan"
        else:
            cmd += ["--warmups", "prefill_plan"]
    if mem_fraction is None and "--mem-fraction-static" in cmd:
        i = cmd.index("--mem-fraction-static")
        del cmd[i:i + 2]
    if max_running_requests < 1:
        raise SystemExit("--max-running-requests is 1 or more")
    if "--max-running-requests" in cmd:
        cmd[cmd.index("--max-running-requests") + 1] = str(max_running_requests)
    else:
        cmd += ["--max-running-requests", str(max_running_requests)]
    if max_running_requests > 1 and not any("--cuda-graph-bs-decode" in x for x in cmd + a.server_arg):
        # a decode graph for every number of running requests: SGLang captures a few sizes and pads a batch up
        # to the next one, and the CPU computes the padding rows' experts too (three requests cost what four do)
        cmd += ["--cuda-graph-bs-decode"] + [str(n) for n in range(1, max_running_requests + 1)]
    for more in a.server_arg:
        cmd += shlex.split(more)
    if a.wrap:
        cmd = shlex.split(a.wrap) + cmd
    # a model with linear-attention state keeps the plan's requests' worth of state slots, as SGLang counts a
    # request's, not the share of the budget SGLang gives them otherwise (GLM-5.3: 44 slots,
    # 3 GB a card)
    if ("--max-mamba-cache-size" not in cmd and "KT_MAMBA_REQUESTS" not in env
            and (plan.get("terms") or {}).get("linear_states", 0) > 0):
        env["KT_MAMBA_REQUESTS"] = str(mamba_slots)

    run = os.path.join(
        a.log_dir,
        f"{datetime.datetime.now().strftime('%Y%m%d-%H%M%S-%f')}-{os.getpid()}",
    )
    os.makedirs(run, exist_ok=True)
    env["YUZURI_RUN_DIR"] = run  # each worker writes hooks-<pid>.json there: what every hook became
    # kt-kernel's CPU pools on the plan's nodes: without this it numbers them 0, 1, ..., so a one-card launch on
    # another node's card ran its experts on node 0 (two servers, one a card, shared node 0's cores: 1.3 tok/s each)
    _nodes = [q["node"] for q in plan["cpu_pools"]][: vals["pools"]]
    if len(_nodes) == vals["pools"] and "KT_NUMA_NODES" not in env:
        env["KT_NUMA_NODES"] = ",".join(str(n) for n in _nodes)
    # a rank that serves CPU pools on nodes other than its card's: the host tensors it owns (a pinned embedding
    # table) go over the pools' nodes in turn. On the card's node alone a 95 GiB table left that node's half of the
    # expert arenas, which kt-kernel binds there, without 2 MiB blocks, and the load stopped in compaction
    if "KT_HOST_TENSOR_NODES" not in env and set(_nodes) - set(plan.get("gpu_nodes") or _nodes):
        env["KT_HOST_TENSOR_NODES"] = ",".join(str(n) for n in sorted(set(_nodes)))
    # what the plan counted for each node (a pool's part of the arenas, a rank's own, the token table): the rank
    # prints what the node holds after the load beside it
    if plan.get("node_need"):
        env["KT_PLAN_NODE_NEED"] = ",".join(f"{n}:{v}" for n, v in plan["node_need"].items())
    check_launch_env(os.environ, extra_env, env)
    manifest = {"profile": prof["name"], "command": redact_cmd(cmd), "features": feat_on,
                "env": redact_env(env),
                "plan": plan, "host": {k: host[k] for k in ("hostname", "kernel", "driver", "cuda_toolkit")}, "packages": {}}
    for n in ("torch", "flashinfer-python", "triton", "kt-kernel", "sglang"):
        try:
            manifest["packages"][n] = md.version(n)
        except md.PackageNotFoundError:
            manifest["packages"][n] = None
    with open(os.path.join(run, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=1)
    pool_nodes = [q["node"] for q in plan["cpu_pools"]]
    lent_note = (f", lent ~{plan['lent_from_empty_pool']}" if kv_lend else
                 f", up to {vals['lent']} more on the empty pool" if vals["lent"] else "")
    print(f"{prof['name']} tp {tp}: hot {hot} per layer (plan {plan['hot_experts_per_layer']}{lent_note}), "
          f"chunk {chunk}, threads {threads} on nodes {pool_nodes}, context {context}"
          + (f" of the model's {plan['model_context']}" if context != plan["model_context"] else "")
          + f" (pool = context), KV {kv_dtype}, static "
          + (f"{mem_fraction} of the card" if mem_fraction is not None else "share of the card left to SGLang"))
    for n in plan["notes"] + ([plan_note] if plan_note else []):
        print("! " + n)
    if opt_in_on:
        print(f"features opt-in: {', '.join(opt_in_on)}")
    if feat_off:
        print(f"features off: {', '.join(f['name'] for f in feat_off)}")
    if codes_note:
        print("! " + codes_note)
    if io_note:
        print("! " + io_note)
    print("log directory:", run)
    if a.dry_run:
        print(" ".join(redact_cmd(cmd)))
        return 0
    log = open(os.path.join(run, "server.log"), "ab")
    proc = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT)
    with open(os.path.join(run, "server.pid"), "w") as f:
        f.write(str(proc.pid))
    if a.background:
        print(f"started pid {proc.pid}")
        print(f"tail the log for 'max_total_num_tokens=': the pool the server sized against context {context}")
        return 0
    import signal as _signal

    def _forward_term(_signum, _frame):
        if proc.poll() is None:
            proc.terminate()

    prev_sigterm = _signal.signal(_signal.SIGTERM, _forward_term)
    try:
        while proc.poll() is None:
            time.sleep(2)
    except KeyboardInterrupt:
        if proc.poll() is None:
            proc.terminate()
    finally:
        _signal.signal(_signal.SIGTERM, prev_sigterm)
        if proc.poll() is None:
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
        log.close()
    return proc.returncode or 0


if __name__ == "__main__":
    sys.exit(main())

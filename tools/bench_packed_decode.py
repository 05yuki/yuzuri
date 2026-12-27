"""Compare a sequence of real BF16 projections in CUDA graphs, independent of MoE routing.

Pass --reference pointing at a built python/yuzuri directory, a checkpoint
directory and shell-quoted key patterns. Use --profile under ncu with
--profile-from-start off --graph-profiling graph to measure one replay per build.
"""
import argparse
from fnmatch import fnmatchcase
import importlib.util
import json
from pathlib import Path
from statistics import median

import torch
from safetensors import safe_open

from yuzuri.tree.srt.layers.quantization import p12_runtime


def capture(runtime, weights):
    def forward():
        return [runtime.linear_forward(*planes, *shape, x) for planes, shape, x in weights]

    forward()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        outputs = forward()
    graph.replay()
    return graph, outputs


def measure(graph, repeats):
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    start.record()
    for _ in range(repeats):
        graph.replay()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) * 1000 / repeats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--rounds", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("patterns", nargs="+")
    args = parser.parse_args()
    if args.rounds < 2 or args.repeats < 1:
        parser.error("need at least two rounds and one replay")
    spec = importlib.util.spec_from_file_location(
        "reference_runtime", args.reference / "tree/srt/layers/quantization/p12_runtime.py")
    ref = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ref)
    builds = (ref, p12_runtime)
    index = json.loads((args.checkpoint / "model.safetensors.index.json").read_text())["weight_map"]
    keys = {}
    for pattern in args.patterns:
        matches = [k for k in index if fnmatchcase(k, pattern)]
        if not matches:
            parser.error(f"no match for {pattern}")
        keys.update(dict.fromkeys(matches))
    torch.manual_seed(1)
    batches = [[], []]
    sizes = [0, 0]
    for key in keys:
        with safe_open(str(args.checkpoint / index[key]), framework="pt", device="cuda:0") as f:
            w = f.get_tensor(key)
        if w.ndim != 2 or w.dtype != torch.bfloat16:
            parser.error(f"{key} is not a BF16 matrix")
        x = torch.randn(1, w.shape[1], dtype=w.dtype, device=w.device)
        for j, runtime in enumerate(builds):
            planes = runtime.pack_linear_bf16_gpu(w)[:6]
            sizes[j] += sum(t.nbytes for t in planes[:5])
            batches[j].append((planes, w.shape, x))
        del w
    print(f"{len(keys)} matrices, reference and candidate packed bytes {sizes}", flush=True)
    if min(sizes) <= torch.cuda.get_device_properties(0).L2_cache_size:
        parser.error("select enough projections to exceed the device L2 cache")
    graphs, outputs = zip(*(capture(*pair) for pair in zip(builds, batches)))
    for key, a, b in zip(keys, *outputs):
        torch.testing.assert_close(a.float(), b.float(), atol=0.002, rtol=0.01, msg=key)
    if args.profile:
        torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStart()
        for graph in graphs:
            graph.replay()
            torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStop()
        return
    times = [[], []]
    for i in range(args.rounds):
        for j in (i % 2, 1 - i % 2):
            times[j].append(measure(graphs[j], args.repeats))
    old, new = map(median, times)
    print(f"median us {old:.2f} -> {new:.2f}, speedup {old / new:.4f}x")
    if sizes[1] < sizes[0] and new >= old:
        raise SystemExit("smaller packed weights without faster decode")


if __name__ == "__main__":
    main()

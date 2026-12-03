#!/usr/bin/env python3
"""Rotating N-way benchmark harness for FlashTopK across CUDA Graph, Full-Prefill,
and All-Layer suites with SHA-256 bit-exactness verification.

Suites supported:
  graph_fp8    : 16 FP8 shapes with CUDA Graph replay (3 warmup + 10 timed)
  graph_bf16   : 16 BF16 shapes with CUDA Graph replay (3 warmup + 10 timed)
  full_fp8     : 30 FP8 full-prefill calls (128K-1M x {glm51, init, rand}, 1 warmup + 3 timed)
  full_bf16    : 30 BF16 full-prefill calls (128K-1M x {glm51, init, rand}, 1 warmup + 3 timed)
  stage2_fp8   : 126 FP8 calls across 21 GLM-5.1 layers (L0..L77) x 6 lengths (128K-1M, rows=32K)
  stage2_bf16  : 126 BF16 calls across 21 GLM-5.1 layers (L0..L77) x 6 lengths (128K-1M, rows=32K)
  init_fp8     : 60 FP8 calls across 10 untrained Init layers (L0..L72) x 6 lengths (128K-1M, rows=32K)
  init_bf16    : 60 BF16 calls across 10 untrained Init layers (L0..L72) x 6 lengths (128K-1M, rows=32K)

Example:
  python benchmarks/full_suite/run_suite.py \\
    --data-root /path/to/inputs \\
    --out-dir benchmarks/full_suite/results/my_run \\
    --variant main=/path/to/flashtopk_main \\
    --variant prev=/path/to/flashtopk_prev \\
    --variant latest=/path/to/flashtopk_latest \\
    --suites graph_fp8 graph_bf16 full_fp8 full_bf16 stage2_fp8 stage2_bf16 init_fp8 init_bf16
"""

import argparse
import gc
import glob
import hashlib
import json
import os
import re
import statistics
import subprocess
import sys
from pathlib import Path

SLICE = 65536
MARKER = "__FLASHTOPK_SUITE__:"

ALL_SUITES = [
    "graph_fp8",
    "graph_bf16",
    "full_fp8",
    "full_bf16",
    "stage2_fp8",
    "stage2_bf16",
    "init_fp8",
    "init_bf16",
]

GRAPH_SPECS = [
    ("synth_8k_4k",     "synthetic:{dt}:8K:4K:0"),
    ("glm24_32k_4k",    "{D}/glm51_1m/call24.pt:32K:4K"),
    ("glm48_32k_4k",    "{D}/glm51_1m/call48.pt:32K:4K"),
    ("glm24_128k_4k",   "{D}/glm51_1m/call24.pt:128K:4K"),
    ("glm24_256k_8k",   "{D}/glm51_1m/call24.pt:256K:8K"),
    ("glm24_512k_4k",   "{D}/glm51_1m/call24.pt:512K:4K"),
    ("glm24_1m_4k",     "{D}/glm51_1m/call24.pt:1M:4K"),
    ("glm24_1m_16k",    "{D}/glm51_1m/call24.pt:1M:16K"),
    ("glm24_1m_f64k",   "{D}/glm51_1m/call24.pt:1M:64K:0"),
    ("glm24_1m_l64k",   "{D}/glm51_1m/call24.pt:1M:64K"),
    ("glm24_256k_16",   "{D}/glm51_256k/call24.pt:256K:16"),
    ("glm24_256k_64",   "{D}/glm51_256k/call24.pt:256K:64"),
    ("glm24_256k_256",  "{D}/glm51_256k/call24.pt:256K:256"),
    ("glm24_256k_3276", "{D}/glm51_256k/call24.pt:256K:3276"),
    ("init_1m_4k",      "{D}/init_1m/call24.pt:1M:4K"),
    ("rand_1m_4k",      "{D}/rand_1m/call0.pt:1M:4K"),
]

LENGTHS = ["128k", "192k", "256k", "512k", "768k", "1m"]
FULL_SETS = [("glm", "glm51"), ("init", "init"), ("random", "rand")]

STAGE2_DIRS = [
    ("128k", "glm51_128k"),
    ("192k", "glm51_256k_first192k"),
    ("256k", "glm51_256k"),
    ("512k", "glm51_512k"),
    ("768k", "glm51_1m_first768k"),
    ("1m",   "glm51_1m"),
]

INIT_DIRS = [
    ("128k", "init_128k"),
    ("192k", "init_192k"),
    ("256k", "init_256k"),
    ("512k", "init_512k"),
    ("768k", "init_768k"),
    ("1m",   "init_1m"),
]


def parse_count(text: str) -> int:
    scale = {"K": 1 << 10, "M": 1 << 20}.get(text[-1:].upper(), 1)
    return int(text[:-1] if scale > 1 else text) * scale


def layer_num(path: str) -> int:
    m = re.search(r"call(\d+)", os.path.basename(path))
    return int(m.group(1)) if m else -1


def load_ops(spec: str) -> dict:
    import torch

    if spec.startswith("synthetic:"):
        _, dt_s, keys, rows, *rest = spec.split(":")
        nk, rows = parse_count(keys), parse_count(rows)
        seed = int(rest[0]) if rest else 0
        g = torch.Generator(device="cuda").manual_seed(seed)
        dt = torch.bfloat16 if dt_s == "bf16" else torch.float8_e4m3fn
        q = torch.randn(rows, 32, 128, generator=g, device="cuda").to(dt)
        kv = torch.randn(nk, 128, generator=g, device="cuda").to(dt)
        scales = None if dt_s == "bf16" else (torch.rand(nk, generator=g, device="cuda") * 0.02 + 0.01)
        w = torch.randn(rows, 32, generator=g, device="cuda") * 0.1
        ke = torch.arange(nk - rows + 1, nk + 1, device="cuda").clamp(min=1).int()
        ks = torch.zeros(rows, dtype=torch.int32, device="cuda")
        return dict(q=q.contiguous(), kv=kv.contiguous(), kv_scales=scales, weights=w.contiguous(), ks=ks, ke=ke)

    keys = rows = offset = None
    if ".pt:" in spec:
        path, tail = spec.split(".pt:", 1)
        path += ".pt"
        parts = [parse_count(x) if x else None for x in tail.split(":")]
        keys = parts[0] if len(parts) > 0 else None
        rows = parts[1] if len(parts) > 1 else None
        offset = parts[2] if len(parts) > 2 else None
    else:
        path = spec

    d = torch.load(path, map_location="cpu", weights_only=False)
    if "q_fp8" in d:
        ops = dict(
            q=d["q_fp8"],
            kv=d["kv_fp8"],
            kv_scales=d["kv_scales"].reshape(-1).float(),
            weights=d["w_eff"].float(),
        )
    else:
        ops = dict(q=d["q"], kv=d["kv"], kv_scales=None, weights=d["weights"].float())
    ops.update(ks=d["starts"].int(), ke=d["ends"].int())

    total_nk, total_rows = ops["kv"].shape[0], ops["q"].shape[0]
    nk = min(total_nk, keys) if keys is not None else total_nk
    if nk < total_nk:
        ops["kv"] = ops["kv"][:nk]
        if ops["kv_scales"] is not None:
            ops["kv_scales"] = ops["kv_scales"][:nk]
    if offset is not None:
        r0 = min(offset, total_rows)
        r1 = min(r0 + (rows if rows is not None else total_rows), total_rows)
    elif rows is not None:
        r1 = min(nk, total_rows)
        r0 = max(0, r1 - rows)
    else:
        r0, r1 = 0, total_rows
    if r0 > 0 or r1 < total_rows:
        for k in ("q", "weights", "ks", "ke"):
            ops[k] = ops[k][r0:r1]
        ops["ke"] = ops["ke"].clamp(max=nk)
        ops["ks"] = ops["ks"].clamp(max=ops["ke"])
    return {k: (None if v is None else v.contiguous().cuda()) for k, v in ops.items()}


def digest_idx(indices) -> str:
    h = hashlib.sha256()
    for a in range(0, indices.shape[0], SLICE):
        h.update(indices[a:a + SLICE].sort(dim=-1)[0].int().contiguous().cpu().numpy().tobytes())
    return h.hexdigest()


def run_worker(repo: str, cfg: dict):
    import torch

    sys.path.insert(0, repo)
    import flashtopk

    is_graph = cfg["is_graph"]
    reuse_selector = cfg["reuse_selector"]
    dt_name = cfg["dt_name"]
    topk = cfg["topk"]
    warmup = cfg["warmup"]
    iters = cfg["iters"]
    graph_warmup = cfg["graph_warmup"]
    graph_iters = cfg["graph_iters"]

    sel_cached = None
    out_cached = None
    if reuse_selector:
        dtype = torch.float8_e4m3fn if dt_name == "fp8" else torch.bfloat16
        sel_cached = flashtopk.Selector(topk, dtype=dtype, pruning="adaptive", return_scores=False).plan(
            32768, 1048576, warmup=False
        )
        out_cached = torch.empty(32768, topk, dtype=torch.int32, device="cuda")

    for line in sys.stdin:
        s = line.strip()
        if not s:
            continue
        spec = json.loads(s)
        ops = sel = out = g = None
        try:
            ops = load_ops(spec)
            rows, nk = ops["q"].shape[0], ops["kv"].shape[0]
            call = (ops["q"], ops["kv"], ops["weights"], ops["ks"], ops["ke"], ops["kv_scales"])

            if reuse_selector:
                sel = sel_cached
                if rows > out_cached.shape[0]:
                    out_cached = torch.empty(rows, topk, dtype=torch.int32, device="cuda")
                out = out_cached[:rows]
            else:
                sel = flashtopk.Selector(topk, dtype=ops["q"].dtype, pruning="adaptive", return_scores=False).plan(
                    rows, nk, warmup=False
                )
                out = torch.empty(rows, topk, dtype=torch.int32, device="cuda")

            if is_graph:
                for _ in range(max(warmup, 2)):
                    sel.run(*call, out=out)
                torch.cuda.synchronize()
                et = []
                for _ in range(iters):
                    e0 = torch.cuda.Event(enable_timing=True)
                    e1 = torch.cuda.Event(enable_timing=True)
                    e0.record(); sel.run(*call, out=out); e1.record(); e1.synchronize()
                    et.append(e0.elapsed_time(e1))
                ed = digest_idx(out)
                info = sel.last_info
                pcols = getattr(info, "prune_cols", 16 if info.pruned else 0)
                mode = f"{pcols}col" if pcols else "scan"

                out.zero_()
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    sel.run(*call, out=out)
                for _ in range(graph_warmup):
                    g.replay()
                torch.cuda.synchronize()
                gd = digest_idx(out)
                gt = []
                for _ in range(graph_iters):
                    e0 = torch.cuda.Event(enable_timing=True)
                    e1 = torch.cuda.Event(enable_timing=True)
                    e0.record(); g.replay(); e1.record(); e1.synchronize()
                    gt.append(e0.elapsed_time(e1))
                rec = dict(
                    rows=rows, nk=nk,
                    graph_ms=round(statistics.median(gt), 4),
                    eager_ms=round(statistics.median(et), 4),
                    digest=gd,
                    graph_same=(gd == ed),
                    mode=mode,
                )
            else:
                for _ in range(warmup):
                    sel.run(*call, out=out)
                torch.cuda.synchronize()
                ts = []
                for _ in range(iters):
                    e0 = torch.cuda.Event(enable_timing=True)
                    e1 = torch.cuda.Event(enable_timing=True)
                    e0.record(); sel.run(*call, out=out); e1.record(); e1.synchronize()
                    ts.append(e0.elapsed_time(e1))
                info = sel.last_info
                pcols = getattr(info, "prune_cols", 16 if info.pruned else 0)
                rec = dict(
                    rows=rows, nk=nk,
                    median_ms=round(statistics.median(ts), 4),
                    digest=digest_idx(out),
                    mode=f"{pcols}col" if pcols else "scan",
                    bad_rows=int(info.bad_rows),
                )
        except Exception as exc:
            rec = dict(error=f"{type(exc).__name__}: {exc}"[:500])
        finally:
            del g, ops
            if not reuse_selector:
                del sel, out
                gc.collect()
                torch.cuda.empty_cache()
        sys.stdout.write(MARKER + json.dumps(rec) + "\n")
        sys.stdout.flush()


def spawn_worker(repo: str, cfg: dict) -> subprocess.Popen:
    return subprocess.Popen(
        [sys.executable, os.path.abspath(__file__), "--worker", repo, json.dumps(cfg)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
        bufsize=1,
    )


def ask_worker(proc: subprocess.Popen, spec: str) -> dict:
    proc.stdin.write(json.dumps(spec) + "\n")
    proc.stdin.flush()
    for line in proc.stdout:
        if line.startswith(MARKER):
            return json.loads(line[len(MARKER):])
        sys.stderr.write(line)
    raise RuntimeError(f"worker exited unexpectedly with rc={proc.poll()}")


def build_jobs(suite: str, data_root: str) -> list:
    dt = "fp8" if suite.endswith("fp8") else "bf16"
    if suite.startswith("graph_"):
        d = f"{data_root}/full_{dt}"
        return [
            dict(name=name, spec=tmpl.format(dt=dt, D=d), rel_spec=tmpl.format(dt=dt, D=f"full_{dt}"),
                 subset=None, length=None, layer=None)
            for name, tmpl in GRAPH_SPECS
        ]
    if suite.startswith("full_"):
        d = f"{data_root}/full_{dt}"
        jobs = []
        for subset, prefix in FULL_SETS:
            for L in LENGTHS:
                for p in sorted(glob.glob(f"{d}/{prefix}_{L}/call*.pt")):
                    rel = os.path.relpath(p, data_root)
                    tag = os.path.basename(os.path.dirname(p)) + "/" + os.path.basename(p)
                    jobs.append(dict(name=tag, spec=p, rel_spec=rel, subset=subset, length=L, layer=layer_num(p)))
        return jobs

    dirs = STAGE2_DIRS if suite.startswith("stage2_") else INIT_DIRS
    subset = "glm51" if suite.startswith("stage2_") else "init"
    jobs = []
    for L, dname in dirs:
        files = sorted(glob.glob(f"{data_root}/{suite}/{dname}/final.call*.pt"), key=layer_num)
        for p in files:
            lay = layer_num(p)
            rel = os.path.relpath(p, data_root)
            jobs.append(dict(name=f"{subset}_{L}/L{lay}", spec=p, rel_spec=rel, subset=subset, length=L, layer=lay))
    return jobs


def run_suite(suite: str, data_root: str, variants: list, out_dir: Path, args):
    is_graph = suite.startswith("graph_")
    reuse_selector = suite.startswith(("stage2_", "init_"))
    dt_name = "fp8" if suite.endswith("fp8") else "bf16"
    jobs = build_jobs(suite, data_root)
    if not jobs:
        print(f"[SKIP] {suite}: no input files found under {data_root}", flush=True)
        return

    cfg = dict(
        is_graph=is_graph,
        reuse_selector=reuse_selector,
        dt_name=dt_name,
        topk=args.topk,
        warmup=args.warmup,
        iters=args.iters,
        graph_warmup=args.graph_warmup,
        graph_iters=args.graph_iters,
    )
    print(f"=== SUITE {suite}: {len(jobs)} jobs x {len(variants)} variants ===", flush=True)
    procs = {label: spawn_worker(repo, cfg) for label, repo in variants}
    labels = [label for label, _ in variants]
    base_label = labels[0]
    k_ms = "graph_ms" if is_graph else "median_ms"
    results = []

    try:
        for i, job in enumerate(jobs):
            rot = labels[i % len(labels):] + labels[:i % len(labels)]
            out = {}
            for label in rot:
                out[label] = ask_worker(procs[label], job["spec"])

            rec = dict(name=job["name"], suite=suite, spec=job["rel_spec"], subset=job["subset"], length=job["length"])
            if job["layer"] is not None:
                rec["layer"] = job["layer"]
            rec.update(out)
            results.append(rec)

            base_ms = out[base_label][k_ms]
            digests = {out[l]["digest"] for l in labels}
            exact = len(digests) == 1
            if is_graph:
                exact = exact and all(out[l]["graph_same"] for l in labels)
            parts = [f"{base_label}={base_ms:7.3f}"]
            for l in labels[1:]:
                ms = out[l][k_ms]
                parts.append(f"{l}={ms:7.3f} ({base_ms/ms:.3f}x)")
            modes = "->".join(out[l]["mode"] for l in labels)
            print(f"[{i+1:3d}/{len(jobs)}] {suite:11s} {job['name']:24s} "
                  + " ".join(parts) + f" | {modes} | {'EXACT' if exact else 'MISMATCH'}", flush=True)
    finally:
        for p in procs.values():
            p.stdin.close()
            p.wait(timeout=30)

    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{suite}.json"
    with open(out_path, "w") as fh:
        json.dump(results, fh, indent=2)
    print(f"SAVED {out_path}", flush=True)


def main():
    if len(sys.argv) >= 2 and sys.argv[1] == "--worker":
        run_worker(sys.argv[2], json.loads(sys.argv[3]))
        return

    parser = argparse.ArgumentParser(description="Rotating N-way FlashTopK full benchmark suite.")
    parser.add_argument("--data-root", required=True, help="Root directory containing full_{fp8,bf16}, stage2_{fp8,bf16}, init_{fp8,bf16}.")
    parser.add_argument("--out-dir", required=True, help="Output directory for suite JSON files.")
    parser.add_argument("--variant", action="append", required=True, metavar="LABEL=REPO_PATH",
                        help="Variant to benchmark (first is baseline). Repeat for N-way comparison.")
    parser.add_argument("--suites", nargs="+", default=ALL_SUITES, choices=ALL_SUITES, help="Suites to run.")
    parser.add_argument("--topk", type=int, default=2048)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--iters", type=int, default=3)
    parser.add_argument("--graph-warmup", type=int, default=3)
    parser.add_argument("--graph-iters", type=int, default=10)
    args = parser.parse_args()

    variants = []
    for item in args.variant:
        if "=" not in item:
            parser.error(f"--variant must be LABEL=REPO_PATH, got: {item}")
        label, repo = item.split("=", 1)
        variants.append((label, os.path.abspath(repo)))

    out_dir = Path(args.out_dir)
    for suite in args.suites:
        run_suite(suite, args.data_root, variants, out_dir, args)


if __name__ == "__main__":
    main()

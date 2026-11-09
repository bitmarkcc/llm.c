#!/usr/bin/env python3
"""Check that a ROCm/CUDA PyTorch install actually computes, and how fast.

Run it before trusting dev/btm_train_torch.py on a new card or after any driver,
ROCm or torch change:

    hip-python dev/btm_gpu_check.py                 # on the musl rig, via the wrapper
    python     dev/btm_gpu_check.py                 # anywhere torch imports cleanly

WHY CORRECTNESS IS CHECKED FIRST, and why a checksum is not enough: a torch built
without this card's target can still report the device, return True from
torch.cuda.is_available(), and then either raise "no kernel image is available" or --
worse -- run a kernel that produces plausible-looking garbage. A throughput number
alone cannot tell those apart, so every dtype is validated against a float64 CPU
reference before it is timed. A FAIL here means the install is wrong, not slow.

Exit status, so this is usable in a script: 0 every requested dtype verified correct,
1 some dtype produced WRONG NUMBERS (a broken install), 2 everything that ran was
correct but some dtype is unavailable on this device (bf16 on gfx906, say).
"""

import argparse
import sys
import time

try:
    import torch
except ImportError as e:                                    # the wrapper is the usual cause
    sys.exit(f"cannot import torch: {e}\n"
             "On the musl rig torch needs LD_PRELOAD and LD_LIBRARY_PATH -- "
             "run this through hip-python, not python.")


DTYPES = {
    "fp32": torch.float32,
    "fp16": torch.float16,
    "bf16": torch.bfloat16,
    "fp64": torch.float64,
}

# Approximate peaks, only used to print "% of peak" where we can recognise the part.
# Keyed by gcnArchName prefix. gfx906 (Vega 20, 60 CU @ ~1.7 GHz): 2 flop/clk/lane *
# 64 lanes * 60 CU * 1.7e9 = 13.1 TFLOP/s fp32, fp16 2x via packed math, fp64 at 1:2,
# and 4096-bit HBM2 at 2 Gbps = 1024 GB/s. These are headline numbers; a real GEMM
# landing at 60-85% of them is healthy.
PEAKS = {
    "gfx906": {"fp32": 13.1, "fp16": 26.2, "bf16": None, "fp64": 6.5, "bw": 1024.0},
}


def peaks_for(arch):
    for prefix, table in PEAKS.items():
        if arch.startswith(prefix):
            return table
    return {}


def describe(dev):
    print(f"torch {torch.__version__}   hip {torch.version.hip}   cuda {torch.version.cuda}")
    if dev == "cpu":
        print("device: cpu")
        return ""
    p = torch.cuda.get_device_properties(0)
    arch = getattr(p, "gcnArchName", "") or ""
    print(f"device: {p.name}"
          + (f"  [{arch}]" if arch else "")
          + f"\n        {p.total_memory // 2**20} MiB, {p.multi_processor_count} CUs"
          + (f", {p.L2_cache_size // 2**20} MiB L2" if hasattr(p, "L2_cache_size") else ""))
    return arch


def sync(dev):
    if dev != "cpu":
        torch.cuda.synchronize()


def timed(fn, dev, iters, warmup):
    """Median-of-iters seconds per call. Warmup matters on ROCm: rocBLAS picks a kernel
    on first call for a given shape, so timing that call measures the autotuner."""
    for _ in range(warmup):
        fn()
    sync(dev)
    samples = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        sync(dev)
        samples.append(time.perf_counter() - t0)
    samples.sort()
    return samples[len(samples) // 2]


def check_gemm(name, dt, dev, n=512):
    """Validate a GEMM against a float64 CPU reference. Tolerances are set by the
    accumulation width, not by taste: fp32 GEMM on n=512 accumulates ~512 products so
    relative error lands near 1e-6; fp16 inputs carry ~1e-3 of representation error
    before a single multiply happens."""
    tol = {"fp32": 2e-5, "fp16": 5e-2, "bf16": 2e-1, "fp64": 1e-12}[name]
    g = torch.Generator().manual_seed(1)
    a64 = torch.randn(n, n, generator=g, dtype=torch.float64)
    b64 = torch.randn(n, n, generator=g, dtype=torch.float64)
    want = a64 @ b64
    got = (a64.to(dev, dt) @ b64.to(dev, dt)).to("cpu", torch.float64)
    if not torch.isfinite(got).all():
        return False, "non-finite output"
    denom = want.abs().mean().item()
    err = (got - want).abs().mean().item() / denom
    return err <= tol, f"mean rel err {err:.2e} (tol {tol:.0e})"


def bandwidth(dev, n=1 << 26, iters=10, warmup=3):
    """c = a + b over 2^26 floats: 2 reads + 1 write of 256 MiB each. Streaming, so it
    reports achievable HBM bandwidth rather than cache behaviour."""
    a = torch.randn(n, device=dev, dtype=torch.float32)
    b = torch.randn(n, device=dev, dtype=torch.float32)
    c = torch.empty_like(a)
    dt = timed(lambda: torch.add(a, b, out=c), dev, iters, warmup)
    moved = 3 * n * 4
    del a, b, c
    return moved / dt / 1e9, dt


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--device", default=None, help="default: cuda if available, else cpu")
    ap.add_argument("--sizes", default="1024,2048,4096,8192",
                    help="square GEMM sizes to time (default: %(default)s)")
    ap.add_argument("--dtypes", default=None,
                    help="comma list from fp32,fp16,bf16,fp64. Default fp32,fp16,fp64 -- "
                         "bf16 is omitted on gfx906, which has no hardware for it "
                         "(MFMA starts at gfx908), so it is emulated or rejected")
    ap.add_argument("--iters", type=int, default=10)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--skip-bandwidth", action="store_true")
    args = ap.parse_args()

    dev = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    if dev != "cpu" and not torch.cuda.is_available():
        sys.exit("--device cuda asked for but torch.cuda.is_available() is False")
    arch = describe(dev)
    peak = peaks_for(arch) if dev != "cpu" else {}

    names = ([d.strip() for d in args.dtypes.split(",")] if args.dtypes
             else ["fp32", "fp16", "fp64"])
    for n in names:
        if n not in DTYPES:
            sys.exit(f"unknown dtype {n!r}; pick from {','.join(DTYPES)}")
    sizes = [int(s) for s in args.sizes.split(",")]

    # --- correctness, before any timing ------------------------------------------------
    # Two failure kinds, kept apart because they mean opposite things. WRONG NUMBERS from
    # a dtype the card supports means the install is broken. An EXCEPTION means the dtype
    # is simply unavailable here, which is a fact about the hardware (bf16 on gfx906) and
    # no reason to distrust the rest.
    print("\ncorrectness vs float64 CPU reference (512x512 GEMM)")
    wrong, unsupported, usable = [], [], []
    for n in names:
        try:
            passed, detail = check_gemm(n, DTYPES[n], dev)
        except Exception as e:
            print(f"  {n:5s} N/A    {type(e).__name__}: {str(e).splitlines()[0]}")
            unsupported.append(n)
            continue
        print(f"  {n:5s} {'PASS' if passed else 'FAIL'}   {detail}")
        if passed:
            usable.append(n)
        else:
            wrong.append(n)

    if not usable:
        print("\nno dtype produced correct results -- the install is broken, not slow.")
        return 1

    # --- throughput --------------------------------------------------------------------
    print(f"\nGEMM throughput, median of {args.iters} ({args.warmup} warmup)")
    hdr = "  size  " + "".join(f"{n:>22s}" for n in usable)
    print(hdr)
    for sz in sizes:
        cells = []
        for n in usable:
            dt = DTYPES[n]
            a = b = None
            try:
                a = torch.randn(sz, sz, device=dev, dtype=dt)
                b = torch.randn(sz, sz, device=dev, dtype=dt)
                secs = timed(lambda: a @ b, dev, args.iters, args.warmup)
                tflops = 2 * sz ** 3 / secs / 1e12
                pk = peak.get(n)
                cells.append(f"{tflops:>12.2f} TF/s"
                             + (f" {100 * tflops / pk:>4.0f}%" if pk else "      "))
            except RuntimeError as e:
                cells.append(f"{'OOM' if 'memory' in str(e).lower() else 'ERR':>22s}")
            finally:
                # One try, so a failure on the SECOND allocation still frees the first --
                # otherwise it sits in the caching allocator and the next size OOMs too.
                del a, b
                if dev != "cpu":
                    torch.cuda.empty_cache()
        print(f"  {sz:<6d}" + "".join(cells))

    # --- memory bandwidth --------------------------------------------------------------
    if not args.skip_bandwidth:
        try:
            gbs, _ = bandwidth(dev, iters=args.iters, warmup=args.warmup)
            pk = peak.get("bw")
            print(f"\nstreaming bandwidth (c = a + b, 2^26 f32): {gbs:.0f} GB/s"
                  + (f"  ({100 * gbs / pk:.0f}% of {pk:.0f} GB/s peak)" if pk else ""))
        except RuntimeError as e:
            print(f"\nbandwidth test failed: {str(e).splitlines()[0]}")

    if dev != "cpu":
        print(f"peak torch allocation during this run: "
              f"{torch.cuda.max_memory_allocated() // 2**20} MiB")

    if wrong:
        print(f"\nWRONG RESULTS from {', '.join(wrong)} -- this install computes "
              "incorrectly; do not trust any number above.")
        return 1
    if unsupported:
        print(f"\n{', '.join(usable)} verified correct. "
              f"Unavailable on this device: {', '.join(unsupported)}.")
        return 2
    print(f"\nall correctness checks passed ({', '.join(usable)}).")
    return 0


if __name__ == "__main__":
    sys.exit(main())

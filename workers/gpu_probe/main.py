"""Diagnoses this machine's GPU for the harness. No model weights needed.

Measures:
- host RAM (private bytes) cost of `import torch` and of creating the CUDA context
  -> needed to calibrate the Job Object ceiling (ram_hard_limit_mb);
- usable VRAM after context creation;
- whether the NVIDIA "CUDA Sysmem Fallback" is ON (allocations beyond VRAM silently
  spill into system RAM) -> must be OFF for this harness;
- bf16 and FP8 (torch._scaled_mm) matmul throughput;
- pinned host -> device bandwidth (what CPU offloading / mmgp lives on).
"""

from __future__ import annotations

import json
import time

from _sdk.harness import StageContext, configure_env, run_stage

configure_env()

import psutil  # noqa: E402

MB = 1024 * 1024


def private_mb() -> float:
    mi = psutil.Process().memory_info()
    return round(getattr(mi, "private", mi.rss) / MB, 1)


def main(ctx: StageContext) -> dict:
    r: dict = {"private_mb_start": private_mb()}

    ctx.progress(5, label="import torch", step=1, total=6)
    t = time.perf_counter()
    import torch

    r["import_torch_s"] = round(time.perf_counter() - t, 2)
    r["private_mb_after_import"] = private_mb()
    r["torch"] = torch.__version__
    r["cuda_runtime"] = torch.version.cuda
    if not torch.cuda.is_available():
        raise RuntimeError("torch.cuda.is_available() is False")

    ctx.progress(15, label="Criando contexto CUDA", step=2, total=6)
    t = time.perf_counter()
    torch.zeros(1, device="cuda")
    torch.cuda.synchronize()
    r["cuda_init_s"] = round(time.perf_counter() - t, 2)
    r["private_mb_after_cuda_ctx"] = private_mb()
    r["cuda_ctx_host_commit_mb"] = round(r["private_mb_after_cuda_ctx"] - r["private_mb_after_import"], 1)

    props = torch.cuda.get_device_properties(0)
    free, total = torch.cuda.mem_get_info()
    r.update(
        gpu=props.name,
        capability=f"{props.major}.{props.minor}",
        vram_total_mb=round(total / MB),
        vram_free_after_ctx_mb=round(free / MB),
        bf16=torch.cuda.is_bf16_supported(),
    )

    # --- matmul throughput ----------------------------------------------------
    ctx.progress(30, label="Benchmark bf16 / FP8", step=3, total=6)
    n = 4096
    a = torch.randn(n, n, device="cuda", dtype=torch.bfloat16)
    b = torch.randn(n, n, device="cuda", dtype=torch.bfloat16)
    r["bf16_tflops"] = _tflops(lambda: a @ b, n, torch)  # noqa: F821 (ruff misreads the later `del`)
    try:
        a8 = a.to(torch.float8_e4m3fn)
        b8 = b.to(torch.float8_e4m3fn).t().contiguous().t()  # column-major second operand
        one = torch.tensor(1.0, device="cuda")
        r["fp8_tflops"] = _tflops(
            lambda: torch._scaled_mm(a8, b8, scale_a=one, scale_b=one, out_dtype=torch.bfloat16), n, torch  # noqa: F821
        )
        del a8, b8
    except Exception as e:  # noqa: BLE001
        r["fp8_tflops"] = None
        r["fp8_error"] = f"{type(e).__name__}: {e}"[:300]
    del a, b
    torch.cuda.empty_cache()

    # --- pinned H2D bandwidth -------------------------------------------------
    ctx.progress(50, label="Banda host→GPU (pinned)", step=4, total=6)
    host = torch.empty(512 * MB, dtype=torch.uint8).pin_memory()
    dev = torch.empty_like(host, device="cuda")
    dev.copy_(host, non_blocking=True)
    torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(5):
        dev.copy_(host, non_blocking=True)
    torch.cuda.synchronize()
    r["h2d_pinned_gbps"] = round(5 * 512 / 1024 / (time.perf_counter() - t), 2)
    r["private_mb_with_512mb_pinned"] = private_mb()
    del host, dev
    torch.cuda.empty_cache()

    # --- sysmem fallback detection -----------------------------------------------
    ctx.progress(70, label="Teste de sysmem fallback", step=5, total=6)
    if ctx.params.get("sysmem_test", True):
        r.update(_sysmem_fallback_test(torch, ctx))
    torch.cuda.empty_cache()

    r["torch_peak_reserved_mb"] = round(torch.cuda.max_memory_reserved() / MB)
    r["private_mb_end"] = private_mb()

    ctx.progress(100, label="Pronto", step=6, total=6)
    out = ctx.out("gpu_probe.json")
    out.write_text(json.dumps(r, indent=2), encoding="utf-8")
    ctx.artifact(out, "report/json")
    return r


def _tflops(fn, n: int, torch) -> float:
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    iters = 20
    t = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return round(2 * n**3 * iters / (time.perf_counter() - t) / 1e12, 1)


def _sysmem_fallback_test(torch, ctx: StageContext) -> dict:
    """Allocate 256 MB blocks until OOM, capped at free VRAM + 1 GB (bounded host RAM risk)."""
    free, _ = torch.cuda.mem_get_info()
    cap = free + 1024 * MB
    chunk = 256 * MB
    blocks, allocated, slow = [], 0, None
    try:
        while allocated + chunk <= cap:
            ctx.check_cancel()
            t = time.perf_counter()
            x = torch.empty(chunk, dtype=torch.uint8, device="cuda")
            x.fill_(1)  # touch it so spilled pages are actually backed
            torch.cuda.synchronize()
            dt = time.perf_counter() - t
            blocks.append(x)
            allocated += chunk
            if allocated > free and slow is None:
                slow = round(dt * 1000, 1)
    except torch.cuda.OutOfMemoryError:
        pass
    finally:
        blocks.clear()
    spilled = allocated > free + 128 * MB
    return {
        "sysmem_test_free_mb": round(free / MB),
        "sysmem_test_allocated_mb": round(allocated / MB),
        "sysmem_fallback_on": spilled,
        "sysmem_spill_block_ms": slow,
    }


run_stage(main)

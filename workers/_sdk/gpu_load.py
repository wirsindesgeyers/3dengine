"""Low-RAM model construction: build modules directly on the GPU, then stream weights in.

Stock loaders (`from_pretrained`, `from_single_file`) either instantiate in fp32 on the
CPU first or mmap the whole checkpoint (see weights.py for why mmap hurts on Windows).
Here a module is created on CUDA, cast to fp16, and weights are copied one tensor at a
time, so host RAM stays near the size of the largest single tensor.
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Iterable


def cap_vram_to_free(margin_mb: int = 300) -> int:
    """Cap PyTorch's allocator at the VRAM that is free right now (minus a margin).

    With the NVIDIA "sysmem fallback" policy on, allocations past the physical VRAM
    silently spill into host RAM (slow, and it starves the 16 GB host). The cap turns
    that into a clean CUDA OOM (exit code 4) instead. Returns the cap in MB.
    """
    import torch

    free, total = torch.cuda.mem_get_info()
    cap = max(free - margin_mb * 1024 * 1024, 512 * 1024 * 1024)
    torch.cuda.set_per_process_memory_fraction(min(1.0, cap / total))
    return cap // (1024 * 1024)


def build_on_gpu(factory: Callable[[], object], dtype):
    """Run `factory()` with CUDA as the default device, then cast and freeze the module."""
    import torch

    with torch.device("cuda"):
        module = factory()
    module.to(dtype=dtype).eval().requires_grad_(False)
    torch.cuda.empty_cache()
    return module


def stream_weights(path: Path, modules: dict, strict_groups: Iterable[str] = ()) -> None:
    """Copy tensors from a safetensors file into already-allocated params/buffers.

    `modules` maps a key prefix ("model", "vae", ...) to a module; prefix "" means the
    file's keys belong to that module directly. Keys in `strict_groups` must be fully
    covered by the checkpoint.
    """
    from .weights import iter_safetensors

    _copy_into(modules, iter_safetensors(path), strict_groups)


def load_torch_file(
    path: Path, modules: dict, strict_groups: Iterable[str] = (), rename: Callable[[str], str] | None = None
) -> None:
    """Same as `stream_weights` for a pickled torch checkpoint (.bin / .pt).

    These can't be read tensor-by-tensor without mmap; keep it for small files (VAEs).
    `rename` maps checkpoint keys to module keys (e.g. legacy diffusers attention names).
    """
    import torch

    state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    try:
        items = ((rename(k), v) for k, v in state.items()) if rename else state.items()
        _copy_into(modules, items, strict_groups)
    finally:
        del state


_LEGACY_ATTN = {".query.": ".to_q.", ".key.": ".to_k.", ".value.": ".to_v.", ".proj_attn.": ".to_out.0."}


def legacy_diffusers_attention(key: str) -> str:
    """diffusers < 0.24 VAE checkpoints name attention projections query/key/value/proj_attn."""
    for old, new in _LEGACY_ATTN.items():
        if old in key:
            return key.replace(old, new)
    return key


def _copy_into(modules: dict, items, strict_groups: Iterable[str]) -> None:
    import torch

    targets = {prefix: dict(m.state_dict(keep_vars=True)) for prefix, m in modules.items()}
    loaded: dict[str, set] = {prefix: set() for prefix in modules}
    with torch.no_grad():
        for key, src in items:
            if "" in targets:
                prefix, sub = "", key
            else:
                prefix, _, sub = key.partition(".")
                if prefix not in targets:
                    continue
            dst = targets[prefix].get(sub)
            if dst is None:
                continue
            if dst.shape != src.shape:
                raise RuntimeError(f"shape mismatch for {key}: {tuple(src.shape)} vs {tuple(dst.shape)}")
            dst.copy_(src.to(dst.dtype), non_blocking=False)
            loaded[prefix].add(sub)
    for prefix in strict_groups:
        persistent = set(modules[prefix].state_dict().keys())
        missing = persistent - loaded[prefix]
        if missing:
            raise RuntimeError(f"{prefix or 'model'}: {len(missing)} weights missing in checkpoint, e.g. {sorted(missing)[:3]}")

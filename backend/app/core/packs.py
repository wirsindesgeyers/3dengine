"""Model packs: which weights to download and how hard each stage may push the GPU.

A pack is picked once, in the first-run setup (or later in Ajustes), from the user's hardware:

    lite      ~6 GB of VRAM      smaller background model, capped resolutions, no delight model
    standard  8 GB of VRAM       the configuration this project was developed and measured on
    high      12 GB+ of VRAM     the full Hunyuan3D-2 shape model and bigger decoding chunks

"standard" changes nothing: its stage overrides are empty, so it is exactly the measured setup
(docs/ARCHITECTURE.md, sections 0.1/0.2). The other two are recommendations, labelled as untested
until someone measures them on matching hardware.

Every job records the pack it was submitted with (params["pack"]); the queue applies the
overrides when it builds each stage's params, so a retry runs with the same settings.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

DEFAULT_PACK = "standard"


@dataclass(frozen=True)
class ModelEntry:
    id: str
    label: str
    repo: str
    allow: tuple[str, ...]  # fnmatch patterns of the repo files to download
    dir: str  # folder under storage/models
    check: tuple[str, ...]  # files (relative to dir) whose presence means "installed"
    size_gb: float  # download size, for display before asking Hugging Face
    license: str
    role: str  # what it does, in plain words
    strip_prefix: str = ""  # optional repo subfolder stripped when saving locally (e.g. "ckpts/")


HUNYUAN_LICENSE = "Tencent Hunyuan Community License (não vale na UE, Reino Unido e Coreia do Sul)"

MODELS: dict[str, ModelEntry] = {
    m.id: m
    for m in (
        ModelEntry(
            "birefnet", "BiRefNet", "ZhengPeng7/BiRefNet", ("*.py", "*.json", "model.safetensors"), "birefnet",
            ("model.safetensors",), 0.43, "MIT", "Recorte do fundo",
        ),
        ModelEntry(
            "birefnet_lite", "BiRefNet lite", "ZhengPeng7/BiRefNet_lite", ("*.py", "*.json", "model.safetensors"),
            "birefnet_lite", ("model.safetensors",), 0.18, "MIT", "Recorte do fundo (versão leve)",
        ),
        ModelEntry(
            "hy3d2mini_turbo", "Hunyuan3D-2mini turbo", "tencent/Hunyuan3D-2mini",
            (
                "hunyuan3d-dit-v2-mini-turbo/config.yaml",
                "hunyuan3d-dit-v2-mini-turbo/model.fp16.safetensors",
                "hunyuan3d-vae-v2-mini-turbo/config.yaml",
                "hunyuan3d-vae-v2-mini-turbo/model.fp16.safetensors",
            ),
            "hy3d2mini_turbo",
            ("hunyuan3d-dit-v2-mini-turbo/model.fp16.safetensors", "hunyuan3d-vae-v2-mini-turbo/model.fp16.safetensors"),
            4.23, HUNYUAN_LICENSE, "Forma 3D (0,6 B)",
        ),
        ModelEntry(
            "hy3d2_turbo", "Hunyuan3D-2 turbo", "tencent/Hunyuan3D-2",
            (
                "hunyuan3d-dit-v2-0-turbo/config.yaml",
                "hunyuan3d-dit-v2-0-turbo/model.fp16.safetensors",
                "hunyuan3d-vae-v2-0-turbo/config.yaml",
                "hunyuan3d-vae-v2-0-turbo/model.fp16.safetensors",
            ),
            "hy3d2_turbo",
            ("hunyuan3d-dit-v2-0-turbo/model.fp16.safetensors", "hunyuan3d-vae-v2-0-turbo/model.fp16.safetensors"),
            5.34, HUNYUAN_LICENSE, "Forma 3D (1,1 B, mais detalhe)",
        ),
        ModelEntry(
            "hy3d2_paint", "Hunyuan3D-Paint turbo", "tencent/Hunyuan3D-2",
            (
                "hunyuan3d-paint-v2-0-turbo/model_index.json",
                "hunyuan3d-paint-v2-0-turbo/scheduler/*",
                "hunyuan3d-paint-v2-0-turbo/feature_extractor/*",
                "hunyuan3d-paint-v2-0-turbo/tokenizer/*",
                "hunyuan3d-paint-v2-0-turbo/text_encoder/*",
                "hunyuan3d-paint-v2-0-turbo/vae/*",
                "hunyuan3d-paint-v2-0-turbo/unet/config.json",
                # fp16 safetensors (3.5 GB) instead of the fp32 .bin (7 GB); image_encoder unused by v2.0
                "hunyuan3d-paint-v2-0-turbo/unet/diffusion_pytorch_model.safetensors",
            ),
            "hy3d2_paint",
            ("hunyuan3d-paint-v2-0-turbo/model_index.json",
             "hunyuan3d-paint-v2-0-turbo/unet/diffusion_pytorch_model.safetensors"),
            5.4, HUNYUAN_LICENSE, "Pintura da textura",
        ),
        ModelEntry(
            # same folder as the paint model: the texture worker finds both under hy3d2_paint/
            "hy3d2_delight", "Hunyuan3D-Delight", "tencent/Hunyuan3D-2", ("hunyuan3d-delight-v2-0/*",), "hy3d2_paint",
            ("hunyuan3d-delight-v2-0/model_index.json",), 4.4, HUNYUAN_LICENSE,
            "Tira a luz e a sombra da imagem antes de pintar",
        ),
        ModelEntry(
            "trellis2_shape_enc", "TRELLIS.2 shape encoder", "microsoft/TRELLIS.2-4B",
            ("ckpts/shape_enc_next_dc_f16c32_fp16.*",),
            "trellis2_shape_enc",
            ("shape_enc_next_dc_f16c32_fp16.safetensors",),
            0.68, "MIT", "Codifica a malha 3D para a textura PBR híbrida",
            strip_prefix="ckpts/",
        ),
        ModelEntry(
            "trellis2_tex", "TRELLIS.2-4B textura PBR", "microsoft/TRELLIS.2-4B",
            ("ckpts/slat_flow_imgshape2tex_dit_1_3B_1024_bf16.*", "ckpts/tex_dec_next_dc_f16c32_fp16.*"),
            "trellis2_tex",
            ("slat_flow_imgshape2tex_dit_1_3B_1024_bf16.safetensors", "tex_dec_next_dc_f16c32_fp16.safetensors"),
            3.53, "MIT", "Gera cor, metal e rugosidade em 360° (INT8 ~1,4 GB VRAM)",
            strip_prefix="ckpts/",
        ),
    )
}


@dataclass(frozen=True)
class Pack:
    id: str
    label: str
    summary: str
    hardware: str
    min_vram_mb: int
    min_ram_mb: int
    tested: bool
    models: tuple[str, ...]
    # per worker: "set" replaces a param, "max"/"min" clamp a numeric one
    stages: dict[str, dict[str, dict]] = field(default_factory=dict)
    notes: tuple[str, ...] = ()


PACKS: dict[str, Pack] = {
    p.id: p
    for p in (
        Pack(
            "lite", "Leve",
            "Para placas de 6 GB. Recorte mais leve, textura 1024 px e sem o modelo de luz (Delight).",
            "NVIDIA com 6 GB de VRAM (RTX 2060, 3050, 4050 notebook) · 16 GB de RAM",
            min_vram_mb=5500, min_ram_mb=15000, tested=False,
            models=("birefnet_lite", "hy3d2mini_turbo", "hy3d2_paint"),
            stages={
                "bg_remove": {"set": {"model": "birefnet_lite"}, "max": {"size": 1024}},
                "shape_hy3d": {"set": {"num_chunks": 8000}, "max": {"octree_resolution": 256}},
                "texture_hy3d": {"set": {"delight": False, "render_size": 1024}, "max": {"texture_size": 1024}},
            },
            notes=("Ainda não medido em uma placa de 6 GB: se faltar VRAM, feche o navegador e outros apps que usam a GPU.",),
        ),
        Pack(
            "standard", "Padrão",
            "A configuração medida na RTX 4060 8 GB. Forma Hunyuan3D-2mini + textura PBR 3D (TRELLIS.2-4B) e recorte completo.",
            "RTX 4060 8 GB · 16 GB de RAM · Ryzen 5 5500 (testado)",
            min_vram_mb=7500, min_ram_mb=15000, tested=True,
            models=("birefnet", "hy3d2mini_turbo", "trellis2_shape_enc", "trellis2_tex", "hy3d2_paint", "hy3d2_delight"),
        ),
        Pack(
            "high", "Alto",
            "Para placas de 12 GB ou mais. Modelo de forma completo (Hunyuan3D-2, 1,1 B) e decodificação mais rápida.",
            "12 GB+ de VRAM (RTX 3060 12 GB, 4070, 4080, 4090) · 32 GB de RAM",
            min_vram_mb=11500, min_ram_mb=24000, tested=False,
            models=("birefnet", "hy3d2_turbo", "hy3d2_paint", "hy3d2_delight"),
            stages={
                "shape_hy3d": {
                    "set": {"model": "hy3d2_turbo", "dit_subfolder": "hunyuan3d-dit-v2-0-turbo",
                            "vae_subfolder": "hunyuan3d-vae-v2-0-turbo", "num_chunks": 60000},
                },
            },
            notes=("O modelo de forma maior usa o mesmo carregador do 2mini, mas ainda não foi medido em uma placa de 12 GB.",),
        ),
    )
}

# which models a worker needs, per pack (the queue refuses to start a job whose models are missing)
WORKER_MODELS: dict[str, tuple[str, ...]] = {
    "bg_remove": ("birefnet", "birefnet_lite"),
    "shape_hy3d": ("hy3d2mini_turbo", "hy3d2_turbo"),
    "texture_hy3d": ("hy3d2_paint", "hy3d2_delight"),
    "texture_pbr": ("trellis2_shape_enc", "trellis2_tex"),
}


def get(pack_id: str | None) -> Pack:
    return PACKS.get(pack_id or DEFAULT_PACK) or PACKS[DEFAULT_PACK]


def stage_params(pack_id: str | None, worker: str, params: dict) -> dict:
    """The params a stage really runs with under this pack."""
    rules = get(pack_id).stages.get(worker)
    if not rules:
        return params
    out = {**params, **rules.get("set", {})}
    for k, cap in rules.get("max", {}).items():
        if out.get(k) is not None:
            out[k] = min(int(out[k]), cap)
    for k, floor in rules.get("min", {}).items():
        if out.get(k) is not None:
            out[k] = max(int(out[k]), floor)
    return out


def is_installed(model_id: str, models_dir: Path) -> bool:
    m = MODELS[model_id]
    root = models_dir / m.dir
    return all((root / f).is_file() and (root / f).stat().st_size > 0 for f in m.check)


def missing_models(pack_id: str | None, models_dir: Path) -> list[str]:
    return [m for m in get(pack_id).models if not is_installed(m, models_dir)]


def missing_for_workers(pack_id: str | None, workers: list[str], models_dir: Path) -> list[str]:
    """Models of this pack that the given workers need and that are not on disk."""
    pack = get(pack_id)
    need = [m for w in workers for m in WORKER_MODELS.get(w, ()) if m in pack.models]
    # the delight model is only needed when the stage would actually delight
    if "hy3d2_delight" in need and pack.stages.get("texture_hy3d", {}).get("set", {}).get("delight") is False:
        need.remove("hy3d2_delight")
    return [m for m in dict.fromkeys(need) if not is_installed(m, models_dir)]


def recommend(vram_total_mb: float | None, ram_total_mb: float | None) -> str:
    """Biggest pack the hardware fits; an unknown GPU gets the tested one."""
    if not vram_total_mb:
        return DEFAULT_PACK
    ram = ram_total_mb or 0
    for pid in ("high", "standard"):
        p = PACKS[pid]
        if vram_total_mb >= p.min_vram_mb and ram >= p.min_ram_mb:
            return pid
    return "lite"


def public(models_dir: Path) -> list[dict]:
    out = []
    for p in PACKS.values():
        models = [
            {"id": m, "label": MODELS[m].label, "role": MODELS[m].role, "size_gb": MODELS[m].size_gb,
             "license": MODELS[m].license, "installed": is_installed(m, models_dir)}
            for m in p.models
        ]
        out.append({
            "id": p.id, "label": p.label, "summary": p.summary, "hardware": p.hardware, "tested": p.tested,
            "min_vram_mb": p.min_vram_mb, "min_ram_mb": p.min_ram_mb, "notes": list(p.notes), "models": models,
            "size_gb": round(sum(m["size_gb"] for m in models), 1),
            "missing_gb": round(sum(m["size_gb"] for m in models if not m["installed"]), 1),
            "installed": all(m["installed"] for m in models),
        })
    return out

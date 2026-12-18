"""Reference image from text (or an edit of an existing image) through the image API in Ajustes.

params:
  prompt     what to make, any language (generate) or what to change (edit)
  style      extra style words from the preset ("low poly", "estilo Roblox"...)   [""]
             (the "Estilo do projeto" from Ajustes always comes first)
  preset     character | creature | object | ...                                [""]
  edit_from  image to edit instead of generating from scratch                    [null]
  refs       reference pictures (paths, 1-4): draw `prompt` guided by them         [[]]
  pose       "tpose" | "apose": the arm pose a biped is drawn in (humanoids: T-pose by default)  [""]
  geometric  a hard-surface version: few big flat faces, details printed flat      [false]
             (the geometric look: the shape stays simple, each side is painted later)

The prompt is rewritten (by the LLM, when configured) into one that suits image->3D:
one subject, whole, front view, plain white background, even light.
"""

from __future__ import annotations

import io
import time

from _sdk.harness import StageContext, configure_env, run_stage

configure_env()


def png_for_api(path: str) -> bytes:
    """A picture the image APIs accept: transparency flattened on white, at most 1024 px, PNG."""
    from PIL import Image

    src = Image.open(path)
    if src.mode in ("RGBA", "LA", "P"):
        src = src.convert("RGBA")
        bg = Image.new("RGB", src.size, (255, 255, 255))
        bg.paste(src, mask=src.getchannel("A"))
        src = bg
    src = src.convert("RGB")
    src.thumbnail((1024, 1024))
    buf = io.BytesIO()
    src.save(buf, "PNG")
    return buf.getvalue()


def main(ctx: StageContext) -> dict:
    from PIL import Image

    from _sdk import ai

    p = ctx.params
    settings = ai.load_settings()
    img_cfg = ai.image_config(settings)
    if not img_cfg:
        raise RuntimeError("configure um gerador de imagem (OpenAI ou Gemini) em Ajustes para criar a partir de texto")
    llm = ai.llm_config(settings)
    idea = str(p.get("prompt") or "").strip()
    preset = str(p.get("preset") or "")
    rig_type = str(p.get("rig_type") or "")
    pose_hint, cam_hint = ai.body_pose_hint(idea, str(p.get("style") or ""), preset, rig_type, str(p.get("pose") or ""))
    if p.get("geometric"):
        suffix = ai.GEOMETRIC_PROMPT_SUFFIX
    elif preset in ("character", "roblox") or rig_type == "humanoid" or str(p.get("pose") or "") in ai.POSE_NAMES:
        suffix = ai.OBJECT_PROMPT_SUFFIX
    else:
        # 3/4 slightly-above view yields ~6x lower geometric error than flat front view on props/creatures
        suffix = ai.PROP_PROMPT_SUFFIX
    if not idea and p.get("geometric") and p.get("refs"):
        idea = "the object shown in the reference picture"
    if not idea:
        raise RuntimeError("descrição vazia")
    project_style = str((settings.get("defaults") or {}).get("project_style") or "").strip()[:300]
    style = ", ".join(s for s in (project_style, str(p.get("style") or "")) if s)

    t = time.perf_counter()
    refs = [r for r in (p.get("refs") or []) if r][:4]
    if p.get("edit_from"):
        ctx.progress(10, label="Editando a imagem", step=1, total=2)
        instruction = (f"Edit this image: {idea}. Keep everything else identical: same subject, same pose, "
                       f"same framing, same art style and colors. {suffix}")
        data = ai.edit_image(img_cfg, png_for_api(p["edit_from"]), instruction)
        prompt_used = instruction
    elif refs:
        ctx.progress(5, label="Escrevendo o prompt", step=1, total=2)
        described = ai.image_prompt_for_3d(llm, idea, style, suffix, pose_rule=pose_hint, camera_rule=cam_hint)
        many = len(refs) > 1
        prompt_used = (f"Use the attached reference image{'s' if many else ''} as the visual guide: match "
                       f"{'their' if many else 'its'} subject's shape, proportions, silhouette, materials, colors and "
                       f"art style{', combining them into one coherent subject' if many else ''}. Do not copy the "
                       f"background, other objects, or crossed/overlapping camera angle. Draw: {described}")
        ctx.log(f"prompt: {prompt_used}")
        ctx.check_cancel()
        ctx.progress(20, label="Desenhando a partir das referências", step=2, total=2,
                     msg=f"{len(refs)} referência{'s' if many else ''} · {img_cfg['provider']} · {img_cfg['model']}")
        data = ai.edit_image(img_cfg, [png_for_api(r) for r in refs], prompt_used)
    else:
        ctx.progress(5, label="Escrevendo o prompt", step=1, total=2)
        prompt_used = ai.image_prompt_for_3d(llm, idea, style, suffix, pose_rule=pose_hint, camera_rule=cam_hint)
        ctx.log(f"prompt: {prompt_used}")
        ctx.check_cancel()
        ctx.progress(20, label="Gerando a imagem", step=2, total=2, msg=f"{img_cfg['provider']} · {img_cfg['model']}")
        data = ai.generate_image(img_cfg, prompt_used)
    ctx.check_cancel()
    img = Image.open(io.BytesIO(data)).convert("RGB")
    out = ctx.out("image.png")
    img.save(out)
    ctx.artifact(out, "image/rgb", width=img.width, height=img.height)
    ctx.progress(100, label="Imagem pronta", step=2, total=2)
    used = img_cfg.get("model_used")
    if used:
        ctx.log(f"o modelo '{img_cfg['model']}' dos Ajustes não existe; usei o mais parecido: {used}", "warning")
    return {"prompt_used": prompt_used[:2000], "references": len(refs), "image_provider": img_cfg["provider"],
            "image_model": used or img_cfg["model"], "image_model_fixed": bool(used),
            "image_s": round(time.perf_counter() - t, 1)}


if __name__ == "__main__":
    run_stage(main)

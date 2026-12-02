"""One real image call: the turnaround sheet for the arcade, with token usage -> cost."""
import io
import json
import os
import sys
import time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), *[".."] * 4))  # repo root
sys.path[:0] = [os.path.join(ROOT, "workers"), os.path.join(ROOT, "workers", "texture_faces")]
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from _sdk import ai  # noqa: E402
from turnaround import PROMPT, split_sheet  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
os.makedirs(os.path.join(HERE, "out"), exist_ok=True)
usage = {}
orig = ai._image_from_openai


def spy(r, timeout):
    usage.update(r.get("usage") or {})
    return orig(r, timeout)


ai._image_from_openai = spy
cfg = ai.image_config(ai.load_settings())
print("modelo", cfg["model"], "qualidade", cfg.get("quality"))
src = Image.open(os.path.join(HERE, "fixtures", "reference_rgba.png")).convert("RGBA")
bg = Image.new("RGB", src.size, "white")
bg.paste(src, mask=src.getchannel("A"))
bg.thumbnail((1024, 1024))
buf = io.BytesIO()
bg.save(buf, "PNG")
t = time.time()
raw = ai.edit_image(cfg, [buf.getvalue()], PROMPT + " The object: a retro arcade cabinet")
sheet = np.asarray(Image.open(io.BytesIO(raw)).convert("RGB"))
Image.fromarray(sheet).save(os.path.join(HERE, "out", "turnaround_sheet.png"))
panels = split_sheet(sheet)
inp = usage.get("input_tokens_details", {})
out_tok = usage.get("output_tokens", 0)
# gpt-image 2.5 family: image output tokens and image input tokens billed separately (see report)
print(f"{time.time() - t:.0f}s, painéis: {None if panels is None else len(panels)}")
print("usage:", json.dumps(usage))

#!/usr/bin/env python
"""Gradio demo: take or upload a photo, name an object, get 'yes', 'no' or 'take a new photo'.

  python scripts/demo_app.py --share      # on Colab, prints a public link
The plain LLaVA answer and the VCD answer are shown next to ours for comparison."""
import json
import pickle

import numpy as np
import pandas as pd
import torch
from _setup import parse

from retake import contrast
from retake.clipfeat import image_embeddings, load_clip
from retake.decision import chow, retake_reason
from retake.imageops import stable_seed
from retake.llava import build_prompt, load_lm, next_token_logprobs, pixel_values
from retake.noise import add_diffusion_noise
from retake.questions import question_text
from retake.vizwiz import FLAW_NAMES, QUALITY_LABELS


def extra(ap):
    ap.add_argument("--share", action="store_true")
    ap.add_argument("--port", type=int, default=7860)


def main():
    import gradio as gr

    args, cfg, paths = parse(__doc__, extra)
    seed = cfg["splits"]["seeds"][0]
    with open(paths.eval / f"models_seed{seed}.pkl", "rb") as f:
        saved = pickle.load(f)
    # the constrained layer: photo quality can shrink the margin but never flip the answer
    ours, qmodel = saved["fitted"].get("ours_damped", saved["fitted"]["ours"]), saved["quality_model"]
    name_to_id = {name.lower(): cid for cid, name in saved["categories"]}
    lm = load_lm(cfg["model_id"], cfg["dtype"])
    clip = load_clip(cfg["clip_id"], dtype=cfg["dtype"])
    P, mode = cfg["prompts"], cfg["image_mode"]
    examples = []
    ex_path = paths.tables / "demo_examples.json"
    if ex_path.exists():
        ex = json.loads(ex_path.read_text())
        for kind in ("typical", "retake", "failure"):
            for e in ex.get(kind, [])[:2]:
                if not (paths.images / e["file"]).exists():  # photos not downloaded: upload your own
                    continue
                examples.append([str(paths.images / e["file"]), e["category"], "find", cfg["main_retake_cost"]])

    def answer(img, obj, scenario, retake_cost):
        if img is None or not obj:
            return "Add a photo and an object name.", None
        img = img.convert("RGB")
        obj = obj.strip().lower()
        px = pixel_values([img], lm, mode)
        base = build_prompt(question_text(obj, P, "base"))
        lp = next_token_logprobs(lm, [base], px)
        gen = torch.Generator().manual_seed(stable_seed("demo", obj))
        lpn = next_token_logprobs(lm, [base], add_diffusion_noise(px, 500, generator=gen))
        m = float(torch.logsumexp(lp[0, lm.sets.yes], 0) - torch.logsumexp(lp[0, lm.sets.no], 0))
        plain = contrast.summarize(lp, lm.sets, False)[0]["ans"]
        vcd = contrast.summarize(contrast.vcd(lp, lpn, cfg["vcd"]["alpha"], cfg["vcd"]["beta"]), lm.sets, False)[0]["ans"]
        q = qmodel.predict(image_embeddings(clip, [img]))
        row = {"m_clean": m, "category_id": name_to_id.get(obj, -1)}
        for lab in QUALITY_LABELS:
            row[f"q_{lab}"] = float(q[lab][0])
            row[f"x_{lab}"] = m * float(q[lab][0])
        df = pd.DataFrame([row])
        p = float(ours.predict(df)[0])
        c = cfg["costs"][scenario]
        a, rt = chow(np.array([p]), c["false_yes"], c["false_no"], float(retake_cost))
        if rt[0]:
            verdict = f"## Take a new photo\nReason: {retake_reason(df.iloc[0])}."
        else:
            verdict = f"## {'Yes' if a[0] == 1 else 'No'}, the {obj} is {'' if a[0] == 1 else 'not '}in the photo"
        note = "" if obj in name_to_id else "\n\n(This object is not one of the 100 trained categories.)"
        details = pd.DataFrame(
            [["P(object in photo), ours", f"{p:.2f}"], ["LLaVA yes-minus-no margin", f"{m:+.2f}"],
             ["Plain LLaVA answer", plain], ["VCD answer", vcd]]
            + [[f"quality: {FLAW_NAMES[lab]}", f"{float(q[lab][0]):.2f}"] for lab in QUALITY_LABELS],
            columns=["", "value"])
        return verdict + note, details

    with gr.Blocks(title="Answer or retake") as demo:
        gr.Markdown("# Is the object in my photo?\nYes, no, or take a new photo.")
        with gr.Row():
            img = gr.Image(type="pil", label="Photo", sources=["upload", "webcam"])
            with gr.Column():
                obj = gr.Textbox(label="Object", value="bottle")
                scen = gr.Radio(list(cfg["costs"]), value="find", label="Use (sets which mistake costs more)")
                rc = gr.Slider(0.02, 0.5, value=cfg["main_retake_cost"], step=0.01, label="Cost of asking for a new photo")
                btn = gr.Button("Ask")
        out = gr.Markdown()
        tab = gr.Dataframe(label="Details")
        btn.click(answer, [img, obj, scen, rc], [out, tab])
        if examples:
            gr.Examples(examples, [img, obj, scen, rc])
    demo.launch(share=args.share, server_port=args.port)


if __name__ == "__main__":
    main()

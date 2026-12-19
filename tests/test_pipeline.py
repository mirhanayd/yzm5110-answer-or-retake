"""End-to-end run on synthetic photos with a tiny random LLaVA (CPU): passes, resume, quality
estimator, decision layer, evaluation, robustness and the side experiment's scoring."""
import json

import numpy as np
import pandas as pd
import torch

from conftest import synthetic_fewshot, synthetic_quality, write_images
from retake import cuebias, robust
from retake.config import Paths
from retake.decision import available
from retake.evaluation import add_clip, add_quality, build_table, evaluate_split
from retake.imageops import load_image
from retake.llava import (build_prompt, cached_next_token_logprobs, image_prefix_cache, next_token_logprobs,
                          pixel_values, prompt_parts)
from retake.passes import done_qids, load_records, run_passes
from retake.quality import fit_quality, score_embeddings
from retake.questions import build_questions, make_splits
from retake.vizwiz import fewshot_index


def test_token_sets_match_llava(tiny_lm):
    s = tiny_lm.sets
    assert 3869 in s.yes and 1939 in s.no  # "▁Yes", "▁No": what LLaVA-1.5 emits after "ASSISTANT:"
    assert 9815 in s.abstain  # "▁unknown"
    assert not set(s.abstain) & (set(s.yes) | set(s.no))


def test_left_padding_matches_single(tiny_lm):
    img = load_image_dummy()
    px = pixel_values([img, img], tiny_lm, "pad")
    prompts = [build_prompt("Is there a cup in the image?"),
               build_prompt("Is there a very long object name like a ceiling fan in the image? Please answer.")]
    both = next_token_logprobs(tiny_lm, prompts, px)
    one = next_token_logprobs(tiny_lm, prompts[:1], px[:1])
    two = next_token_logprobs(tiny_lm, prompts[1:], px[1:])
    assert torch.allclose(both[0], one[0], atol=1e-4)
    assert torch.allclose(both[1], two[0], atol=1e-4)


def test_prefix_cache_matches_full_prompt(tiny_lm):
    rng = np.random.default_rng(3)
    from PIL import Image

    imgs = [Image.fromarray(rng.integers(0, 256, (50 + 20 * i, 80, 3), dtype=np.uint8)) for i in range(2)]
    px = pixel_values(imgs, tiny_lm, "pad")
    questions = ["Is there a cup in the image?",
                 "Is there an umbrella in the image? If you cannot tell from the image, answer unknown.",
                 "My keys should be right here. Is there any wine in the image? Please answer this question with one word.",
                 "Is there a dog in the image?"]
    rows = [0, 1, 1, 0]
    full = next_token_logprobs(tiny_lm, [build_prompt(q) for q in questions], px[rows])
    kv = image_prefix_cache(tiny_lm, px)
    cached = cached_next_token_logprobs(tiny_lm, kv, rows, [prompt_parts(q, tiny_lm)[1] for q in questions])
    assert torch.allclose(full, cached, atol=1e-4)
    prefixes = {tuple(prompt_parts(q, tiny_lm)[0]) for q in questions}
    assert len(prefixes) == 1  # the part before the question is the same for every prompt


def test_run_passes_rows_match_reference(tiny_lm, cfg, tmp_path):
    """The cached runner gives every question the log-probs of its own image and prompt."""
    from PIL import Image

    rng = np.random.default_rng(5)
    pics = {k: Image.fromarray(rng.integers(0, 256, (40 + 10 * k, 70, 3), dtype=np.uint8)) for k in range(3)}
    qs = []
    for k, cats in [(0, ["cup", "dog"]), (1, ["umbrella"]), (2, ["wine", "keys", "fan", "sofa"])]:
        for c in cats:
            qs.append({"qid": f"{k}_{c}", "image_id": k, "category": c, "label": 1})
    out = tmp_path / "rows.jsonl"
    run_passes(tiny_lm, qs, cfg, out, ["clean", "guided"], lambda q: pics[q["image_id"]], batch_size=2)
    recs = load_records(out)
    sets = tiny_lm.sets
    for q in qs:
        for p, kind in (("clean", "base"), ("guided", "guided")):
            from retake.questions import question_text

            prompt = build_prompt(question_text(q["category"], cfg["prompts"], kind, "standard"))
            lp = next_token_logprobs(tiny_lm, [prompt], pixel_values([pics[q["image_id"]]], tiny_lm, cfg["image_mode"]))[0]
            want = [torch.logsumexp(lp[sets.yes], 0).item(), torch.logsumexp(lp[sets.no], 0).item()]
            got = recs[q["qid"]]["passes"][p][:2]
            assert np.allclose(got, want, atol=1e-4), (q["qid"], p, got, want)


def load_image_dummy():
    from PIL import Image

    a = np.random.default_rng(1).integers(0, 256, (60, 90, 3), dtype=np.uint8)
    return Image.fromarray(a)


def test_end_to_end(tiny_lm, cfg, tmp_path):
    paths = Paths(cfg).make()
    ann = synthetic_fewshot(36)
    write_images(ann, paths.images)
    idx = fewshot_index(ann)
    qs = build_questions(idx, cfg)
    quality = synthetic_quality([im["file_name"] for im in ann["images"]])

    def load_fn(q):
        im = idx["images"][str(q["image_id"])]
        return load_image(paths.images / q["file"], (im["width"], im["height"]))

    out = paths.passes_file("main")
    passes = list(cfg["passes"])
    half = qs[: len(qs) // 2]
    run_passes(tiny_lm, half, cfg, out, passes, load_fn)
    assert done_qids(out) == {q["qid"] for q in half}
    run_passes(tiny_lm, qs, cfg, out, passes, load_fn)  # resumes, does not redo
    recs = load_records(out)
    assert set(recs) == {q["qid"] for q in qs}
    lines = out.read_text().strip().splitlines()
    assert len(lines) == len(qs)
    r = next(iter(recs.values()))
    for rule in ("regular", "guided_direct", "blankvcd", "vcd500", "vcd999", "ipvcd500", "gvcd500"):
        assert rule in r["dec"], rule
    assert r["dec"]["regular"]["ans"] in ("yes", "no")
    assert r["dec"]["ipvcd500"]["ans"] in ("yes", "no", "abstain")
    meta = json.loads(out.with_suffix(".meta.json").read_text())
    assert len(meta["sessions"]) == 2

    # quality estimator and decision layer on random embeddings
    rng = np.random.default_rng(0)
    files = sorted({q["file"] for q in qs})
    emb = {f: rng.normal(size=16).astype(np.float32) for f in files}
    split = make_splits([q["image_id"] for q in qs], 0, cfg["splits"]["fractions"])
    non_test = [f for f in files if split[int(f.split("_")[-1].split(".")[0]) + 1] != "test"]
    scores, report, qmodel = fit_quality(emb, quality, non_test, files, 2, folds=2, seed=0)
    assert set(scores) == set(files) and report["n_train"] == len(non_test)
    df = build_table(qs, recs, quality)
    txt = {c: rng.normal(size=16).astype(np.float32) for c in df["category_id"].unique()}
    df = add_clip(df, emb, txt)
    df["split"] = df["image_id"].map(split)
    df = add_quality(df, scores)
    summary, preds, fitted = evaluate_split(df, cfg, 0)
    assert "ours" in fitted and "image_only" in fitted and "text_only" in fitted
    S = summary["scenarios"]["find"]
    assert len(S["prob"]["ours"]["curve"]) == len(cfg["retake_costs"])
    assert "ipvcd500" in S["fixed"] and "matched" in S and "ipvcd500" in S["matched"]
    assert "regular" in S["paired"]
    assert set(preds["split"].unique()) == {"test"} if "split" in preds else True
    assert preds["ours_find"].isin(["yes", "no", "retake"]).all()
    assert summary["pope_style"]

    # robustness questions and evaluation, using the fitted models
    for q in qs:  # mark everything as a clean photo so that every image qualifies
        quality[q["file"]]["flaws"]["NON"] = 5
    ids = robust.pick_clean_images(qs, split, quality, 4)
    rqs = robust.filter_applicable(robust.build_questions(qs, ids, robust.corruption_specs(cfg)), paths.images, idx)
    assert {q["corruption"] for q in rqs} >= {"clean", "black", "leading"}
    assert all(q["label"] == 0 for q in rqs if q["corruption"] in ("black", "occlude", "frameout", "leading"))
    rout = paths.robust / "passes_robust.jsonl"
    run_passes(tiny_lm, rqs, cfg, rout, list(cfg["robustness"]["passes"]), robust.make_loader(paths.images, idx))
    rdf = build_table(rqs, load_records(rout), quality)
    keys = sorted({q["img_key"] for q in rqs})
    E = np.stack([rng.normal(size=16).astype(np.float32) for _ in keys])
    rdf = add_quality(rdf, dict(zip(keys, score_embeddings(qmodel, E))))
    for name, fv in fitted.items():
        if available(fv.blocks, rdf):
            rdf[f"p_{name}"] = fv.predict(rdf)
    assert "p_ours" in rdf
    res = robust.evaluate(rdf, cfg["costs"], cfg["main_retake_cost"], {"find": 0.5})
    assert {"ours", "regular", "quality_gate"} <= set(res["method"])
    assert res.loc[res["corruption"].str.startswith("blur"), "cost_with_one_retake"].notna().all()


def test_cue_scoring(tiny_lm, cfg, tmp_path):
    from PIL import Image

    d = tmp_path / "cue"
    d.mkdir()
    rows = []
    for i, kind in enumerate(("intact", "damaged", "intact")):
        a = np.random.default_rng(i).integers(0, 256, (64, 64, 3), dtype=np.uint8)
        Image.fromarray(a).save(d / f"t{i}.png")
        rows.append({"image": f"t{i}.png", "event": "palu-tsunami" if i < 2 else "turkey-earthquake", "kind": kind,
                     "place": "Palu, Sulawesi, Indonesia" if i < 2 else "Antakya, Hatay, Turkey",
                     "date": "September 2018" if i < 2 else "February 2023"})
    man = pd.DataFrame(rows)
    rec = cuebias.run(tiny_lm, man, d, tmp_path / "rec.csv", cfg, batch_size=4, corruptions=("haze",))
    n_cond = len(cuebias.conditions(rows[0]))
    assert (rec["corruption"] == "clean").sum() == 3 * n_cond * 2
    assert (rec["corruption"] == "haze").sum() == 3 * len(cuebias.CORRUPTION_CONDS)
    # exact VCD margins for the alpha ablation are stored with every record
    assert all(f"m_vcd_grey_a{a:g}" in rec for a in cuebias.VCD_ALPHAS)
    rec, params = cuebias.learned_calibration(rec)
    assert set(params["held_out"]) == set(rec["event"]) and rec["m_cal_learned"].notna().any()
    per_ev = cuebias.rates(rec)
    eff = cuebias.cue_effects(per_ev, n_boot=50)
    assert set(eff["method"]) == set(cuebias.METHODS) | set(cuebias.LEARNED)
    # with no cue, the content-free calibration changes nothing
    none = rec[(rec["condition"] == "none") & (rec["instruction"] == "plain")]
    assert np.allclose(none["m_cfc_grey"], none["m_plain"], atol=1e-5)
    # the cached scores equal the full-prompt scores
    r = rec[(rec["row"] == 1) & (rec["condition"] == "place_date") & (rec["instruction"] == "evidence")].iloc[0]
    cue = dict(cuebias.conditions(rows[1]))["place_date"]
    lp = next_token_logprobs(tiny_lm, [build_prompt(cuebias.prompt(cue, "evidence"))],
                             pixel_values([Image.open(d / "t1.png").convert("RGB")], tiny_lm, cfg["image_mode"]))
    s = tiny_lm.sets
    want = (torch.logsumexp(lp[0, s.yes], 0) - torch.logsumexp(lp[0, s.no], 0)).item()
    assert abs(r["m_plain"] - want) < 1e-4

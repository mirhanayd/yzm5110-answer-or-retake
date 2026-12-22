"""Unit tests that need no model: questions, splits, image edits, contrast rules, decisions, metrics."""
import math

import numpy as np
import pandas as pd
import torch
from PIL import Image

from conftest import synthetic_fewshot
from retake import contrast, metrics as M
from retake.cuebias import conditions, haversine_km, utm_to_latlon
from retake.decision import chow, expected_answer_cost, fixed_decisions, quality_gate
from retake.imageops import corrupt, frame_out, occlude, pad_to_square
from retake.llava import TokenSets
from retake.questions import article, build_questions, make_splits, question_text
from retake.vizwiz import category_word, dominant_flaw, fewshot_index, image_split, quality_targets


def test_index_and_questions(cfg):
    ann = synthetic_fewshot(40)
    idx = fewshot_index(ann)
    qs = build_questions(idx, cfg)
    assert qs, "no questions"
    present = {int(k): {int(c) for c in v["present"]} for k, v in idx["images"].items()}
    for q in qs:
        if q["label"] == 1:
            assert q["category_id"] in present[q["image_id"]]
            assert q["box"] is not None and q["max_area"] > 0
        else:
            assert q["category_id"] not in present[q["image_id"]]
            assert q["neg_type"] in ("random", "popular", "adversarial")
    by_img = pd.DataFrame(qs).groupby("image_id")["label"].agg(["sum", "count"])
    assert (by_img["count"] == 2 * by_img["sum"]).all(), "each image has as many negatives as positives"
    assert len({q["qid"] for q in qs}) == len(qs)
    types = pd.Series([q["neg_type"] for q in qs if q["label"] == 0]).value_counts()
    assert types.max() - types.min() <= 2, "the three negative strategies rotate"
    assert build_questions(idx, cfg) == qs, "deterministic for a fixed seed"


def test_question_text(cfg):
    P = cfg["prompts"]
    assert question_text("apple", P) == "Is there an apple in the image? Please answer this question with one word."
    g = question_text("cup", P, "guided")
    assert "answer unknown" in g and g.endswith("one word.")
    assert question_text("cash", P).startswith("Is there any cash")
    assert question_text("cup", P, style="leading").startswith("My cup should be right here.")
    assert article("ipad") == "an"


def test_category_words():
    assert category_word("ceiling_fan") == "ceiling fan"
    assert category_word("ipad") == "iPad" and article("iPad") == "an"
    assert category_word("flashdrive") == "flash drive"
    assert category_word(" cup ") == "cup"
    idx = fewshot_index({"images": [{"id": 1, "file_name": "VizWiz_val_00000001.jpg", "width": 10, "height": 10}],
                         "annotations": [{"id": "uuid-1", "image_id": 1, "category_id": 2, "bbox": [0, 0, 5, 5],
                                          "area": 20, "color": "#fff", "mask_url": "https://x/y.png",
                                          "file_name": "VizWiz_val_00000001.png"}],
                         "categories": [{"id": 2, "name": "computer_mouse", "isthing": 1}]})
    assert idx["categories"]["2"] == "computer mouse"
    assert idx["images"]["1"]["present"]["2"]["extra"] == {}  # strings such as mask_url are not kept


def test_splits_are_by_image():
    s = make_splits(range(100), 3, {"train": 0.5, "dev": 0.15, "test": 0.35})
    assert len(s) == 100 and set(s.values()) == {"train", "dev", "test"}
    assert sum(v == "test" for v in s.values()) == 35
    assert make_splits(range(100), 3, {"train": 0.5, "dev": 0.15, "test": 0.35}) == s


def test_quality_helpers():
    rec = {"flaws": {"BLR": 3, "NON": 1, "FRM": 2}, "unrecognizable": 0}
    t = quality_targets(rec, 2)
    assert t["BLR"] == 1 and t["FRM"] == 1 and t["NON"] == 0 and t["UNREC"] == 0
    assert dominant_flaw(rec) == "BLR"
    assert dominant_flaw({"flaws": {"BLR": 1, "NON": 4}, "unrecognizable": 0}) == "NON"
    assert image_split("VizWiz_val_00000001.jpg") == "val"


def test_image_edits():
    img = Image.new("RGB", (100, 60), (200, 10, 10))
    sq = pad_to_square(img)
    assert sq.size == (100, 100)
    box = (10, 10, 40, 50)
    out = frame_out(img, box)
    assert out is not None and out.size == (60, 60)  # the strip right of the box
    assert frame_out(img, (2, 2, 98, 58)) is None
    occ = np.asarray(occlude(img, box))
    assert (occ[20, 20] == 128).all() and (occ[5, 80] == (200, 10, 10)).all()
    assert corrupt(img, "rot:90").size == (60, 100)
    assert np.asarray(corrupt(img, "dark:0.1")).max() < 40
    assert np.asarray(corrupt(img, "bright:0.85")).min() > 150
    assert corrupt(img, "occlude", None) is None


SETS = TokenSets(yes=[0], no=[1], abstain=[2])


def lp(*vals):
    t = torch.tensor([vals], dtype=torch.float32)
    return torch.log_softmax(t, dim=-1)


def test_vcd_apc_and_formula():
    c = lp(3.0, 2.0, -5.0, 0.0)
    r = lp(3.5, 1.0, -5.0, 0.0)
    s = contrast.vcd(c, r, 1.0, 0.1)
    # APC with beta 0.1 keeps tokens within log(10) of the top: yes, no (and not abstain, not token 3)
    assert s[0, 2] == contrast.NEG and s[0, 3] == contrast.NEG
    expect = 2 * c[0, :2] - r[0, :2]
    assert torch.allclose(s[0, :2], expect)
    out = contrast.summarize(s, SETS, False)[0]
    assert out["ans"] == ("yes" if expect[0] > expect[1] else "no")


def test_ip_vcd_keeps_instruction_increment():
    c = lp(2.0, 1.0, -1.0, 0.0)
    r = lp(2.5, 0.5, -1.0, 0.0)
    g = lp(1.0, 0.5, 1.5, 0.0)
    s = contrast.ip_vcd(g, c, r, 1.0, 0.1)
    v = contrast.vcd(c, r, 1.0, 1e-9)  # VCD without candidate filtering
    keep = s[0] > contrast.NEG / 2
    assert torch.allclose(s[0][keep], (v[0] + (g[0] - c[0]))[keep], atol=1e-5)  # s_IP = s_VCD + (g - c)
    assert contrast.summarize(s, SETS, True)[0]["ans"] == "abstain"


def test_summarize_conventions():
    s = lp(0.0, 0.0, 0.0, 5.0)  # top token is in no set
    assert contrast.summarize(s, SETS, False)[0]["ans"] == "no"
    assert contrast.summarize(s, SETS, True)[0]["ans"] == "abstain"
    st = contrast.pass_stats(lp(1.0, 0.0, -1.0, -2.0), SETS)[0]
    assert st[4] == 0 and st[0] > st[1] > st[2]


def test_chow_rule():
    p = np.array([0.05, 0.5, 0.95])
    a, rt = chow(p, 1.0, 1.0, 0.2)
    assert a.tolist() == [0, 1, 1] and rt.tolist() == [False, True, False]
    a, rt = chow(p, 1.0, 1.0, np.inf)
    assert not rt.any()
    # with false yes twice as costly, p must exceed 2/3 for a yes
    a, _ = chow(np.array([0.6, 0.7]), 1.0, 0.5, np.inf)
    assert a.tolist() == [0, 1]
    assert np.allclose(expected_answer_cost(np.array([0.6]), 1.0, 0.5), [0.3])
    a, rt = quality_gate(np.array([0.9, 0.9]), np.array([0.1, 0.8]), 0.5, 1.0, 1.0, 0.2)
    assert rt.tolist() == [False, True]
    a, rt = fixed_decisions(pd.Series(["yes", "no", "abstain"]))
    assert a.tolist() == [1, 0, 0] and rt.tolist() == [False, False, True]


def test_damped_layer_shrinks_but_never_flips():
    from scipy.optimize import check_grad

    from retake.decision import DAMP_COLS, VARIANTS, _damped_loss, fit_variant

    rng = np.random.default_rng(0)
    n = 1500
    q = rng.uniform(0, 1, (n, len(DAMP_COLS)))
    m = rng.normal(0, 3, n)
    cat = rng.integers(0, 4, n)
    z = 1.2 * m * np.exp(-3.0 * q[:, 0])  # only the first flaw makes the margin unreliable
    df = pd.DataFrame(q, columns=DAMP_COLS).assign(
        m_clean=m, category_id=cat, image_id=np.arange(n) // 3, label=(rng.uniform(size=n) < 1 / (1 + np.exp(-z))).astype(int))
    f = fit_variant("ours_damped", VARIANTS["ours_damped"], df, C_grid=(1.0, 10.0), folds=3)
    assert f.a >= 0 and (f.g >= 0).all()
    assert f.g[0] > 1.0 and f.g[0] > 2 * f.g[1:].max()
    # any quality score, also far outside the training range, only moves the logit toward the offset
    base = df.iloc[:200].copy()
    base[DAMP_COLS] = 0.0
    worst = base.copy()
    worst[DAMP_COLS] = 5.0

    def logit(d):
        p = f.predict(d)
        off = f.b0 + np.array([f.b[f.cats.index(c)] for c in d["category_id"]])
        return np.log(p / (1 - p)) - off

    lo, hi = logit(worst), logit(base)
    assert np.all(np.abs(lo) <= np.abs(hi) + 1e-9) and np.all(lo * hi >= -1e-9)
    ci = cat[:50]
    args = (m[:50], q[:50], ci, df["label"].to_numpy(float)[:50], 4, 0.7)
    w = rng.uniform(0.1, 1, 1 + len(DAMP_COLS) + 4 + 1)
    assert check_grad(lambda w, *a: _damped_loss(w, *a)[0], lambda w, *a: _damped_loss(w, *a)[1], w, *args) < 1e-3


def test_metrics():
    y = np.array([1, 1, 0, 0])
    ans = np.array([1, 0, 1, 0])
    f = M.forced(y, ans)
    assert f["acc"] == 0.5 and f["false_yes_rate"] == 0.5 and f["false_no_rate"] == 0.5
    rt = np.array([False, True, False, False])
    w = M.with_retakes(y, ans, rt, 1.0, 0.5, 0.2)
    assert math.isclose(w["cost"], (0 + 0.2 + 1.0 + 0) / 4)
    assert math.isclose(w["retake_rate"], 0.25)
    # risk-coverage: a perfect confidence ranking has lower AURC than the reverse one
    y = np.array([1, 1, 1, 0])
    ans = np.array([1, 1, 1, 1])
    good = M.aurc(y, ans, np.array([0.1, 0.1, 0.1, 0.9]), 1.0, 1.0)
    bad = M.aurc(y, ans, np.array([0.9, 0.9, 0.9, 0.1]), 1.0, 1.0)
    assert good < bad
    cal = M.calibration(np.array([0, 1, 0, 1]), np.array([0.1, 0.9, 0.2, 0.8]))
    assert cal["auroc"] == 1.0 and cal["ece"] < 0.3
    b = M.group_bootstrap_mean_diff(np.array([-1.0, -1.0, -1.0, -1.0]), np.array([1, 1, 2, 2]), n=100)
    assert b["mean"] == -1.0 and b["hi"] == -1.0
    mc = M.mcnemar_exact(np.array([1, 1, 1, 0], bool), np.array([0, 0, 1, 0], bool))
    assert mc["a_only"] == 2 and mc["b_only"] == 0


def test_cue_geometry_and_conditions():
    lat, lon = utm_to_latlon(317283.47 + 0.3127 * 512, 4161227.33 - 0.3127 * 512, 37, True)
    assert abs(lat - 37.58) < 0.05 and abs(lon - 36.93) < 0.06  # a BRIGHT tile in Kahramanmaras
    assert haversine_km(37.5858, 36.9371, lat, lon) < 10
    conds = dict(conditions({"place": "Kahramanmaras, Turkey", "date": "February 2023"}))
    assert conds["none"] == ""
    assert conds["place_date"] == "This is a satellite image of Kahramanmaras, Turkey (February 2023). "
    assert not any("Kahramanmaras" in v for k, v in conds.items() if k.startswith("other"))
    assert sum(k.startswith("control") for k in conds) == 5

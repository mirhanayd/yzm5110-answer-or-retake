# Answer or retake: object questions on photos taken by blind users

[![Release](https://img.shields.io/github/v/release/mirhanayd/yzm5110-answer-or-retake)](https://github.com/mirhanayd/yzm5110-answer-or-retake/releases)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue)](LICENSE)
![Python 3.10 to 3.13](https://img.shields.io/badge/python-3.10%20to%203.13-blue)

**LLaVA-1.5 answers "yes", "no" or "please take a new photo", whichever has the lowest expected cost.**

[How it works](#how-it-works) · [Results](#results) · [Setup](#setup) · [Running](#running) ·
[Second setting](#second-setting-place-names-and-disaster-damage) · [Reproducibility](#reproducibility-limits)

Practical project for YZM5110 Multimodal Learning. It builds on my research project,
[yzm5110-vcd-pope](https://github.com/mirhanayd/yzm5110-vcd-pope). There I reproduced Visual
Contrastive Decoding (VCD) for LLaVA-1.5 on POPE. Most of its gain came from a shift toward "yes".

## The problem

A blind user takes a photo with a phone and asks whether something is in it: "Is my wallet on the
table?" The user cannot check the answer by looking. Many of these photos are blurred or too dark.
Which mistake hurts more depends on the question. A false "yes" to "is my wallet here?" sends the
user away without the wallet. For "is there an obstacle?" the false "no" is the dangerous one. So
the system should answer when the photo supports an answer. Otherwise it should ask for a new
photo and say why.

This repository builds that system and tests it on VizWiz-FewShot. The current release on
vizwiz.org has 4,229 photos taken by blind people and 100 annotated object categories. Each photo
is joined with its VizWiz-QualityIssues labels.

## How it works

![The photo and the question go to LLaVA-1.5, the photo also goes to CLIP. The decision layer joins the yes-minus-no margin with the quality scores, and a cost rule picks yes, no or a new photo.](docs/pipeline.png)

1. **Question.** Each photo gets POPE-style yes/no questions. The positives are its annotated
   categories. An equal number of absent categories is drawn in turn with the three POPE
   sampling strategies.
2. **Vision-language model.** LLaVA-1.5-7B reads the photo and the question once. Its next-token
   log-probabilities give a yes-minus-no margin.
3. **Photo quality.** A small classifier on CLIP image features predicts the nine
   QualityIssues labels. Blur and darkness are two of them.
4. **Decision.** A logistic regression gives the probability that the object is in the photo.
   Its inputs are the margin and the quality scores. Their products with the margin and a
   per-object offset are inputs too.

The rule then picks the action with the lowest expected cost. A new photo is asked for when even
the cheaper answer is expected to cost more than a retake. Each use sets its own costs in
`configs/default.yaml` (section `costs`).

The comparison methods run in the same harness:

* regular decoding
* VCD at two noise levels
* VCD against a black image
* a prompt with an "unknown" option
* guided VCD and IP-VCD ([Zhang et al. 2026](https://doi.org/10.48550/arXiv.2610.16722))
* a calibrated margin with and without per-object offsets
* a hand-tuned quality gate
* perturbation probes in the style of HalluPrism ([Prakash et al. 2026](https://doi.org/10.48550/arXiv.2608.29193))
* a text-only control with a black image
* an image-only CLIP classifier

## Evaluation

| Requirement in the brief | Where |
|---|---|
| Simple reference system | calibrated LLaVA margin (`cal_margin`, `cal_margin_cat`), regular decoding |
| Unimodal alternatives | text only (black image, `text_only`), image only (CLIP, `image_only`) |
| Ablation of the contribution | `ours_no_interaction`, `ours_no_cat`, `ours_plus_contrast`, quality gate |
| Missing, corrupted, conflicting inputs | `scripts/run_robustness.py`: blur, dark, washed out, rotated, covered camera, object covered or out of frame, leading question |
| Quality and resource measurements | `scripts/run_latency.py` (P50 and P95 per decision, peak memory), cost per question, calibration |
| Failure analysis | `scripts/failure_analysis.py` (by flaw, category, object size, negative type) |

Half of the photos train the classifiers. Of the rest, 15 % of all photos tune the quality gate
and 35 % form the test set. No photo is in two splits, and the split is repeated with three seeds.
On the test split the VCD noise is drawn with three seeds. Differences against the main method
come with a 95 % interval from a bootstrap over photos.

## Results

The table gives the mean cost per question over three split seeds. Each test split has 1,481
photos with 4,656 to 4,814 questions. A retake costs 0.2 and the scenario costs are in
`configs/default.yaml`. All tables are in `results/tables/` and the figures in `results/figures/`.

| Method | find | hazard | equal | new photo asked (find) |
|---|---|---|---|---|
| Regular decoding | 0.083 | 0.085 | 0.112 | 0 % |
| VCD (T=500) | 0.119 | 0.104 | 0.148 | 0 % |
| IP-VCD | 0.127 | 0.110 | 0.158 | 0 % |
| Calibrated margin | 0.073 | 0.066 | 0.085 | 14 % |
| Calibrated margin + object offset | 0.065 | 0.059 | 0.076 | 13 % |
| Ours: margin + photo quality | 0.065 | 0.059 | 0.076 | 13 % |
| Ours, quality can only shrink the margin | 0.065 | 0.059 | 0.076 | 13 % |

![Cost per question against the share of requests for a new photo, for the find and hazard costs](results/figures/fig_cost_curves.png)

Asking for a new photo when the model is unsure and calibrating the margin per object together
lower the cost of regular decoding by a fifth to a third. The photo-quality inputs add nothing
measurable on top. Ours minus the calibrated margin with object offset is -0.001 on split seed 0
(95 % CI -0.002 to 0.000). Forced to answer, the layer is right on 90.8 % of the questions.
Regular decoding is right on 89.1 % (McNemar p < 0.001).

VCD and the two decoders built on it give more false "yes" answers than regular decoding on these
photos. Three noise seeds give the same result. LLaVA-1.5 never answered "unknown" when the prompt
allowed it. Ranking regular decoding's answers by perturbation probes is worse than ranking them
by the margin (risk-coverage area 0.043 against 0.023).

Under heavy blur the quality inputs lower the cost a little (0.113 against 0.118). With the lens
covered the margin says "no" with confidence. But the quality scores are then far outside their
training range. Their products with the margin push about half of the answers to a retake and
17 % to a false "yes". The calibrated margin with object offset answers "no" there.

A constrained form of the layer (`ours_damped`) was added after that result. In it the quality
scores can only shrink the margin toward zero, so they can never flip an answer. On the covered
lens its false "yes" share is 0 %. Everywhere else its cost is close to that of the calibrated
margin with object offset. The demo uses this form. Its fit leaves the margin almost untouched:
photo quality keeps 94 % to 98 % of it at the median.

One decision takes 298 ms at the median on an NVIDIA L4. Regular decoding takes 261 ms.

Some "no" labels are wrong. I checked 198 of these questions against their photos and saw the object
in 19 (9.6 %). Adversarial questions are the worst with 14 of 66. A first check had found only 9.
Without adversarial negatives the order of the methods stays the same. But in the find setting
the layer then lowers the cost of regular decoding by 12 % and not by 22 %. Both checks and these
costs are in `results/tables/negatives_review.md`. The tile decisions of the second setting are in
`results/cue/tile_review.csv`.

## Setup

Python 3.10 to 3.13 and a CUDA GPU with at least 20 GB are needed. LLaVA-1.5-7B in fp16 peaks at
17 GB with batch size 8 and at 14 GB with batch size 1. On Colab keep the preinstalled torch.

```
pip install -r requirements.txt
python -m pytest -q        # tiny random LLaVA and synthetic photos, CPU, about half a minute
```

The tests download the LLaVA-1.5 tokenizer files (a few MB) from Hugging Face.

## Data

`scripts/prepare_data.py` downloads everything it needs:

* VizWiz-FewShot annotations from the "Base" set of the few-shot localization task on vizwiz.org
  (`vizwiz.cs.colorado.edu/biv-priv/images/base_annotations.json`). The first release on S3 is
  offline.
* VizWiz-QualityIssues annotations
  (`vizwiz.cs.colorado.edu/VizWiz_final/image_quality/annotations.zip`).
* The photos, read one by one out of the VizWiz `train.zip` and `val.zip`. If the server does not
  allow that, the script downloads both archives (about 15 GB).

VizWiz data is released under CC BY 4.0 (https://vizwiz.org), and its photos are not part of this
repository. The second setting reads tiles of BRIGHT and xBD from their Hugging Face mirrors.
BRIGHT uses Maxar optical images under CC BY-NC 4.0 and xBD is under CC BY-NC-SA 4.0. Neither is
redistributed here.

## Running

The notebook `notebooks/colab_run.ipynb` runs everything on Colab and keeps the results in Google
Drive. From a shell the same steps are:

```
bash scripts/smoke.sh            # small example: 40 photos, one split seed
bash scripts/run_all.sh          # full run
```
```
python scripts/prepare_data.py          # annotations, photos, questions, splits
python scripts/run_passes.py            # LLaVA passes (GPU, resumable)
python scripts/run_clip.py              # CLIP features (GPU)
python scripts/evaluate.py              # quality estimator, decision layer, metrics (CPU)
python scripts/run_passes.py --tag seeds && python scripts/noise_seeds.py
python scripts/run_passes.py --tag probes && python scripts/probe_baseline.py
python scripts/run_robustness.py        # GPU (--rescore: new decision layer on saved records, CPU)
python scripts/run_latency.py           # GPU
python scripts/failure_analysis.py
python scripts/make_tables.py           # tables and figures of the report
python scripts/demo_app.py --share      # demo (pip install "gradio>=5.20,<6" first)
```

Every script reads `configs/default.yaml`. A value can be overridden with `--set key=value`, for
example `--set work_dir=/content/drive/MyDrive/results batch_size=16`.

On a Colab L4 with batch size 8 the main passes took 100 minutes. That is 13,460 questions with
six passes each. Robustness took 45 minutes and the probes 35. The noise seeds took 30 minutes.
Each of the other steps took a few minutes. The whole run used about 11 Colab compute units.

## Outputs

* `results/eval/summary_seed*.json`: every metric of every method for one split seed
* `results/eval/test_predictions_seed*.csv.gz`: one row per test question
* `results/tables/*.md|csv` and `results/figures/*.png`: the tables and figures of the report
* `results/robustness/` and `results/latency/`: corrupted inputs and latency
* `results/cue/`: the second setting (satellite damage reports)
* `results/passes/*.jsonl.gz`: the per-question records of every LLaVA pass

Unpacked to `results/features/` the pass records let `noise_seeds.py` and `probe_baseline.py` run
without LLaVA. The robustness records go to `results/robustness/` instead. For `evaluate.py` the
CLIP features are needed too. They are not included: `run_clip.py` recomputes them from the photos, slowly on a CPU.

## Second setting: place names and disaster damage

[Chen et al. (2026)](https://doi.org/10.48550/arXiv.2611.38014) showed that naming the place in a request makes multimodal models report
damage that is not in a satellite image. The `cue_*.py` scripts test whether a calibration
against an uninformative grey or noise image removes that prior in LLaVA-1.5. They also run VCD, the
instruction to use only the image and a CLIP classifier as the image-only answer.

343 tiles were scored. The list is in `results/cue/manifest.csv`, and the 17 tiles left out are
in `configs/cue_exclude.txt` with the reason for each. Intact buildings come from 21 disasters.
Eleven are BRIGHT events, and 44 of their tiles show five towns in Turkey before the 2023
earthquake. The other ten are the xBD events, whose tiles after the disaster are the damaged ones.

On intact buildings, naming the true place raised LLaVA-1.5's damage reports from 5 % to 15 %.
That is +10.1 points (95 % CI 2.5 to 18.7, bootstrap over disasters). Subtracting the shift that
the place name causes on a grey image removed this rise. At full strength it also cut the
detection of real damage. With its strength and a threshold learned on the other disasters,
the place stopped mattering (-4.6 points with the true place, +0.5 with another disaster's
place). Detection then stayed near 73 %, but false reports without any cue rose from 5 % to 19 %.
VCD against a grey image or diffusion noise kept the effect (+10.4 and +8.3 points). The CLIP
classifier, trained on the other disasters, had the lowest balanced error of all (0.151).

![Effect of a place name on damage reports for each method, with 95 % intervals](results/figures/fig_cue_effects.png)

The per-record file of this run is not in the repository: `cue_run.py` writes it again in under
30 minutes on an L4. Report tables come from `results/cue/`, and
`python scripts/cue_analyze.py --figure-only results/cue/cue_effects.csv` draws its figure again
on a CPU. Git history keeps the first run of 19 December (134 tiles, four xBD events).

## Reproducibility limits

* Answers are read at the first generated token. So VCD and IP-VCD are applied to that token only.
  For one-word answers this is where the decision is made.
* Every prompt starts with the same system text and the 576 image tokens. This part is run once
  per photo. Its keys and values are then reused for each question about that photo. Two tests
  check on a small model that this gives the same scores as the full prompt. The script
  `scripts/check_prefix_cache.py` repeats the check with LLaVA-1.5 on a GPU: on 96 questions all
  answers stayed the same. Scores are computed in fp16. Tiny floating-point differences can still
  flip an answer whose yes and no scores are almost equal.
* Model weights are pulled from Hugging Face by name (`llava-hf/llava-1.5-7b-hf` and
  `openai/clip-vit-large-patch14-336`). If those repositories change, results can change.
* The VizWiz server and the Hugging Face mirrors are external services.

## Reused code

* `src/retake/noise.py` comes from my research project. That code was adapted from the official
  VCD code (Apache-2.0, see `third_party/VCD_LICENSE`).
* The prompt template and the image-token handling in `src/retake/llava.py` follow
  `src/vcdpope/model.py` of the research project.

## Layout

```
configs/default.yaml       every setting of the pipeline
src/retake/vizwiz.py       download and parsing of VizWiz-FewShot and QualityIssues
src/retake/questions.py    POPE-style questions, splits by photo
src/retake/llava.py        LLaVA-1.5 loading, prompts, next-token scoring with a prompt cache
src/retake/contrast.py     VCD, guided VCD and IP-VCD at the first token
src/retake/passes.py       runs the passes of every question, resumable
src/retake/quality.py      photo-quality estimator on CLIP features
src/retake/decision.py     decision layer and cost rule
src/retake/evaluation.py   metrics of every method on one split
src/retake/robust.py       corrupted, missing and conflicting inputs
src/retake/cuebias.py      second setting (satellite damage reports)
scripts/                   one script per step (see Running)
notebooks/colab_run.ipynb  the full run on Colab
docs/pipeline.png          the diagram above
tests/                     unit tests and an end-to-end run with a tiny model
```

## Citation

```
@misc{aydinli2026retake,
  author = {Yunus Mirhan Aydınlı},
  title  = {Answer or Retake: Quality-Aware Object Presence Answers for Photos Taken by Blind Users},
  year   = {2026},
  note   = {YZM5110 Multimodal Learning, practical project, version 1.0},
  url    = {https://github.com/mirhanayd/yzm5110-answer-or-retake}
}
```

## License

Code: MIT (see `LICENSE`). Data keep their own licenses (see Data).

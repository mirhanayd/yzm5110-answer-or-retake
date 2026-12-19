# Answer or retake: object questions on photos taken by blind users

Practical project for YZM5110 Multimodal Learning. It builds on my research project,
[yzm5110-vcd-pope](https://github.com/mirhanayd/yzm5110-vcd-pope), where I reproduced Visual
Contrastive Decoding (VCD) for LLaVA-1.5 on POPE and found that most of its gain came from a shift
toward "yes".

## The problem

A blind user takes a photo with a phone and asks whether something is in it: "Is my wallet on the
table?" They cannot check the answer themselves, and many of their photos are blurred, too dark or
badly framed. Which mistake hurts more depends on the question. A false "yes" to "is my wallet
here?" sends the user away without the wallet; a false "no" to "is there an obstacle?" is the
dangerous one. A useful system should answer when the photo supports an answer, and otherwise say
"take a new photo" and why.

This repository builds that system and tests it on VizWiz-FewShot (the release now on vizwiz.org:
4,229 photos taken by blind people, 100 annotated object categories), joined with the
VizWiz-QualityIssues labels of the same photos.

## How it works

1. **Question.** POPE-style yes/no questions: for each photo, the annotated categories and as many
   absent ones, sampled at random, by frequency, or by co-occurrence.
2. **Vision-language model.** LLaVA-1.5-7B reads the photo and the question once. Its next-token
   log-probabilities give a yes-minus-no margin.
3. **Photo quality.** A small classifier on CLIP image features predicts the QualityIssues labels
   (blur, too bright, too dark, framing, obstruction, rotation, unrecognizable).
4. **Decision.** A logistic regression combines the margin, the quality scores, their products
   with the margin, and a per-object offset into the probability that the object is in the photo.
   The answer with the lowest expected cost wins: "yes", "no", or "take a new photo" when even the
   cheaper answer is expected to cost more than a retake. The costs of a false yes, a false no and
   a retake are set per use (`configs/default.yaml`, section `costs`).

The comparison methods run in the same harness: regular decoding, VCD at two noise levels, VCD
against a black image, a prompt with an "unknown" option, guided VCD and IP-VCD (Zhang et al.,
2026), a calibrated margin with and without per-object offsets, a hand-tuned quality gate,
perturbation probes in the style of HalluPrism (Prakash et al., 2026), a text-only control with a
black image, and an image-only CLIP classifier.

## Evaluation

| Requirement in the brief | Where |
|---|---|
| Simple reference system | calibrated LLaVA margin (`cal_margin`, `cal_margin_cat`), regular decoding |
| Unimodal alternatives | text only (black image, `text_only`), image only (CLIP, `image_only`) |
| Ablation of the contribution | `ours_no_interaction`, `ours_no_cat`, `ours_plus_contrast`, quality gate |
| Missing, corrupted, conflicting inputs | `scripts/run_robustness.py`: blur, dark, washed out, rotated, covered camera, object covered or out of frame, leading question |
| Quality and resource measurements | `scripts/run_latency.py` (P50 and P95 per decision, peak memory), cost per question, calibration |
| Failure analysis | `scripts/failure_analysis.py` (by flaw, category, object size, negative type) |

Splits are by photo (train 50 %, dev 15 %, test 35 %) and repeated with three split seeds. VCD
noise is repeated with three noise seeds on the test split. Differences against the main method
come with a 95 % interval from a bootstrap over photos.

## Setup

Python 3.10 to 3.13 and a CUDA GPU with at least 16 GB (LLaVA-1.5-7B in fp16 peaks at about
15 GB). On Colab keep the preinstalled torch.

```
pip install -r requirements.txt
python -m pytest -q        # tiny random LLaVA and synthetic photos, CPU, about half a minute
```

The tests download the LLaVA-1.5 tokenizer files (a few MB) from Hugging Face.

## Data

`scripts/prepare_data.py` downloads everything it needs:

* VizWiz-FewShot annotations (`vizwiz.s3.us-east-2.amazonaws.com/annotations.json`),
* VizWiz-QualityIssues annotations (`vizwiz.cs.colorado.edu/VizWiz_final/image_quality/annotations.zip`),
* the photos, read one by one out of the VizWiz `train.zip` and `val.zip`. If the server does not
  allow that, the script downloads the whole archives (about 11 GB in total).

VizWiz data is released under CC BY 4.0 (https://vizwiz.org). The photos are not part of this
repository. The side experiment reads tiles of BRIGHT (Maxar optical images, CC BY-NC 4.0) and xBD
(CC BY-NC-SA 4.0) from their Hugging Face mirrors; they are not redistributed either.

## Running

The notebook `notebooks/colab_run.ipynb` runs everything on Colab and keeps the results in Google
Drive. The same steps from a shell:

```
bash scripts/smoke.sh            # small example: 40 photos, one split seed
bash scripts/run_all.sh          # full run
```

or one by one:

```
python scripts/prepare_data.py          # annotations, photos, questions, splits
python scripts/run_passes.py            # LLaVA passes (GPU, resumable)
python scripts/run_clip.py              # CLIP features (GPU)
python scripts/evaluate.py              # quality estimator, decision layer, metrics (CPU)
python scripts/run_passes.py --tag seeds && python scripts/noise_seeds.py
python scripts/run_passes.py --tag probes && python scripts/probe_baseline.py
python scripts/run_robustness.py        # GPU
python scripts/run_latency.py           # GPU
python scripts/failure_analysis.py
python scripts/make_tables.py           # tables and figures of the report
python scripts/demo_app.py --share      # demo (pip install gradio==4.44.1 first)
```

Every script reads `configs/default.yaml`; override a value with `--set key=value`, for example
`--set work_dir=/content/drive/MyDrive/results batch_size=16`.

## Outputs

* `results/eval/summary_seed*.json`: every metric of every method, per split seed
* `results/eval/test_predictions_seed*.csv.gz`: one row per test question
* `results/tables/*.md|csv` and `results/figures/*.png`: the tables and figures of the report
* `results/robustness/robustness.csv`, `results/latency/latency.json`, `results/cue/*.csv`

The large per-question pass files (`results/features/`) are left out of git.

## Side experiment: place names and disaster damage

Chen et al. (2026) showed that naming the place in a request makes multimodal models report
building damage that is not in a satellite image, and that the effect does not depend on the
image. `scripts/cue_prepare.py`, `cue_run.py` and `cue_analyze.py` test whether a contrast
against an uninformative (grey or noise) image removes that prior in LLaVA-1.5, compared with the
"use only the image" instruction. The images include intact pre-earthquake tiles of Antakya,
Kahramanmaraş, İslahiye, Adıyaman and Gaziantep from BRIGHT.

## Reproducibility limits

* Answers are read at the first generated token, so VCD and IP-VCD are applied to that token only.
  For one-word answers this is where the decision is made.
* Every prompt starts with the same system text and the 576 image tokens, so this part is run once
  per photo and its keys and values are reused for each question about that photo. Two tests check
  on a small model that this gives the same scores as the full prompt, and
  `scripts/check_prefix_cache.py` repeats the check with LLaVA-1.5 on the GPU. Scores are computed
  in fp16, where tiny floating-point differences can still flip an answer whose yes and no scores
  are almost equal.
* Model weights are pulled from Hugging Face by name (`llava-hf/llava-1.5-7b-hf`,
  `openai/clip-vit-large-patch14-336`). If those repositories change, results can change.
* The VizWiz server and the Hugging Face mirrors are external services.

## Reused code

* `src/retake/noise.py` comes from my research project, which adapted it from the official VCD code
  (Apache-2.0, see `third_party/VCD_LICENSE`).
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
src/retake/cuebias.py      side experiment
scripts/                   one script per step (see Running)
notebooks/colab_run.ipynb  the full run on Colab
tests/                     unit tests and an end-to-end run with a tiny model
```

## License

Code: MIT (see `LICENSE`). Data keep their own licenses (see Data).

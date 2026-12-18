"""Configuration: one YAML file plus dotted command-line overrides (key.sub=value)."""
from __future__ import annotations

import os
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]


def _set(d: dict, dotted: str, value) -> None:
    keys = dotted.split(".")
    for k in keys[:-1]:
        d = d.setdefault(k, {})
    d[keys[-1]] = value


def load_config(path: str | os.PathLike = "configs/default.yaml", overrides=()) -> dict:
    path = Path(path)
    if not path.is_absolute():
        path = ROOT / path
    with open(path) as f:
        cfg = yaml.safe_load(f)
    for item in overrides or ():
        key, _, raw = item.partition("=")
        _set(cfg, key.strip(), yaml.safe_load(raw))
    return cfg


def add_config_args(parser) -> None:
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE",
                        help="override config values, e.g. batch_size=4 questions.max_images=50")


def resolve(p: str | os.PathLike) -> Path:
    p = Path(p)
    return p if p.is_absolute() else ROOT / p


class Paths:
    """Every file the pipeline reads or writes, derived from data_dir and work_dir."""

    def __init__(self, cfg: dict):
        self.data = resolve(cfg["data_dir"])
        self.work = resolve(cfg["work_dir"])
        self.images = resolve(cfg["images_dir"]) if cfg.get("images_dir") else self.data / "images"
        self.fewshot_ann = self.data / "fewshot_annotations.json"
        self.quality_dir = self.data / "quality"
        self.questions = self.data / "questions.jsonl"
        self.index = self.data / "index.json"
        self.features = self.work / "features"
        self.clip = self.work / "clip"
        self.quality = self.work / "quality"
        self.eval = self.work / "eval"
        self.robust = self.work / "robustness"
        self.latency = self.work / "latency"
        self.tables = self.work / "tables"
        self.figures = self.work / "figures"
        self.cue = self.work / "cue"

    def passes_file(self, tag: str = "main") -> Path:
        return self.features / f"passes_{tag}.jsonl"

    def make(self) -> "Paths":
        for p in (self.data, self.images, self.quality_dir, self.work, self.features, self.clip,
                  self.quality, self.eval, self.robust, self.latency, self.tables, self.figures, self.cue):
            p.mkdir(parents=True, exist_ok=True)
        return self

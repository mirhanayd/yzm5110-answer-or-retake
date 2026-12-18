"""Shared start-up for the scripts: import path, quiet TensorFlow, config parsing."""
import argparse
import os
import sys

os.environ.setdefault("USE_TF", "0")  # Colab ships TensorFlow; keep transformers from importing it
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from retake.config import Paths, add_config_args, load_config  # noqa: E402


def parse(description: str, extra=None):
    ap = argparse.ArgumentParser(description=description)
    add_config_args(ap)
    if extra:
        extra(ap)
    args = ap.parse_args()
    cfg = load_config(args.config, args.set)
    return args, cfg, Paths(cfg).make()

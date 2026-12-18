#!/usr/bin/env python
"""Score every question with LLaVA-1.5 (all passes in config `passes`). Needs a GPU.

  python scripts/run_passes.py                    # main run, resumable
  python scripts/run_passes.py --tag seeds        # extra VCD noise seeds on the test split
  python scripts/run_passes.py --tag probes       # perturbation probes on the test split
  python scripts/run_passes.py --limit-images 20  # quick check
"""
import json

from _setup import parse

from retake.imageops import load_image
from retake.llava import load_lm
from retake.passes import run_passes
from retake.questions import load_jsonl


def extra(ap):
    ap.add_argument("--tag", default="main", choices=["main", "seeds", "probes"])
    ap.add_argument("--limit-images", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=None)


def main():
    args, cfg, paths = parse(__doc__, extra)
    questions = load_jsonl(paths.questions)
    index = json.loads(paths.index.read_text())
    if args.tag in ("seeds", "probes"):
        split = json.loads((paths.data / "splits.json").read_text())[str(cfg["splits"]["seeds"][0])]
        questions = [q for q in questions if split[str(q["image_id"])] == "test"]
    if args.tag == "seeds":
        passes = ["clean", "guided"]
        for s in cfg["vcd"]["repeat_seeds"]:
            passes += [f"n500_s{s}", f"gn500_s{s}"]
    elif args.tag == "probes":
        passes = list(cfg["probe_passes"])
    else:
        passes = list(cfg["passes"])
    if args.limit_images:
        keep = sorted({q["image_id"] for q in questions})[: args.limit_images]
        questions = [q for q in questions if q["image_id"] in set(keep)]
    images = index["images"]

    def load_fn(q):
        im = images[str(q["image_id"])]
        return load_image(paths.images / q["file"], (im.get("width"), im.get("height")))

    lm = load_lm(cfg["model_id"], cfg["dtype"])
    print("answer tokens:", lm.sets.as_dict())
    meta = run_passes(lm, questions, cfg, paths.passes_file(args.tag), passes, load_fn, args.batch_size)
    print(json.dumps({k: v for k, v in meta.items() if k != "token_sets"}, indent=1))


if __name__ == "__main__":
    main()

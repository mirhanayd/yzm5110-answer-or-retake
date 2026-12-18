#!/usr/bin/env python
"""Download the annotations and the needed photos, then build questions and image splits.

  python scripts/prepare_data.py                         # everything
  python scripts/prepare_data.py --set questions.max_images=60 --skip-extra   # small example
"""
import json
from collections import Counter

from _setup import parse

from retake.questions import build_questions, make_splits, save_jsonl
from retake.vizwiz import (fetch_images, fewshot_index, get_fewshot_annotations, get_quality_annotations,
                           pick_extra_quality_images)


def extra(ap):
    ap.add_argument("--skip-images", action="store_true", help="only annotations, questions and splits")
    ap.add_argument("--skip-extra", action="store_true", help="no extra images for the quality estimator")


def main():
    args, cfg, paths = parse(__doc__, extra)
    ann = get_fewshot_annotations(paths.fewshot_ann)
    index = fewshot_index(ann)
    quality = get_quality_annotations(paths.quality_dir)
    ids_q = [int(i) for i, im in index["images"].items() if im["file"] in quality and im["present"]]
    print(f"FewShot: {len(index['images'])} images, {len(index['categories'])} categories; "
          f"{len(ids_q)} have quality labels; quality labels for {len(quality)} images in total")
    max_images = cfg["questions"].get("max_images")
    if max_images:
        import random

        random.Random(cfg["questions"]["seed"]).shuffle(ids_q)
        ids_q = sorted(ids_q[: int(max_images)])
    questions = build_questions(index, cfg, keep_image_ids=ids_q)
    save_jsonl(questions, paths.questions)
    paths.index.write_text(json.dumps(index))
    used = sorted({q["image_id"] for q in questions})
    splits = {str(s): {str(i): v for i, v in make_splits(used, s, cfg["splits"]["fractions"]).items()}
              for s in cfg["splits"]["seeds"]}
    (paths.data / "splits.json").write_text(json.dumps(splits))
    c = Counter(q["neg_type"] for q in questions)
    print(f"{len(questions)} questions on {len(used)} images: {dict(c)}")

    files = sorted({q["file"] for q in questions})
    extra_files = []
    if not args.skip_extra and cfg["quality"]["extra_train_images"]:
        extra_files = pick_extra_quality_images(quality, set(f["file"] for f in index["images"].values()),
                                                int(cfg["quality"]["extra_train_images"]), seed=0)
    (paths.data / "extra_quality_files.json").write_text(json.dumps(extra_files))
    if not args.skip_images:
        missing = fetch_images(files + extra_files, paths.images, cfg["images"]["fetch"], cfg["images"]["threads"])
        if missing:
            print(f"WARNING: {len(missing)} images missing, e.g. {missing[:3]}")
        else:
            print(f"all {len(files) + len(extra_files)} images present in {paths.images}")


if __name__ == "__main__":
    main()

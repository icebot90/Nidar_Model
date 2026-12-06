"""
Prepare the mannequin + human dataset (single class: person) for D-FINE.

- Re-splits train/val by SOURCE image: every augmented copy (from augmentation_log.csv)
  stays in the same split as its original, so validation never sees near-duplicates of
  training images.
- Moves ~val_frac of source groups from train into val (kept alongside the original val images).
- Converts formats PIL may not read (.avif, .webp) to .jpg.
- Remaps category ids to contiguous 0-based ids (D-FINE uses category_id directly as the
  class index when remap_mscoco_category=False, so with num_classes=1 the id must be 0).
- Writes <out>/{train,val,test}/ with images + _annotations.coco.json.

Usage:
    python tools/dataset/prepare_manikins.py --src ../manikins_split --out ../manikins_dfine
"""

import argparse
import csv
import json
import os
import random
import shutil
from collections import defaultdict

from PIL import Image

CONVERT_EXTS = {".avif", ".webp"}


def load_coco(path):
    with open(path) as f:
        return json.load(f)


def open_image(path):
    try:
        return Image.open(path)
    except Exception:
        try:
            import pillow_avif  # noqa: F401  (registers AVIF with PIL)
        except ImportError:
            pass
        return Image.open(path)


def remap_categories(categories):
    """Return (0-based categories, old_id -> new_id map)."""
    old_ids = sorted(c["id"] for c in categories)
    id_map = {old: new for new, old in enumerate(old_ids)}
    new_cats = [dict(c, id=id_map[c["id"]]) for c in sorted(categories, key=lambda c: c["id"])]
    return new_cats, id_map


def export_split(name, items, categories, src_dir_of, out_root, id_map):
    """items: list of (image_dict, [annotation_dicts], split_dir_name_of_origin)."""
    out_dir = os.path.join(out_root, name)
    os.makedirs(out_dir, exist_ok=True)
    images, annotations = [], []
    ann_id = 1
    used_names = set()
    for img_id, (img, anns, origin) in enumerate(items, start=1):
        src_path = os.path.join(src_dir_of[origin], img["file_name"])
        stem, ext = os.path.splitext(img["file_name"])
        out_name = img["file_name"]
        if ext.lower() in CONVERT_EXTS:
            out_name = stem + ".jpg"
        if out_name in used_names:  # avoid collisions when merging splits
            out_name = f"{origin}_{out_name}"
        used_names.add(out_name)
        dst_path = os.path.join(out_dir, out_name)

        if ext.lower() in CONVERT_EXTS:
            im = open_image(src_path).convert("RGB")
            im.save(dst_path, quality=95)
            w, h = im.size
        else:
            shutil.copy2(src_path, dst_path)
            w, h = img["width"], img["height"]

        images.append({"id": img_id, "file_name": out_name, "width": w, "height": h})
        for a in anns:
            a = dict(a)
            a["id"] = ann_id
            a["image_id"] = img_id
            a["category_id"] = id_map[a["category_id"]]
            ann_id += 1
            annotations.append(a)

    coco = {"images": images, "annotations": annotations, "categories": categories}
    with open(os.path.join(out_dir, "_annotations.coco.json"), "w") as f:
        json.dump(coco, f)

    # verify every image opens
    bad = []
    for im in images:
        try:
            with Image.open(os.path.join(out_dir, im["file_name"])) as x:
                x.verify()
        except Exception as e:
            bad.append((im["file_name"], str(e)))
    print(f"[{name}] images={len(images)} annotations={len(annotations)} unreadable={len(bad)}")
    for b in bad[:10]:
        print("   BAD:", b)
    return len(bad)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="manikins_split folder")
    ap.add_argument("--out", required=True, help="output folder")
    ap.add_argument("--val-frac", type=float, default=0.10, help="fraction of train SOURCE groups moved to val")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    if os.path.exists(args.out):
        raise SystemExit(f"{args.out} already exists; remove it first to regenerate.")

    src_dir_of = {s: os.path.join(args.src, s) for s in ("train", "valid", "test")}
    coco = {s: load_coco(os.path.join(d, "_annotations.coco.json")) for s, d in src_dir_of.items()}
    categories, id_map = remap_categories(coco["train"]["categories"])
    print(f"categories (0-based): {categories}")

    def items_of(split):
        anns_by_img = defaultdict(list)
        for a in coco[split]["annotations"]:
            anns_by_img[a["image_id"]].append(a)
        return [(img, anns_by_img[img["id"]], split) for img in coco[split]["images"]]

    # group train images by their source (original) image
    log = {}
    with open(os.path.join(args.src, "augmentation_log.csv")) as f:
        for row in csv.DictReader(f):
            log[row["file"]] = row["source_image"]
    groups = defaultdict(list)
    for it in items_of("train"):
        groups[log.get(it[0]["file_name"], it[0]["file_name"])].append(it)

    sources = sorted(groups)
    random.Random(args.seed).shuffle(sources)
    n_val = max(1, round(len(sources) * args.val_frac))
    val_sources = set(sources[:n_val])

    train_items = [it for s in sources if s not in val_sources for it in groups[s]]
    val_items = items_of("valid") + [it for s in sorted(val_sources) for it in groups[s]]
    test_items = items_of("test")

    print(f"source groups: {len(sources)} total, {n_val} moved to val")
    bad = 0
    bad += export_split("train", train_items, categories, src_dir_of, args.out, id_map)
    bad += export_split("val", val_items, categories, src_dir_of, args.out, id_map)
    bad += export_split("test", test_items, categories, src_dir_of, args.out, id_map)
    if bad:
        raise SystemExit(f"{bad} unreadable images; fix before training.")


if __name__ == "__main__":
    main()

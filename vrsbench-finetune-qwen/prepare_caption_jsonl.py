import argparse
import json
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser(description="Create a caption-only JSONL file from VRSBench annotations.")
    parser.add_argument("--annotations_dir", type=str, required=True, help="Directory with per-image annotation JSON files.")
    parser.add_argument("--images_dir", type=str, required=True, help="Directory containing the corresponding images.")
    parser.add_argument("--output", type=str, required=True, help="Destination JSONL path (each line has image/text).")
    parser.add_argument("--limit", type=int, default=None, help="Optional limit on number of samples to export.")
    return parser.parse_args()


def main():
    args = parse_args()

    annotations_root = Path(args.annotations_dir)
    images_root = Path(args.images_dir)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    annotation_files = sorted(annotations_root.glob("*.json"))
    if not annotation_files:
        raise FileNotFoundError(f"No annotation JSON files found in {annotations_root}")

    written = 0
    with output_path.open("w", encoding="utf-8") as writer:
        for ann_path in annotation_files:
            if args.limit is not None and written >= args.limit:
                break

            try:
                data = json.loads(ann_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                continue

            caption = (data.get("caption") or "").strip()
            image_name = data.get("image")
            if not caption or not image_name:
                continue

            image_path = images_root / image_name
            if not image_path.exists():
                # fall back to annotation sibling if images_dir already contains split folder
                alt_path = annotations_root / image_name
                if alt_path.exists():
                    image_path = alt_path
                else:
                    continue

            record = {"image": str(image_path.resolve()), "text": caption}
            writer.write(json.dumps(record, ensure_ascii=False) + "\n")
            written += 1

    if written == 0:
        raise RuntimeError("No samples were written; check paths and annotation files.")

    print(f"Wrote {written} caption samples to {output_path}")


if __name__ == "__main__":
    main()

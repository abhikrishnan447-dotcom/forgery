"""Build a two-class manifest from the DEFACTO source-ID report."""

import argparse
import csv
import re
from pathlib import Path


SAFE_STEM = re.compile(r"^[A-Za-z0-9_-]+$")


def _within_root(root, relative_path):
    candidate = (root / relative_path).resolve()
    try:
        candidate.relative_to(root.resolve())
    except ValueError as error:
        raise ValueError("A source path in the source list escapes the COCO root.") from error
    return candidate


def build_manifest(images_root, annotations_root, coco_root, source_list, output):
    """Write one clean source row and one row per forged variant, without opening graphs."""
    image_directory = Path(images_root) / "img"
    mask_directory = Path(annotations_root) / "probe_mask"
    source_root = Path(coco_root)
    for directory in (image_directory, mask_directory):
        if not directory.is_dir():
            raise FileNotFoundError(f"Required dataset folder not found: {directory}")

    source_list = Path(source_list)
    if not source_list.is_file():
        raise FileNotFoundError(f"DEFACTO source-ID list not found: {source_list}")

    with source_list.open("r", encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        required_columns = {"image_id", "coco_relative_path", "graph_stems"}
        if not reader.fieldnames or not required_columns.issubset(reader.fieldnames):
            raise ValueError(
                "Source list must contain image_id, coco_relative_path, and graph_stems columns. "
                "Regenerate it with list_defacto_copymove_sources."
            )
        source_rows = list(reader)

    if not source_rows:
        raise ValueError(f"No source IDs found in {source_list}.")

    expected_originals = source_root / "MSCOCO" / "images" / "train2017"
    if not expected_originals.is_dir():
        examples = ", ".join(row["filename"] for row in source_rows[:5])
        raise FileNotFoundError(
            f"All {len(source_rows)} COCO originals are unavailable because the required folder "
            f"does not exist: {expected_originals}. No partial manifest was written. "
            f"Example missing filenames: {examples}"
        )

    rows = []
    missing = []
    source_count = 0
    forged_count = 0
    seen_ids = set()
    for source_row in source_rows:
        image_id = source_row["image_id"]
        relative_source = source_row["coco_relative_path"]
        if not image_id.isdigit() or image_id in seen_ids:
            raise ValueError(f"Invalid or duplicate COCO image ID in source list: {image_id!r}")
        seen_ids.add(image_id)

        source_relative_path = Path(relative_source)
        if (
            source_relative_path.parts[:3] != ("MSCOCO", "images", "train2017")
            or len(source_relative_path.parts) != 4
            or source_relative_path.name != f"{image_id}.jpg"
        ):
            raise ValueError(f"Unexpected COCO source path for ID {image_id}: {relative_source}")

        original = _within_root(source_root, source_relative_path)
        stems = [stem for stem in source_row["graph_stems"].split(";") if stem]
        if not stems:
            missing.append((image_id, "source list has no associated copy-move graph stems"))
            continue
        if not original.is_file():
            missing.append((image_id, f"original COCO image missing: {relative_source}"))
            continue

        sample_paths = []
        for stem in stems:
            if not SAFE_STEM.fullmatch(stem):
                raise ValueError(f"Unsafe graph stem in source list: {stem!r}")
            image_path = image_directory / f"{stem}.tif"
            mask_path = mask_directory / f"{stem}.jpg"
            if not image_path.is_file():
                missing.append((stem, f"forged copy-move image missing: {image_path.name}"))
            elif not mask_path.is_file():
                missing.append((stem, f"probe mask missing: {mask_path.name}"))
            else:
                sample_paths.append((image_path, mask_path))

        if len(sample_paths) != len(stems):
            continue

        source_count += 1
        source_group = image_id
        rows.append({
            "image_path": str(original),
            "mask_path": "",
            "label": "original",
            "source_group": source_group,
            "split": "",
        })
        for image_path, mask_path in sample_paths:
            rows.append({
                "image_path": str(image_path.resolve()),
                "mask_path": str(mask_path.resolve()),
                "label": "copy_move",
                "source_group": source_group,
                "split": "",
            })
            forged_count += 1
    if missing:
        examples = "\n".join(f"  {item}: {reason}" for item, reason in missing[:8])
        raise FileNotFoundError(
            f"{len(missing)} required source or DEFACTO files are unavailable. "
            "No partial manifest was written. Download the matching originals and verify "
            f"the image/mask files. Examples:\n{examples}"
        )

    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["image_path", "mask_path", "label", "source_group", "split"]
    with output.open("w", encoding="utf-8", newline="") as destination:
        writer = csv.DictWriter(destination, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return source_count, forged_count, output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images-root", type=Path, required=True, help="copymove_img directory")
    parser.add_argument("--annotations-root", type=Path, required=True, help="copymove_annotations directory")
    parser.add_argument(
        "--coco-root", type=Path, required=True,
        help="Folder that contains the MSCOCO/ directory referenced in the source list",
    )
    parser.add_argument("--source-list", type=Path, required=True, help="CSV from list_defacto_copymove_sources")
    parser.add_argument("--output", type=Path, required=True, help="Output manifest CSV")
    args = parser.parse_args()
    sources, forged, output = build_manifest(
        args.images_root, args.annotations_root, args.coco_root, args.source_list, args.output
    )
    print(f"Wrote {sources} original rows and {forged} copy-move rows ({sources + forged} total) to {output}")


if __name__ == "__main__":
    main()

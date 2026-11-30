"""List the unique MSCOCO source images referenced by DEFACTO copy-move graphs."""

import argparse
import csv
import json
import os
from collections import defaultdict
from pathlib import Path


EXPECTED_PREFIX = "MSCOCO/images/train2017/"


def list_sources(annotations_root, coco_root, output):
    graph_directory = Path(annotations_root) / "graph"
    if not graph_directory.is_dir():
        raise FileNotFoundError(f"DEFACTO graph folder not found: {graph_directory}")

    usage = defaultdict(list)
    graph_paths = []
    with os.scandir(graph_directory) as entries:
        for entry in entries:
            if not entry.is_file() or not entry.name.lower().endswith(".json"):
                continue
            graph_path = Path(entry.path)
            graph_paths.append(graph_path)
            image_id = graph_path.stem.rsplit("_", 1)[-1]
            if not image_id.isdigit():
                raise ValueError(f"Could not parse numeric COCO image ID from {entry.name}")
            usage[f"{EXPECTED_PREFIX}{image_id}.jpg"].append(graph_path.stem)

    if not usage:
        raise ValueError("No COCO source image paths were found in the graph files.")

    # Verify the filename-to-source-ID convention against a small sample only.
    for graph_path in sorted(graph_paths)[:12]:
        with graph_path.open("r", encoding="utf-8-sig") as source:
            graph = json.load(source)
        ground_truth = next(
            (node for node in graph if node.get("Name", "").casefold() == "ground truth"),
            None,
        )
        expected = (ground_truth or {}).get("Property", {}).get("Path", "").replace("\\", "/")
        if expected not in usage or Path(expected).stem != graph_path.stem.rsplit("_", 1)[-1]:
            raise ValueError(f"Graph metadata ID does not match the graph filename: {graph_path.name}")

    root = Path(coco_root)
    source_directory = root / Path(EXPECTED_PREFIX)
    directory_present = source_directory.is_dir()
    missing = [path for path in sorted(usage) if not (root / Path(path)).is_file()] if directory_present else sorted(usage)

    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="") as destination:
        writer = csv.DictWriter(
            destination,
                fieldnames=["image_id", "filename", "coco_relative_path", "graph_stems", "copy_move_samples", "missing"],
        )
        writer.writeheader()
        for relative_path in sorted(usage):
            filename = relative_path.rsplit("/", 1)[-1]
            absolute = root / Path(relative_path)
            writer.writerow({
                "image_id": Path(filename).stem,
                "filename": filename,
                "coco_relative_path": relative_path,
                "graph_stems": ";".join(sorted(usage[relative_path])),
                "copy_move_samples": len(usage[relative_path]),
                "missing": not (directory_present and absolute.is_file()),
            })

    return len(graph_paths), len(usage), len(missing), output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations-root", type=Path, required=True)
    parser.add_argument("--coco-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    graphs, unique_sources, missing, output = list_sources(
        args.annotations_root, args.coco_root, args.output
    )
    print(f"Parsed graph JSON files: {graphs}")
    print(f"Unique original COCO images referenced: {unique_sources}")
    print(f"Missing original COCO images: {missing}")
    print(f"Wrote source ID list: {output}")


if __name__ == "__main__":
    main()

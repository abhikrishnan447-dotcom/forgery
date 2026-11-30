"""Extract only the COCO train2017 originals listed by the DEFACTO source report."""

import argparse
import csv
import shutil
import zipfile
from pathlib import Path


def extract_sources(zip_path, source_list, output_root):
    zip_path = Path(zip_path)
    output_root = Path(output_root)
    with Path(source_list).open("r", encoding="utf-8-sig", newline="") as source:
        rows = list(csv.DictReader(source))
    if not rows:
        raise ValueError("The source list is empty.")

    members = []
    missing_members = []
    with zipfile.ZipFile(zip_path) as archive:
        for row in rows:
            relative = Path(row["coco_relative_path"])
            if relative.parts[:2] != ("MSCOCO", "images") or len(relative.parts) != 4:
                raise ValueError(f"Unexpected COCO output path: {relative}")
            member_name = Path(*relative.parts[2:]).as_posix()
            try:
                info = archive.getinfo(member_name)
            except KeyError:
                missing_members.append(member_name)
                continue
            members.append((relative, member_name, info))

        if missing_members:
            preview = ", ".join(missing_members[:5])
            raise FileNotFoundError(
                f"{len(missing_members)} requested image(s) are absent from the archive. Examples: {preview}"
            )

        extracted_bytes = sum(info.file_size for _, _, info in members)
        output_root.mkdir(parents=True, exist_ok=True)
        free_bytes = shutil.disk_usage(output_root).free
        safety_bytes = max(256 * 1024 * 1024, extracted_bytes // 20)
        if free_bytes < extracted_bytes + safety_bytes:
            raise OSError(
                f"Not enough free space: need at least {extracted_bytes + safety_bytes} bytes "
                f"for selected images and margin; available {free_bytes} bytes."
            )

        for relative, member_name, _ in members:
            destination = output_root / relative
            if destination.is_file():
                continue
            destination.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(member_name) as input_file, destination.open("wb") as output_file:
                shutil.copyfileobj(input_file, output_file)

    return len(members), extracted_bytes, zip_path.stat().st_size


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zip", type=Path, required=True, help="Official COCO train2017.zip")
    parser.add_argument("--source-list", type=Path, required=True, help="CSV from list_defacto_copymove_sources")
    parser.add_argument("--output-root", type=Path, required=True, help="Parent folder for MSCOCO/images/train2017")
    args = parser.parse_args()
    count, extracted_bytes, zip_bytes = extract_sources(args.zip, args.source_list, args.output_root)
    print(f"Selected source images: {count}")
    print(f"ZIP size: {zip_bytes} bytes")
    print(f"Exact selected-image extraction size: {extracted_bytes} bytes")
    print(f"Sources placed under: {args.output_root / 'MSCOCO' / 'images' / 'train2017'}")


if __name__ == "__main__":
    main()

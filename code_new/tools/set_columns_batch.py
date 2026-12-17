#!/usr/bin/env python3
"""
Set valid_image in specific label files to values from a dictionary.
Files not in the dictionary are left untouched.

Edit UPDATES below, then run:
  python set_valid_image.py FOLDER
  python set_valid_image.py FOLDER --dry-run     (show changes, write nothing)

Keys can be written with or without ".csv":
  "360_right_0.png" and "360_right_0.png.csv" both work.
"""

import argparse
import csv
import sys
from pathlib import Path

# ---- EDIT THIS -------------------------------------------------------------
UPDATES = {
    "77_left_0.png": 0.4,
    "163_left_0.png": 0.4,
    "278_left_0.png": 0.9,
    "471_left_0.png": 0.7,
    "509_right_0.png": 0.9,
    "728_right_0.png": 0.95,
    "733_left_1.png": 0.5,
    "737_right_1.png": 0.45,
    "756_left_0.png": 0.8,
    "858_left_0.png": 0.5,
    "1056_left_1.png": 0.5,
    "1150_right_1.png": 0.5,
    "1271_right_0.png": 0.3,
    "1349_left_0.png": 0.2,
    "1349_left_1.png": 0.4,
    "1426_left_0.png": 0.5,
    "1465_left_0.png": 0.6,
    "1520_left_0.png": 0.9,
    "1533_right_1.png": 0.2,
    "1556_left_1.png": 0.3,
    "1560_right_0.png": 0.4,
    "1572_right_1.png": 0.5,
    "1601_left_1.png": 0.5,
    "1605_left_1.png": 0.2,
    "1617_right_0.png": 0.7,
    "1643_left_1.png": 0.4,
    "1644_right_1.png": 0.8,
    "2473_left_0.png": 0.7,
    "2845_right_0.png": 0.6,
    "2908_right_1.png": 0.3,
    "2931_right_1.png": 0.6,
    "2967_right_0.png": 0.5,
    "3363_left_0.png": 0.8,
    "4403_right_0.png": 0.5,
}
COLUMN = "valid_image"
# ----------------------------------------------------------------------------


def main():
    parser = argparse.ArgumentParser(description="Set valid_image for listed files.")
    parser.add_argument("folder", type=Path, help="folder with the .csv label files")
    parser.add_argument("--dry-run", action="store_true", help="show changes without saving")
    args = parser.parse_args()

    if not args.folder.is_dir():
        sys.exit(f"Folder not found: {args.folder}")

    changed, missing = 0, []
    for key, new_value in UPDATES.items():
        name = key if key.endswith(".csv") else key + ".csv"
        path = args.folder / name
        if not path.is_file():
            print(f"MISSING {name}")
            missing.append(name)
            continue

        with path.open(newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            fieldnames = reader.fieldnames
            rows = list(reader)

        if not fieldnames or COLUMN not in fieldnames:
            print(f"ERROR  {name}: no '{COLUMN}' column")
            continue

        new_text = str(float(new_value))     # keeps the "1.0" style
        old_values = [row[COLUMN] for row in rows]
        for row in rows:
            row[COLUMN] = new_text

        if not args.dry_run:
            with path.open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=fieldnames, lineterminator="\n")
                writer.writeheader()
                writer.writerows(rows)

        verb = "WOULD SET" if args.dry_run else "SET"
        print(f"{verb}  {name}: {COLUMN} {', '.join(old_values)} -> {new_text}")
        changed += 1

    print(f"\n{'Would change' if args.dry_run else 'Changed'}: {changed}, missing: {len(missing)}")


if __name__ == "__main__":
    main()
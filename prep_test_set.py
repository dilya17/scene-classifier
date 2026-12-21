# prep_test_set.py
# Prepares my phone photos for the GitHub repo.
#
# For every photo it:
#   1. fixes the rotation (phones store it separately),
#   2. makes it smaller (longest side 1600 px),
#   3. saves it as JPEG WITHOUT metadata (so no GPS location),
#   4. renames it to class_001.jpg, class_002.jpg, ...
# Then it writes photos.csv and looks for duplicate photos.
#
# How to run (from the repo folder):
#   pip3 install pillow pillow-heif imagehash
#   python3 prep_test_set.py --src ~/Desktop/project_photos/test_set --dst test_set

import argparse
import csv
from pathlib import Path

from PIL import Image, ImageOps
import imagehash
import pillow_heif

pillow_heif.register_heif_opener()  # lets Pillow open iPhone .HEIC files

# Folder names -> class names (my "water" = Intel's "sea")
CLASSES = {
    "buildings": "buildings",
    "street": "street",
    "forest": "forest",
    "mountain": "mountain",
    "mountains": "mountain",
    "glacier": "glacier",
    "water": "water",
}

parser = argparse.ArgumentParser()
parser.add_argument("--src", required=True, help="folder with exported photos")
parser.add_argument("--dst", default="test_set", help="output folder")
args = parser.parse_args()

src = Path(args.src).expanduser()
dst = Path(args.dst).expanduser()

rows = []      # one row per photo for photos.csv
hashes = []    # (file name, image fingerprint) for the duplicate check

for folder in sorted(src.iterdir()):
    if not folder.is_dir():
        continue
    label = CLASSES.get(folder.name.lower())
    if label is None:
        print("Skipping folder:", folder.name)
        continue

    (dst / label).mkdir(parents=True, exist_ok=True)
    number = len(list((dst / label).glob("*.jpg")))  # continue numbering if folder exists

    for photo in sorted(folder.iterdir()):
        if photo.suffix.lower() not in [".jpg", ".jpeg", ".png", ".heic"]:
            continue

        img = Image.open(photo)
        img = ImageOps.exif_transpose(img).convert("RGB")
        img.thumbnail((1600, 1600))

        number += 1
        new_name = f"{label}_{number:03d}.jpg"
        img.save(dst / label / new_name, quality=90)  # no exif -> metadata removed

        hashes.append((f"{label}/{new_name}", imagehash.phash(img)))
        rows.append({
            "filename": f"{label}/{new_name}",
            "class": label,
            "original_name": photo.name,
            "place_id": "",
            "blurred": "",
        })

# Save the table
with open(dst / "photos.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)

# Counts per class
print("\nPhotos per class:")
for label in sorted(set(r["class"] for r in rows)):
    print(f"  {label:10} {sum(r['class'] == label for r in rows)}")
print(f"  {'TOTAL':10} {len(rows)}")

# Duplicate check: similar images have similar fingerprints
print("\nPossible duplicates (check these by eye):")
found = False
for i in range(len(hashes)):
    for j in range(i + 1, len(hashes)):
        difference = hashes[i][1] - hashes[j][1]
        if difference <= 6:
            print(f"  {hashes[i][0]}  <->  {hashes[j][0]}  (difference {difference})")
            found = True
if not found:
    print("  none")

print("\nDone.")

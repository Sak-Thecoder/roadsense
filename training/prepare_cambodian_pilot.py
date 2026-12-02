"""Prepare the confirmed Cambodian photos for a two-session local pilot."""

import argparse  # read command-line options
import csv  # read and write CSV files
import json  # read the JSON metadata column
from collections import Counter, defaultdict  # counting, and dictionaries of lists
from datetime import datetime  # read the EXIF date
from pathlib import Path  # file paths that work on every OS

# pilot marker and manifest checks
from training.preprocess import PILOT_SCOPE, candidates, group_keys


def pilot_rows(manifest):
    """Keep the 50 permitted self-collected Cambodian photos and split them by capture date.

    Photos from the first date become "train", photos from the second date "test".
    Splitting by date (instead of randomly) prevents near-identical shots taken
    minutes apart from ending up on both sides.
    """
    with manifest.open(newline="", encoding="utf-8-sig") as file:
        rows = list(csv.DictReader(file))  # every row of the audit CSV
    by_date = defaultdict(list)  # capture date -> rows
    for row in rows:  # check every row
        if row["source"] != "RoadSense_Cambodian":  # not one of our Cambodian photos
            continue  # skip it
        origin = json.loads(row["source_metadata"])  # where the photo came from
        # not taken by us, or no permission
        if origin.get("source") != "self_collected" or row["permission_status"] != "confirmed":
            continue  # skip it
        # label not reviewed, or a near-duplicate found
        if row["label_status"] != "reviewed" or row.get("duplicate_group"):
            # stop and ask for a review
            raise ValueError(f"Review or perceptual match needs attention: {row['image_id']}")
        # EXIF stores the camera time as "YYYY:MM:DD HH:MM:SS".
        captured_at = datetime.strptime(origin["exif_datetime"], "%Y:%m:%d %H:%M:%S")
        capture_date = captured_at.date().isoformat()  # e.g. '2026-11-05'
        # file name must start with the same date
        if not Path(row["archive_member"]).name.startswith(captured_at.strftime("%Y%m%d_")):
            # stop if they disagree
            raise ValueError(f"Filename disagrees with capture date: {row['image_id']}")
        by_date[capture_date].append(  # add the row to its date
            dict(
                row,
                # all photos from one date form one group
                capture_group=f"cambodian-camera-date:{capture_date}",
                eligible="True",  # allowed in training
                exclusion_reasons="",  # no exclusion reasons
                # explains how the group was made
                capture_group_basis="EXIF date; geographic independence unverified",
                pilot_scope=PILOT_SCOPE,  # marks the row as a pilot row
            )
        )
    # need exactly 2 dates and 50 photos
    if len(by_date) != 2 or sum(map(len, by_date.values())) != 50:
        # stop with a message
        raise ValueError("Expected the 50 authorized photos and two documented capture dates.")
    owners = {}  # group key -> split that used it
    output = []  # the rows to write
    # Earlier date -> train, later date -> test.
    for split, date in zip(("train", "test"), sorted(by_date)):
        # photos of that date, in ID order
        for row in sorted(by_date[date], key=lambda item: item["image_id"]):
            for key in group_keys(row):  # scene, exact file and near-duplicate keys
                if owners.setdefault(key, split) != split:  # the same key in both dates
                    # stop with a message
                    raise ValueError(f"Capture or duplicate group overlaps dates: {key}")
            output.append(dict(row, split=split))  # add the row with its split
    return output  # rows with a split column


def main():
    parser = argparse.ArgumentParser(description=__doc__)  # command-line options
    parser.add_argument("--manifest", type=Path, required=True)  # input audit CSV
    parser.add_argument("--output", type=Path, required=True)  # output pilot CSV
    args = parser.parse_args()  # read the options
    rows = pilot_rows(args.manifest)  # build the pilot rows
    args.output.parent.mkdir(parents=True, exist_ok=True)  # create the output folder
    # 'x' = fail instead of overwriting
    with args.output.open("x", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))  # CSV writer using the row's columns
        writer.writeheader()  # write the column names
        writer.writerows(rows)  # write every row
    # Re-read the written file with the normal checks to make sure it is valid.
    candidates(args.output)
    # show photos per split and grade
    print(Counter((row["split"], row["verified_quality_label"]) for row in rows))


if __name__ == "__main__":
    main()  # build the pilot manifest

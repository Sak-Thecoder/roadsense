"""Prepare an auditable road-quality split and record explicit StreetSurfaceVis approval.

Two sub-commands:
  prepare  - filter the audited images, remove duplicates, group photos taken close
             together (in place or time), and propose train/validation/test splits.
             Nothing is eligible for training yet.
  approve  - after a human has reviewed the label mapping and usage rights, mark the
             proposal as approved so training scripts can use it.
"""

import argparse  # read command-line options
import csv  # read and write CSV files
import hashlib  # SHA-256 checksums
import json  # read and write JSON
from collections import Counter, defaultdict  # counting, and dictionaries of lists
from contextlib import ExitStack  # open many ZIP files and close them all at the end
from io import StringIO  # read CSV text from memory
from pathlib import Path  # file paths that work on every OS
from zipfile import ZipFile  # read images inside ZIP files

import numpy as np  # NumPy: fast arrays of numbers
from scipy.spatial import cKDTree  # k-d tree: fast search for nearby points

from backend.app.preprocess import CLASSES  # Good, Moderate, Poor
from roadsense.audit import group_duplicates  # near-duplicate grouping from the audit tool
from training.prepare_manifest import make_splits  # the class-balanced split algorithm
from training.preprocess import validate_partitions  # the split safety checks

STREET = "streetSurfaceVis"  # source name used in the audit
CAMBODIA = "RoadSense_Cambodian"  # source name of our Cambodian photos
# StreetSurfaceVis uses 5 quality levels; we merge them into our 3 grades.
MAPPING = {
    "excellent": "Good",
    "good": "Good",
    "intermediate": "Moderate",
    "bad": "Poor",
    "very_bad": "Poor",
}
# surface types in StreetSurfaceVis
SURFACES = ("asphalt", "concrete", "paving_stones", "sett", "unpaved")
VERSION = "https://doi.org/10.5281/zenodo.11449977"  # dataset version (DOI link)
LICENSE = "https://creativecommons.org/licenses/by-sa/4.0/"  # dataset licence
EARTH_RADIUS_M = 6_371_000  # average Earth radius in metres
# Photos closer than 400 m, or taken by the same person less than 60 s apart, count as one scene.
GEOGRAPHIC_DISTANCE_M = 400  # 400 metres
SESSION_GAP_MS = 60_000  # 60 seconds, in milliseconds
PENDING = "street_mapping_scope_and_usage_review_pending"  # marks rows waiting for human approval


def read_rows(path):
    """Read a CSV file into a list of dictionaries (one per row)."""
    with path.open(newline="", encoding="utf-8-sig") as file:  # utf-8-sig also handles Excel's BOM
        return list(csv.DictReader(file))  # one dictionary per row


def write_rows(path, rows):
    """Write rows to a new CSV file (mode "x" refuses to overwrite an existing file)."""
    with path.open("x", newline="", encoding="utf-8") as file:  # 'x' = fail instead of overwriting
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))  # CSV writer using the row's columns
        writer.writeheader()  # write the column names
        writer.writerows(rows)  # write every row


def sha256(path):
    with path.open("rb") as file:  # open the file in binary mode
        return hashlib.file_digest(file, "sha256").hexdigest()  # SHA-256 as hex text


def verify_image_hashes(rows):
    """Re-check every image's SHA-256 so the files are exactly the ones that were audited."""
    # ExitStack keeps every opened ZIP archive open until the end, then closes them all.
    with ExitStack() as stack:
        archives = {}  # ZIP path -> opened ZIP file
        for row in rows:  # check every image
            path = Path(row["image_path"])  # the image file or its ZIP
            if row["archive_member"]:  # the image is inside a ZIP
                if path not in archives:  # ZIP not opened yet
                    # open it once and keep it open
                    archives[path] = stack.enter_context(ZipFile(path))
                # hash the image bytes from the ZIP
                digest = hashlib.sha256(archives[path].read(row["archive_member"])).hexdigest()
            else:  # a normal file on disk
                digest = sha256(path)  # hash the file
            if (
                digest != row["sha256"]
                or row["read_status"] != "readable"
                or len(row["dhash"]) != 16
            ):  # dhash = 64-bit perceptual hash stored as 16 hex characters
                # stop: the file or its record changed
                raise ValueError(f"Re-audit image bytes or metadata for {row['image_id']}.")


def street_metadata(rows, csv_path):
    """Copy surface type, GPS position, capture time, original rating and licence info from the
    official StreetSurfaceVis CSV onto each row, after checking the two match one-to-one."""
    source_rows = read_rows(csv_path)  # rows of the official CSV
    by_id = {r["mapillary_image_id"]: r for r in source_rows}  # image ID -> official row
    # IDs must match exactly, with no repeats
    if len(by_id) != len(source_rows) or set(by_id) != {r["original_id"] for r in rows}:
        # stop with a message
        raise ValueError("StreetSurfaceVis image IDs and source CSV do not match one-to-one.")
    for row in rows:  # update every audited photo
        identifier = row["original_id"]  # the photo's Mapillary ID
        metadata = by_id[identifier]  # its official metadata
        if (
            json.loads(row["source_metadata"]) != metadata
            or Path(row["image_path"]).stem != identifier
        ):
            # stop with a message
            raise ValueError(f"StreetSurfaceVis source metadata changed for {identifier}.")
        contributor = metadata["user_name"]  # photographer's user name
        row.update(  # add the official fields to the row
            # the authors' train/test flag
            original_split={"True": "train", "False": "test"}[metadata["train"]],
            country="Germany (author dataset area)",  # where the photos were taken
            surface_type=metadata["surface_type"],  # e.g. asphalt or unpaved
            latitude=metadata["latitude"],  # GPS latitude
            longitude=metadata["longitude"],  # GPS longitude
            captured_at=metadata["captured_at"],  # capture time in milliseconds
            original_label=metadata["surface_quality"],  # the original 5-level rating
            # our 3-grade label (before approval)
            proposed_quality_label=MAPPING[metadata["surface_quality"]],
            verified_quality_label="",  # left empty until approved
            license=f"CC BY-SA 4.0 ({LICENSE})",  # licence text
            attribution=contributor,  # credit the photographer
            # link to the photo
            source_url=f"https://www.mapillary.com/app/?focus=photo&pKey={identifier}",
            # link to the photographer
            contributor_url=f"https://www.mapillary.com/app/user/{contributor}",
            dataset_reference=VERSION,  # dataset version
        )
        if row["surface_type"] not in SURFACES:  # unexpected surface type
            # stop with a message
            raise ValueError(f"Unknown StreetSurfaceVis surface for {identifier}.")


def coordinates(rows):
    """Convert latitude/longitude to 3-D points on a unit sphere, so straight-line (chord)
    distance can be used for fast nearest-neighbour search."""
    # latitude/longitude pairs
    degrees = np.array([[float(r["latitude"]), float(r["longitude"])] for r in rows])
    # missing or impossible coordinates
    if not np.isfinite(degrees).all() or (np.abs(degrees) > [90, 180]).any():
        raise ValueError("Invalid StreetSurfaceVis coordinates.")  # stop with a message
    lat, lon = np.deg2rad(degrees).T  # degrees -> radians
    # x, y, z on a unit sphere
    return np.column_stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)])


def group_street_locations(rows):
    """Give photos the same capture_group if they are within 400 m of each other, or were taken
    by the same contributor less than 60 seconds apart. Uses union-find to merge groups."""
    parent = list(range(len(rows)))  # every photo starts as its own group

    def root(index):
        while parent[index] != index:  # not at the root yet
            parent[index] = parent[parent[index]]  # skip one level up (path shortening)
            index = parent[index]  # move up
        return index  # the group's representative

    # A k-d tree finds all pairs of points within a distance quickly.
    distances = cKDTree(coordinates(rows))
    # Convert 400 m along the Earth's surface into a straight-line distance on the unit sphere.
    chord = 2 * np.sin(GEOGRAPHIC_DISTANCE_M / (2 * EARTH_RADIUS_M))
    for a, b in distances.query_pairs(chord):  # every pair of photos closer than 400 m
        parent[root(a)] = root(b)  # merge their groups

    contributors = defaultdict(list)  # photographer -> their photos
    for index, row in enumerate(rows):  # go through every photo
        user_id = json.loads(row["source_metadata"])["user_id"]  # who took it
        # store (capture time, row index)
        contributors[user_id].append((int(row["captured_at"]), index))
    for captures in contributors.values():  # each photographer's photos
        captures.sort()  # by capture time
        # Compare each photo with the next one by the same contributor.
        for (first, a), (second, b) in zip(captures, captures[1:]):
            if second - first <= SESSION_GAP_MS:  # taken within 60 seconds
                parent[root(a)] = root(b)  # merge their groups

    groups = defaultdict(list)  # root -> rows in that group
    for index, row in enumerate(rows):  # go through every photo
        groups[root(index)].append(row)  # add it to its group
    for group in groups.values():  # name each group
        name = min(r["original_id"] for r in group)  # smallest ID gives a stable name
        for row in group:  # every photo in the group
            row["capture_group"] = f"street-location-session:{name}"  # gets the same group name


def cross_hash_pairs(left, right):
    """Yield pairs of images (one from each list) that look nearly identical.

    XOR of two perceptual hashes followed by bit_count() = how many of the 64 bits differ
    (Hamming distance). 4 or fewer differing bits means the images look almost the same.
    """
    # ID and hash number of each 'right' image
    hashes = [(row["original_id"], int(row["dhash"], 16)) for row in right]
    for row in left:  # each 'left' image
        value = int(row["dhash"], 16)  # its hash as a number
        for identifier, other in hashes:  # compare with every 'right' image
            if (value ^ other).bit_count() <= 4:  # 4 or fewer bits differ
                yield row["original_id"], identifier  # report this pair


def deduplicate_street(rows, reasons):
    """Exclude byte-identical copies. If the copies were rated differently, exclude all of them
    (the label is unreliable); otherwise keep one, preferring the copy in the author's test split."""
    by_hash = defaultdict(list)  # file hash -> rows with that hash
    for row in rows:  # group rows by hash
        by_hash[row["sha256"]].append(row)  # add the row to its hash
    for copies in by_hash.values():  # each set of identical files
        if len(copies) < 2:  # only one copy
            continue  # nothing to remove
        # author test copies first, then by ID
        copies.sort(key=lambda r: (r["original_split"] != "test", r["image_id"]))
        if len({r["original_label"] for r in copies}) > 1:  # the copies have different ratings
            for row in copies:  # exclude every copy
                # IDs of the other copies
                peers = ",".join(r["original_id"] for r in copies if r is not row)
                # record why
                reasons[row["image_id"]] = f"identical_bytes_conflicting_original_ratings:{peers}"
        else:  # all copies have the same rating
            for row in copies[1:]:  # keep the first, exclude the rest
                reasons[row["image_id"]] = (  # record why
                    f"redundant_exact_duplicate_of:{copies[0]['original_id']}"
                )


def prepare(args):
    """The "prepare" command: build a proposed split for human review."""
    # all audited rows, sorted by ID
    rows = sorted(read_rows(args.unified), key=lambda r: r["image_id"])
    by_id = {r["image_id"]: r for r in rows}  # ID -> row
    if len(by_id) != len(rows):  # an ID appears twice
        raise ValueError("Duplicate IDs in the unified audit.")  # stop with a message
    # pilot image ID -> pilot split
    pilot = {r["image_id"]: r["split"] for r in read_rows(args.pilot)}
    if not set(pilot) <= by_id.keys():  # every pilot ID must exist in the audit
        raise ValueError("Pilot IDs missing from the unified audit.")  # stop with a message
    street = [r for r in rows if r["source"] == STREET]  # only StreetSurfaceVis rows
    street_metadata(street, args.street_csv)  # add official metadata to them
    # image_id -> why it is excluded. Everything not listed here stays in the proposal.
    reasons = {}
    local = []  # our own Cambodian photos we may train on
    for row in rows:  # decide about every row
        source = row["source"]  # where it came from
        identifier = row["image_id"]  # its ID
        if source == STREET:  # a StreetSurfaceVis photo
            if row["surface_type"] not in args.surfaces:  # surface type not selected
                reasons[identifier] = "outside_selected_surface_scope"  # exclude it
        elif source == "RDD_SPLIT":  # an RDD2022 photo
            # exclude: no whole-road grade, rights unclear
            reasons[identifier] = "no_verified_overall_quality_label|local_export_rights_unverified"
        elif source == CAMBODIA:  # a Cambodian photo
            origin = json.loads(row["source_metadata"])["source"]  # taken by us or found online
            # online, or no confirmed permission
            if origin != "self_collected" or row["permission_status"] != "confirmed":
                reasons[identifier] = "online_training_permission_unconfirmed"  # exclude it
                if row["verified_quality_label"] not in CLASSES:  # label is not Good/Moderate/Poor
                    reasons[identifier] += "|outside_three_class_labels"  # add that reason
                for reason in row["exclusion_reasons"].split("|"):  # any earlier exclusion reasons
                    if reason.startswith("exact_duplicate_of_"):  # an exact duplicate
                        reasons[identifier] += "|" + reason  # add that reason
            # label not reviewed or not valid
            elif row["label_status"] != "reviewed" or row["verified_quality_label"] not in CLASSES:
                reasons[identifier] = "no_verified_overall_quality_label"  # exclude it
            else:  # our photo with permission and a valid label
                row.update(  # mark it for training only
                    capture_group="cambodian:all-authorized-self-collected",
                    split_policy="train_only",
                )
                local.append(row)  # keep it
        else:  # an unknown source
            raise ValueError(f"Unexpected source {source}.")  # stop with a message

    # ---- Remove duplicates and check for look-alike images across the original train/test ----
    verify_image_hashes(street + local)  # make sure the files didn't change
    # drop excluded StreetSurfaceVis rows
    street = [r for r in street if r["image_id"] not in reasons]
    deduplicate_street(street, reasons)  # find exact duplicates
    street = [r for r in street if r["image_id"] not in reasons]  # drop them too
    author_train = [r for r in street if r["original_split"] == "train"]  # authors' training photos
    author_test = [r for r in street if r["original_split"] == "test"]  # authors' test photos
    reviewed = {  # pairs a person already checked as different scenes
        (r["train_id"], r["test_id"])
        for r in read_rows(args.pair_review)
        if r["review_decision"] == "different_scene"
    }
    # look-alike train/test pairs nobody checked yet
    unresolved = set(cross_hash_pairs(author_train, author_test)) - reviewed
    if unresolved:  # some pairs still need a human check
        # stop with a message
        raise ValueError(f"Review StreetSurfaceVis cross-test visual matches: {sorted(unresolved)}")
    # any look-alike between our photos and StreetSurfaceVis
    if list(cross_hash_pairs(local, street)) or {r["sha256"] for r in local} & {
        r["sha256"] for r in street
    }:
        raise ValueError(  # stop with a message
            "Review Cambodian/StreetSurfaceVis duplicate candidates before partitioning."
        )

    # ---- Group near-duplicates and nearby photos so each group lands in one split ----
    for row in street + local:  # every photo we keep
        row["duplicate_group"] = ""  # clear old duplicate groups
    for group in (author_train, author_test, local):  # group look-alikes within each set
        group_duplicates(group)  # fills duplicate_group
    group_street_locations(street)  # group photos by place and time

    # The in-memory proposed labels are used only to balance the partitions.
    assignments = make_splits(  # run the class-balanced split
        # use the proposed labels for balancing
        [dict(r, verified_quality_label=r["proposed_quality_label"]) for r in street] + local,
        args.seed,  # random seed
        cambodia_min_groups=10,  # minimum groups for a Cambodian holdout
    )
    proposed = []  # rows to write
    counts = Counter()  # photos per split/source/grade
    for assignment in assignments:  # go through every assigned row
        row = by_id[assignment["image_id"]]  # the full original row
        split = assignment["split"]  # its assigned split
        counts[f"{split}/{row['source']}/{assignment['verified_quality_label']}"] += 1  # count it
        proposed.append(  # add it to the proposal
            dict(
                row,
                split=split,  # the proposed split
                eligible="False",  # not usable for training until approved
                # why it is not eligible yet
                exclusion_reasons=PENDING if row["source"] == STREET else "proposed_split",
            )
        )

    # Every row gets every column (missing ones empty) so the CSV is rectangular.
    proposed.sort(key=lambda r: (r["split"], r["image_id"]))  # sort by split, then ID
    # every column name, in first-seen order
    fields = list(dict.fromkeys(key for row in proposed for key in row))
    # fill missing columns with empty text
    proposed = [{key: row.get(key, "") for key in fields} for row in proposed]
    splits = {r["image_id"]: r["split"] for r in proposed}  # ID -> proposed split
    street_by_split = {  # StreetSurfaceVis rows in each split
        split: [r for r in proposed if r["source"] == STREET and r["split"] == split]
        for split in ("train", "validation", "test")
    }
    # Report the closest distance (in metres) between photos of different splits, as a leakage check.
    minima = {}  # pair name -> closest distance
    # each pair of splits
    for a, b in (("train", "validation"), ("train", "test"), ("validation", "test")):
        # closest photo of split a for every photo of split b
        chord, _ = cKDTree(coordinates(street_by_split[a])).query(coordinates(street_by_split[b]))
        # turn the smallest gap into metres
        minima[f"{a}/{b}"] = round(2 * EARTH_RADIUS_M * float(np.arcsin(chord.min() / 2)), 2)

    # image_decisions.csv: an audit trail explaining what happened to every image.
    ledger = []  # one entry per image
    for row in rows:  # every audited image
        identifier = row["image_id"]  # its ID
        if identifier in pilot:  # it was part of the earlier pilot
            historical_reason = (
                "later_exif_capture_date_reserved_for_test" if pilot[identifier] == "test" else ""
            )
        elif row["source"] == CAMBODIA:  # an online Cambodian photo
            historical_reason = "online_source_failed_pilot_self_collected_and_permission_filter"
        else:  # explains why it wasn't in the pilot
            historical_reason = "source_outside_cambodian_pilot"  # StreetSurfaceVis or RDD2022
        ledger.append(  # add the entry
            dict(
                image_id=identifier,  # image ID
                source=row["source"],  # dataset it came from
                original_id=row["original_id"],  # ID in the original dataset
                source_split=row["original_split"],  # the authors' split
                pilot_split=pilot.get(identifier, ""),  # split in the earlier pilot
                # why it wasn't trained on in the pilot
                pilot_exclusion_from_training=historical_reason,
                prior_full_manifest_exclusions=row["exclusion_reasons"],  # earlier exclusion reasons
                proposed_split=splits.get(identifier, ""),  # split in this proposal
                current_exclusion=reasons.get(  # why it is excluded now
                    identifier, PENDING if row["source"] == STREET else ""
                ),
            )
        )

    args.output.mkdir(parents=True, exist_ok=False)  # create the output folder (must be new)
    manifest = args.output / "proposed_splits.csv"  # path of the proposed split
    write_rows(manifest, proposed)  # write the proposal
    write_rows(args.output / "image_decisions.csv", ledger)  # write the audit trail
    summary = dict(  # short summary of the run
        source_counts=dict(Counter(r["source"] for r in rows)),  # photos per source
        proposed_counts=dict(counts),  # photos per split/source/grade
        excluded_from_proposal=len(reasons),  # number of excluded photos
        seed=args.seed,  # random seed used
        surfaces=args.surfaces,  # surface types included
        minimum_geographic_distance_m=minima,  # closest gaps between splits
        street_source_csv_sha256=sha256(args.street_csv),  # fingerprint of the official CSV
        proposed_manifest_sha256=sha256(manifest),  # fingerprint of the proposal
        street_status=PENDING,  # still waiting for approval
    )
    (args.output / "summary.json").write_text(  # save the summary
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))  # also print it


def approve(args):
    """The "approve" command: turn a reviewed proposal into a training-ready manifest.

    The approval JSON must contain the SHA-256 of the exact proposal file plus the
    reviewer's name and evidence, so an approval can't be reused for a changed proposal.
    """
    approval_bytes = args.approval.read_bytes()  # the approval file's bytes
    evidence = json.loads(approval_bytes)  # the approval as a dictionary
    proposal_bytes = args.proposal.read_bytes()  # the proposal file's bytes
    if (
        evidence.get("proposed_manifest_sha256") != hashlib.sha256(proposal_bytes).hexdigest()
        or evidence.get("mapping_and_surface_scope_approved") is not True
        or any(
            not str(evidence.get(key) or "").strip()
            for key in ("reviewed_by", "mapping_approval_evidence", "training_usage_evidence")
        )
    ):
        raise ValueError(  # stop with a message
            "Record the human mapping/scope approval and training-usage evidence for this proposal hash."
        )
    approval_hash = hashlib.sha256(approval_bytes).hexdigest()  # fingerprint of the approval
    # read the proposal rows
    rows = list(csv.DictReader(StringIO(proposal_bytes.decode("utf-8-sig"), newline="")))
    verify_image_hashes(rows)  # make sure no image changed
    for row in rows:  # go through every row
        # a StreetSurfaceVis row waiting for approval
        if row["source"] == STREET and row["exclusion_reasons"] == PENDING:
            row.update(  # fill in the approved label and evidence
                verified_quality_label=row["proposed_quality_label"],  # approved 3-grade label
                label_status="approved_mapping",  # how it got the label
                reviewer=evidence["reviewed_by"],  # who approved it
                permission_status="approved",  # permission confirmed
                # evidence for the mapping
                mapping_approval_evidence=evidence["mapping_approval_evidence"],
                # evidence for the training use
                training_usage_evidence=evidence["training_usage_evidence"],
            )
        elif not (  # otherwise it must be our Cambodian training photo
            row["source"] == CAMBODIA
            and row["split_policy"] == "train_only"
            and row["split"] == "train"
            and row["permission_status"] == "confirmed"
        ):
            # anything else -> stop
            raise ValueError(f"Unexpected approval candidate {row['image_id']}.")
        # now usable for training
        row.update(eligible="True", exclusion_reasons="", approval_record_sha256=approval_hash)
    validate_partitions(rows)  # run the split safety checks
    fields = list(dict.fromkeys(key for row in rows for key in row))  # every column name
    # write the approved manifest
    write_rows(args.output, [{key: row.get(key, "") for key in fields} for row in rows])


def main():
    parser = argparse.ArgumentParser(description=__doc__)  # command-line options
    # two sub-commands: prepare and approve
    commands = parser.add_subparsers(dest="command", required=True)
    # options for 'prepare'
    stage = commands.add_parser("prepare", help="Build partitions for review")
    # required file options
    for option in ("unified", "street-csv", "pilot", "pair-review", "output"):
        stage.add_argument(f"--{option}", type=Path, required=True)  # each one is a path
    stage.add_argument("--seed", type=int, default=42)  # random seed
    # surface types to include
    stage.add_argument("--surfaces", choices=SURFACES, nargs="+", default=list(SURFACES))
    # options for 'approve'
    promote = commands.add_parser("approve", help="Apply documented human approval to a proposal")
    for option in ("proposal", "approval", "output"):  # required file options
        promote.add_argument(f"--{option}", type=Path, required=True)  # each one is a path
    args = parser.parse_args()  # read the options
    try:  # turn errors into clear messages
        (prepare if args.command == "prepare" else approve)(args)  # run the chosen command
    except (KeyError, OSError, ValueError) as exc:  # something was wrong
        parser.error(str(exc))  # show the message and stop


if __name__ == "__main__":
    main()  # run the chosen command

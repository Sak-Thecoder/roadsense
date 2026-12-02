"""Generate reproducible partitions without splitting scene and duplicate groups."""

import argparse  # read command-line options
import csv  # read and write CSV files
import random  # seeded random shuffling
from collections import Counter, defaultdict  # counting, and dictionaries of lists
from pathlib import Path  # file paths that work on every OS

from backend.app.preprocess import CLASSES  # Good, Moderate, Poor
from training.preprocess import candidates, group_keys  # manifest checks and group keys


def make_splits(rows, seed, cambodia_min_groups):
    """Assign every row to train / validation / test (and optionally cambodia_holdout).

    Steps:
      1. Join rows that must stay together (same scene, same file, near-duplicate) into groups.
      2. Keep fixed groups where they belong (source test images -> test, train-only -> train).
      3. Optionally set aside ~20% of Cambodian groups as a separate local holdout.
      4. Place the remaining groups one by one into the split that keeps the class
         balance closest to the target fractions (70/15/15, or 85/15 if a test set already exists).
    """
    # ---- Step 1: union-find ("disjoint set") to merge connected rows into groups ----
    # parent[i] points towards the representative ("root") row of i's group.
    parent = list(range(len(rows)))  # at the start, every row is its own group

    def root(index):
        # Follow parent links up to the root; also shortens the path for later calls.
        while parent[index] != index:  # not at the root yet
            parent[index] = parent[parent[index]]  # skip one level up (path shortening)
            index = parent[index]  # move up
        return index  # the group's representative row

    seen = {}  # group key -> first row index that had this key
    for index, row in enumerate(rows):  # go through every row
        for key in group_keys(row):  # scene, exact file and near-duplicate keys
            # Merge this row's group with the group of the first row that shared the key.
            parent[root(index)] = root(seen.setdefault(key, index))

    groups = defaultdict(list)  # root row -> all rows in its group
    for index, row in enumerate(rows):  # go through every row again
        groups[root(index)].append(row)  # add the row to its group

    # ---- Step 2: sort groups into categories ----
    local, pending, fixed, train_only = [], [], [], []  # Cambodian, others, fixed test, train-only
    for group in groups.values():  # sort each group
        # the original dataset's split names in this group
        source_splits = {row.get("original_split") for row in group}
        # group must stay in training
        if any(row.get("split_policy") == "train_only" for row in group):
            if source_splits & {"test", "non_train"}:  # but it contains author test images
                # conflict -> stop
                raise ValueError("A train-only group crosses an existing source test boundary.")
            train_only.extend(group)  # goes to train
        elif source_splits & {"test", "non_train"}:  # group contains author test images
            if source_splits & {"train", "val", "validation"}:  # but also author training images
                raise ValueError(
                    "A scene or duplicate group crosses an existing source test boundary. Resolve the overlap first."
                )
            fixed.extend(group)  # keeps its place in test
        # every photo is from Cambodia
        elif all(row.get("country", "").strip().lower() in {"cambodia", "kh"} for row in group):
            local.append(group)  # candidate for the local holdout
        else:  # everything else
            pending.append(group)  # will be placed in step 4

    # ---- Step 3: optional Cambodian holdout ----
    rng = random.Random(seed)  # seeded, so the same seed always gives the same split
    rng.shuffle(local)  # random order of the Cambodian groups
    holdout = []  # groups set aside for the local holdout
    if len(local) >= max(cambodia_min_groups, 3):  # enough Cambodian groups for a holdout
        # Require all classes in local evaluation and leave each represented locally.
        target = max(1, round(len(local) * 0.2))

        def labels(groups):
            # all grades found in these groups
            return {r["verified_quality_label"] for group in groups for r in group}

        for _ in range(64):  # try up to 64 random orders
            # both sides contain all 3 grades
            if labels(local[:target]) == labels(local[target:]) == set(CLASSES):
                holdout, local = local[:target], local[target:]  # split off the holdout
                break  # done
            rng.shuffle(local)  # try another random order
    # ---- Step 4: greedy, class-balanced assignment ----
    pending.extend(local)  # the remaining Cambodian groups join the others
    rng.shuffle(pending)  # random order (ties are broken randomly)
    # Place the biggest groups first; small groups fill the gaps at the end.
    pending.sort(key=len, reverse=True)

    # total photos per grade still to place
    totals = Counter(r["verified_quality_label"] for group in pending for r in group)
    # starting contents of each split
    partitions = {"train": train_only, "validation": [], "test": fixed}
    fractions = (  # target share of photos for each split
        {"train": 0.85, "validation": 0.15}
        if fixed
        else {"train": 0.7, "validation": 0.15, "test": 0.15}
    )
    counts = {name: Counter() for name in fractions}  # photos per grade placed so far in each split
    for group in pending:  # place groups one at a time
        # photos per grade in this group
        labels = Counter(r["verified_quality_label"] for r in group)

        # How much worse the class balance of `partition` would get by adding this group.
        # For each label: (new distance from target)^2 - (old distance)^2, scaled by the target size.
        # The group goes to the split with the smallest penalty.
        def penalty(partition):
            count = counts[partition]  # photos per grade already in this split
            fraction = fractions[partition]  # this split's target share
            return sum(
                (
                    (count[label] + n - totals[label] * fraction) ** 2
                    - (count[label] - totals[label] * fraction) ** 2
                )
                / max(totals[label] * fraction, 1)
                for label, n in labels.items()
            )

        split = min(fractions, key=penalty)  # split with the smallest penalty
        partitions[split].extend(group)  # put the group there
        counts[split].update(labels)  # update that split's counts
    # flatten the holdout groups into rows
    partitions["cambodia_holdout"] = [r for group in holdout for r in group]
    for split in ("train", "validation", "test"):  # check the 3 main splits
        # all 3 grades present?
        if {r["verified_quality_label"] for r in partitions[split]} != set(CLASSES):
            raise ValueError(  # stop with a message
                f"Grouped split {split} lacks class coverage. Review group sizes and label balance."
            )
    # Return a copy of every row with a new "split" column added.
    return [dict(row, split=split) for split, group in partitions.items() for row in group]


def main():
    parser = argparse.ArgumentParser(description=__doc__)  # command-line options
    parser.add_argument("--manifest", type=Path, required=True)  # input CSV
    parser.add_argument("--output", type=Path, required=True)  # output CSV
    parser.add_argument("--seed", type=int, default=42)  # random seed (same seed = same split)
    # minimum groups needed for a Cambodian holdout
    parser.add_argument("--cambodia-min-groups", type=int, default=10)
    args = parser.parse_args()  # read the options
    try:  # invalid input -> clear error
        # load, check and split the rows
        rows = make_splits(candidates(args.manifest), args.seed, args.cambodia_min_groups)
    except (OSError, ValueError, KeyError) as exc:  # something was wrong
        parser.error(str(exc))  # show the message and stop
    args.output.parent.mkdir(parents=True, exist_ok=True)  # create the output folder
    # 'x' = fail instead of overwriting
    with args.output.open("x", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))  # CSV writer using the row's columns
        writer.writeheader()  # write the column names
        writer.writerows(rows)  # write every row
    # show photos per split and grade
    print(Counter((r["split"], r["verified_quality_label"]) for r in rows))


if __name__ == "__main__":
    main()  # run the split

"""Validate human decisions and make reproducible group-aware future splits.

Input: audit metadata + a CSV of human labels. Output: the metadata with quality_label,
split and eligible columns, plus a summary of how many more labels each class needs.
"""

import argparse, csv, json, random  # options, CSV, JSON and random shuffling
from collections import Counter, defaultdict  # counting, and dictionaries of lists
from pathlib import Path  # file paths that work on every OS
from roadsense.audit import csv_write, FIELDS  # CSV writer and column list from the audit


def read(path):
    with open(path, newline='', encoding='utf-8-sig') as f:  # utf-8-sig also handles Excel's BOM
        return list(csv.DictReader(f))  # one dictionary per row


def prepare(rows, labels, seed, minimum):
    """Check labels, group related images (same duplicate or scene group), and split them 70/15/15."""
    if len({r['image_id'] for r in rows}) != len(rows):  # an image ID appears twice
        raise ValueError('Duplicate image IDs')  # stop with a message
    decisions = {}  # image ID -> human label
    for r in labels:  # check every label row
        if r['image_id'] in decisions:  # the same image labelled twice
            raise ValueError('Duplicate label IDs')  # stop with a message
        # a label we don't accept
        if r['quality_label'] not in {'Good', 'Moderate', 'Poor', 'Uncertain', 'Reject'}:
            raise ValueError('Invalid human label')  # stop with a message
        decisions[r['image_id']] = r['quality_label']  # remember the label
    if set(decisions) - {r['image_id'] for r in rows}:  # labels for images not in the metadata
        raise ValueError('Labels contain IDs absent from metadata')  # stop with a message
    # Union-find: images sharing a duplicate_group or scene_group end up in the same group.
    parent = list(range(len(rows)))  # every image starts as its own group
    seen = {}  # (column, value) -> first row with it

    def find(i):
        while parent[i] != i:  # not at the root yet
            parent[i] = parent[parent[i]]  # skip one level up (path shortening)
            i = parent[i]  # move up
        return i  # the group's representative

    def union(i, j):
        parent[find(i)] = find(j)  # merge the two groups

    for i, r in enumerate(rows):  # go through every row
        for col in ('duplicate_group', 'scene_group'):  # both kinds of group
            if r.get(col):  # the row has this group
                key = (col, r[col])  # e.g. ('scene_group', 'abc')
                if key in seen:  # seen before
                    union(i, seen[key])  # same group as before
                else:  # first time
                    seen[key] = i  # remember it
    groups = defaultdict(list)  # root -> rows in that group
    for i, r in enumerate(rows):  # go through every row
        groups[find(i)].append(r)  # add it to its group
    items = list(groups.values())  # the list of groups
    random.Random(seed).shuffle(items)  # seeded random group order
    # Local holdout only when enough separate all-Cambodian components exist.
    local = [  # Cambodian groups with at least one real grade
        g
        for g in items
        if all(r.get('country', '').lower() in ('cambodia', 'kh') for r in g)
        and any(decisions.get(r['image_id']) in ('Good', 'Moderate', 'Poor') for r in g)
    ]
    hold = set()  # IDs of groups kept for the holdout
    if len(local) >= 10:  # only with 10 or more such groups
        for g in local[: max(1, round(len(local) * 0.2))]:  # take about 20% of them
            hold.add(id(g))  # mark the group
    # number of real grades in a group
    usable = lambda g: sum(decisions.get(r['image_id']) in ('Good', 'Moderate', 'Poor') for r in g)
    total = sum(usable(g) for g in items if id(g) not in hold)  # graded images outside the holdout
    # 70/15/15 targets
    targets = {'train': total * 0.7, 'validation': total * 0.15, 'test': total * 0.15}
    counts = Counter()  # graded images placed per split
    output = []  # rows to return
    for g in sorted(items, key=usable, reverse=True):  # largest groups first
        if id(g) in hold:  # a holdout group
            split = 'cambodia_holdout'  # goes to the holdout
        else:  # a normal group
            # Greedy: put the group into the split that is furthest below its target share.
            split = max(targets, key=lambda k: (targets[k] - counts[k]) / max(1, targets[k]))
            counts[split] += usable(g)  # count its graded images
        for r in g:  # every image in the group
            label = decisions.get(r['image_id'], '')  # its human label, if any
            output.append(  # add the row with the new columns
                dict(
                    r,
                    quality_label=label,  # the label (may be empty)
                    split=split,  # assigned split
                    eligible=label in ('Good', 'Moderate', 'Poor'),  # True if it has a real grade
                )
            )
    # How many more labelled images each class needs to reach `minimum`.
    distribution = Counter(decisions.values())  # images per label
    # how many more of each grade are needed
    shortages = {k: max(0, minimum - distribution[k]) for k in ('Good', 'Moderate', 'Poor')}
    return output, {  # the rows and a summary
        'reviewed': len(decisions),  # number of labelled images
        'labels': dict(distribution),  # images per label
        'shortages_to_minimum': shortages,  # missing labels per grade
        'minimum_per_class': minimum,  # target per grade
        'eligible_split_counts': dict(counts),  # graded images per split
        'cambodian_holdout_created': bool(hold),  # True if a holdout was made
        # rows without a scene group
        'missing_scene_groups': sum(not r.get('scene_group') for r in rows),
        # reminder that balance is approximate
        'note': 'Group and class balance are approximate; verify actual scene metadata and split distributions.',
    }


def main():
    p = argparse.ArgumentParser()  # command-line options
    p.add_argument('--metadata', required=True)  # audit metadata CSV
    p.add_argument('--labels', required=True)  # human labels CSV
    p.add_argument('--output', required=True)  # output CSV
    p.add_argument('--seed', type=int, default=42)  # random seed
    p.add_argument('--minimum-per-class', type=int, default=50)  # target number of labels per grade
    p.add_argument('--dry-run', action='store_true')  # calculate only, write nothing
    a = p.parse_args()  # read the options
    # check labels and assign splits
    rows, summary = prepare(read(a.metadata), read(a.labels), a.seed, a.minimum_per_class)
    if not a.dry_run:  # not a dry run
        csv_write(a.output, rows, FIELDS + ['split', 'eligible'])  # write the result
    print(json.dumps(summary, indent=2))  # print the summary


if __name__ == '__main__':
    main()  # run it

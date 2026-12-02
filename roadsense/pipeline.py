"""Sample-first image indexing, auditing and leakage-aware splitting.

Sub-commands:
  index    - list images in a folder with hashes and damage annotations (first 100 by default)
  combine  - merge several index CSVs into one
  audit    - report exact and near-duplicate images
  split    - assign train/validation/test/cambodia_holdout without splitting groups or duplicates
"""

import argparse  # read command-line options
import csv  # read and write CSV files
import hashlib  # SHA-256 checksums
import json  # print JSON summaries
import random  # seeded random shuffling
import xml.etree.ElementTree as ET  # read Pascal VOC XML annotations
from collections import Counter, defaultdict  # counting, and dictionaries of lists
from pathlib import Path  # file paths that work on every OS

from PIL import Image, ImageOps  # open images, fix rotation, resize

FIELDS = [  # columns of the index CSV
    'image_id',
    'original_path',
    'source',
    'damage_types',
    'group_id',
    'country',
    'quality_label',
    'license',
    'attribution',
    'source_url',
    'sha256',
    'dhash',
]
LABELS = {'Good', 'Moderate', 'Poor', 'Uncertain'}  # labels allowed in the manifest
# image file extensions we look for
EXTENSIONS = {'.jpg', '.jpeg', '.png', '.webp', '.bmp', '.tif', '.tiff'}


def read_csv(path):
    with open(path, newline='', encoding='utf-8-sig') as f:  # utf-8-sig also handles Excel's BOM
        return list(csv.DictReader(f))  # one dictionary per row


def write_csv(path, rows, fields=FIELDS):
    Path(path).parent.mkdir(parents=True, exist_ok=True)  # create the output folder if needed
    with open(path, 'w', newline='', encoding='utf-8') as f:  # open the output file
        # CSV writer that ignores extra columns
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()  # write the column names
        writer.writerows(rows)  # write every row


def damage_types(xml_path):
    """Sorted list of damage class names in a Pascal VOC XML annotation (empty if no file)."""
    if not xml_path.exists():  # no annotation file
        return []  # no damage types
    root = ET.parse(xml_path).getroot()  # read the XML file
    return sorted(  # unique class names, sorted
        {
            (node.text or '').strip()
            for node in root.findall('.//object/name')
            if (node.text or '').strip()
        }
    )


def fingerprints(path):
    """Return (sha256, dhash). SHA-256 detects identical files; dHash detects look-alike images."""
    digest = hashlib.sha256()  # SHA-256 calculator
    with open(path, 'rb') as f:  # open the file in binary mode
        for block in iter(lambda: f.read(1024 * 1024), b''):  # read 1 MB at a time
            digest.update(block)  # add the block to the hash
    # Difference hash (dHash), a 64-bit "perceptual" fingerprint: shrink the image to 9x8 grey
    # pixels and, for each row, record 1 if a pixel is brighter than its right neighbour.
    # Visually similar photos get hashes that differ in only a few bits, even after resizing.
    with Image.open(path) as im:  # open the image
        im = ImageOps.exif_transpose(im).convert('L').resize((9, 8))  # upright, grey, 9x8 pixels
        pixels = list(im.getdata())  # the 72 grey values
        value = 0  # the hash, built bit by bit
        for y in range(8):  # 8 rows
            for x in range(8):  # 8 comparisons per row
                value = (value << 1) | (pixels[y * 9 + x] > pixels[y * 9 + x + 1])
    return digest.hexdigest(), f'{value:016x}'  # both fingerprints as hex text


def index(args):
    """The `index` command: build an index CSV of images, optionally merged with a metadata manifest."""
    root = Path(args.root).resolve()  # absolute path of the image folder
    if not root.is_dir():  # the folder doesn't exist
        raise ValueError('Source root must be an existing directory')  # stop with a message
    mapping = {}  # image path -> manifest row
    if args.manifest:  # a metadata manifest was given
        for row in read_csv(args.manifest):  # read every manifest row
            key = str(Path(row['path']).expanduser())  # its path as text
            if key in mapping:  # the same path listed twice
                raise ValueError(f'Duplicate manifest path: {key}')  # stop with a message
            mapping[key] = row  # remember the row
    # every image file below the folder
    paths = sorted(p for p in root.rglob('*') if p.is_file() and p.suffix.lower() in EXTENSIONS)
    if not args.all:  # sample mode (the default)
        paths = paths[: args.limit]  # keep only the first N images
    rows, errors = [], []  # index rows and problems found
    for path in paths:  # go through every image
        rel = str(path.relative_to(root))  # path relative to the folder
        meta = mapping.get(rel, mapping.get(str(path), {}))  # its manifest row, if any
        try:  # unreadable images end up in except
            sha, dhash = fingerprints(path)  # file and perceptual fingerprints
        except (OSError, ValueError) as exc:  # the image could not be read
            errors.append({'path': str(path), 'error': str(exc)})  # record the problem
            continue  # skip this image
        annotation = (  # where its XML annotation should be
            Path(args.annotations).resolve() / Path(rel).with_suffix('.xml')
            if args.annotations
            else path.with_suffix('.xml')
        )
        # an annotation folder was given but the file is missing
        if args.annotations and not annotation.exists():
            # record the problem
            errors.append({'path': str(annotation), 'error': 'annotation missing'})
        try:  # a broken XML ends up in except
            damage = damage_types(annotation)  # damage class names
        except (ET.ParseError, OSError) as exc:  # the XML could not be read
            # record the problem
            errors.append({'path': str(annotation), 'error': f'annotation: {exc}'})
            damage = []  # treat it as no damage
        label = meta.get('quality_label', '').strip()  # label from the manifest, if any
        if label and label not in LABELS:  # a label we don't accept
            raise ValueError(f'Invalid quality label for {rel}: {label}')  # stop with a message
        # image_id is derived from source + relative path, so it stays the same on every run.
        rows.append(  # add one index row
            dict(
                image_id=hashlib.sha256((args.source + '\0' + rel).encode()).hexdigest()[:20],
                original_path=str(path),  # full path
                source=args.source,  # dataset name given on the command line
                damage_types='|'.join(damage),  # damage classes found
                group_id=meta.get('group_id', '').strip(),  # scene group from the manifest
                country=meta.get('country', '').strip(),  # country from the manifest
                quality_label=label,  # quality label from the manifest
                license=meta.get('license', ''),  # licence from the manifest
                attribution=meta.get('attribution', ''),  # credit from the manifest
                source_url=meta.get('source_url', ''),  # source link from the manifest
                sha256=sha,  # file fingerprint
                dhash=dhash,  # perceptual fingerprint
            )
        )
    if not args.dry_run:  # not a dry run
        write_csv(args.output, rows)  # write the index
        write_csv(args.errors, errors, ['path', 'error'])  # write the problems
    print(  # print a short summary
        json.dumps(
            {
                'discovered': len(paths),
                'indexed': len(rows),
                'errors': errors,
                'sample_mode': not args.all,
                'dry_run': args.dry_run,
            },
            indent=2,
        )
    )


def audit_rows(rows, threshold):
    """Compare every pair of images: identical SHA-256 = exact duplicate; dHash within
    `threshold` differing bits = near duplicate."""
    exact, near = [], []  # pairs of exact and near duplicates
    # Pairwise comparison is intentionally transparent; use a smaller sample first.
    for i, a in enumerate(rows):  # each image
        for b in rows[i + 1 :]:  # compared with every later image
            if a.get('sha256') and a['sha256'] == b.get('sha256'):  # same file hash
                exact.append([a['image_id'], b['image_id']])  # exact duplicate
            elif (  # or perceptual hashes close enough
                a.get('dhash')
                and b.get('dhash')
                and (int(a['dhash'], 16) ^ int(b['dhash'], 16)).bit_count() <= threshold
            ):
                near.append([a['image_id'], b['image_id']])  # near duplicate
    return {  # the audit report
        'count': len(rows),  # number of images
        'sources': dict(Counter(r['source'] for r in rows)),  # images per source
        # images per label
        'labels': dict(Counter(r.get('quality_label') or 'Unlabeled' for r in rows)),
        'exact_duplicates': exact,  # exact duplicate pairs
        'near_duplicates': near,  # near duplicate pairs
        'near_threshold': threshold,  # bit threshold used
    }


def audit(args):
    report = audit_rows(read_csv(args.input), args.threshold)  # read the index and find duplicates
    if not args.dry_run:  # not a dry run
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)  # create the output folder
        # save the report
        Path(args.output).write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2))  # print the report


def split_rows(rows, seed, holdout_fraction, threshold):
    """Group related images, set aside a Cambodian holdout, then fill train/validation/test 70/15/15."""
    if not 0 < holdout_fraction < 1:  # fraction must be between 0 and 1
        raise ValueError('Holdout fraction must be between 0 and 1')  # stop with a message
    ids = [r['image_id'] for r in rows]  # every image ID
    if len(ids) != len(set(ids)):  # an ID appears twice
        raise ValueError('Image IDs must be unique; check combined indexes')  # stop with a message
    for r in rows:  # check every label
        if r.get('quality_label') and r['quality_label'] not in LABELS:  # a label we don't accept
            raise ValueError(f"Invalid label: {r['quality_label']}")  # stop with a message
    # Union source-scoped groups and duplicate pairs, including unlabeled rows.
    parent = list(range(len(rows)))  # every image starts as its own group

    def find(i):
        while parent[i] != i:  # not at the root yet
            parent[i] = parent[parent[i]]  # skip one level up (path shortening)
            i = parent[i]  # move up
        return i  # the group's representative

    def union(a, b):
        a, b = find(a), find(b)  # the roots of both groups
        if a != b:  # different groups
            parent[b] = a  # merge them

    seen = {}  # (source, group_id) -> first row with it
    for i, r in enumerate(rows):  # go through every row
        if r.get('group_id'):  # it has a scene group
            key = (r['source'], r['group_id'])  # group IDs only count within one source
            if key in seen:  # seen before
                union(i, seen[key])  # same group as before
            else:  # first time
                seen[key] = i  # remember it
    report = audit_rows(rows, threshold)  # find duplicate pairs
    positions = {r['image_id']: i for i, r in enumerate(rows)}  # image ID -> row position
    for a, b in report['exact_duplicates'] + report['near_duplicates']:  # every duplicate pair
        union(positions[a], positions[b])  # same group
    components = defaultdict(list)  # root -> rows in that group
    for i, row in enumerate(rows):  # go through every row
        components[find(i)].append(row)  # add it to its group
    groups = list(components.values())  # the list of groups
    rng = random.Random(seed)  # seeded random generator
    rng.shuffle(groups)  # random group order
    # Holdout components must contain only explicitly Cambodian images.
    candidates = [  # Cambodian groups with at least one real grade
        g
        for g in groups
        if all(r.get('country', '').strip().lower() in ('cambodia', 'kh') for r in g)
        and any(r.get('quality_label') in {'Good', 'Moderate', 'Poor'} for r in g)
    ]
    if len(candidates) < 2:  # fewer than 2 such groups
        raise ValueError(  # stop with a message
            'Need at least two independent Cambodian groups with usable labels for a holdout'
        )
    # number of images for the holdout
    target = max(1, round(sum(len(g) for g in candidates) * holdout_fraction))
    chosen, count = [], 0  # chosen groups and their image count
    # `[:-1]` always leaves at least one Cambodian group out of the holdout.
    for g in candidates[:-1]:
        if count >= target:  # holdout is big enough
            break  # stop
        chosen.append(g)  # add the group to the holdout
        count += len(g)  # count its images
    # id(g) = identity of the list object, used to tell which groups were chosen.
    chosen_ids = {id(g) for g in chosen}  # IDs of the chosen groups
    remaining = [g for g in groups if id(g) not in chosen_ids]  # every other group
    # Number of images in a group that have a real grade (Uncertain/unlabelled don't count).
    usable = lambda g: sum(r.get('quality_label') in {'Good', 'Moderate', 'Poor'} for r in g)
    totals = sum(usable(g) for g in remaining)  # graded images left to place
    # 70/15/15 targets
    targets = {'train': totals * 0.70, 'validation': totals * 0.15, 'test': totals * 0.15}
    counts = dict.fromkeys(targets, 0)  # graded images placed per split
    assignment = {}  # image ID -> split
    # Largest groups first; deterministic random shuffle breaks equal-size ties.
    for g in sorted(remaining, key=usable, reverse=True):
        # Choose the split that is furthest below its target, relative to the target size.
        split = max(targets, key=lambda k: (targets[k] - counts[k]) / max(targets[k], 1))
        counts[split] += usable(g)  # count its graded images
        for r in g:  # every image in the group
            assignment[r['image_id']] = split  # goes to that split
    for g in chosen:  # holdout groups
        for r in g:  # every image in them
            assignment[r['image_id']] = 'cambodia_holdout'  # goes to the holdout
    return [  # copy each row with its split
        dict(
            r,
            split=assignment[r['image_id']],  # assigned split
            # True if it has a real grade
            eligible=r.get('quality_label') in {'Good', 'Moderate', 'Poor'},
        )
        for r in rows
    ]


def split(args):
    rows = read_csv(args.input)  # read the index
    result = split_rows(rows, args.seed, args.holdout_fraction, args.threshold)  # assign splits
    if not args.dry_run:  # not a dry run
        write_csv(args.output, result, FIELDS + ['split', 'eligible'])  # write the split CSV
    print(  # print a short summary
        json.dumps(
            {
                'rows': len(result),
                'assigned': dict(Counter(r['split'] for r in result)),
                'eligible': dict(Counter(r['split'] for r in result if r['eligible'])),
                'distributions': {
                    name: {
                        'sources': dict(Counter(r['source'] for r in result if r['split'] == name)),
                        'labels': dict(
                            Counter(
                                r.get('quality_label') or 'Unlabeled'
                                for r in result
                                if r['split'] == name
                            )
                        ),
                    }
                    for name in ('train', 'validation', 'test', 'cambodia_holdout')
                },
                'missing_group': sum(not r.get('group_id') for r in rows),
                'dry_run': args.dry_run,
            },
            indent=2,
        )
    )


def combine(args):
    """The `combine` command: concatenate index CSVs, refusing duplicate image IDs."""
    rows = [row for path in args.inputs for row in read_csv(path)]  # all rows of all input CSVs
    if len({r['image_id'] for r in rows}) != len(rows):  # an image ID appears twice
        raise ValueError('Duplicate image IDs in inputs')  # stop with a message
    if not args.dry_run:  # not a dry run
        write_csv(args.output, rows)  # write the combined CSV
    # print a short summary
    print(json.dumps({'rows': len(rows), 'dry_run': args.dry_run}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)  # command-line options
    sub = parser.add_subparsers(dest='command', required=True)  # one sub-command per task
    # One sub-parser per command; set_defaults(func=...) says which function runs it.
    p = sub.add_parser('index')  # options for 'index'
    p.add_argument('--root', required=True)  # image folder
    p.add_argument('--source', required=True)  # dataset name
    p.add_argument(  # optional XML folder
        '--annotations', help='XML root mirroring relative image paths; otherwise adjacent XML'
    )
    p.add_argument('--manifest')  # optional metadata CSV
    p.add_argument('--output', required=True)  # output index CSV
    p.add_argument('--errors', required=True)  # output problems CSV
    p.add_argument('--limit', type=int, default=100)  # number of images in sample mode
    p.add_argument('--all', action='store_true')  # index every image
    p.add_argument('--dry-run', action='store_true')  # calculate only, write nothing
    p.set_defaults(func=index)  # run index()
    p = sub.add_parser('combine')  # options for 'combine'
    p.add_argument('inputs', nargs='+')  # index CSVs to merge
    p.add_argument('--output', required=True)  # output CSV
    p.add_argument('--dry-run', action='store_true')  # calculate only, write nothing
    p.set_defaults(func=combine)  # run combine()
    p = sub.add_parser('audit')  # options for 'audit'
    p.add_argument('--input', required=True)  # index CSV
    p.add_argument('--output', required=True)  # output JSON report
    p.add_argument('--threshold', type=int, default=4)  # max differing bits for a near duplicate
    p.add_argument('--dry-run', action='store_true')  # calculate only, write nothing
    p.set_defaults(func=audit)  # run audit()
    p = sub.add_parser('split')  # options for 'split'
    p.add_argument('--input', required=True)  # index CSV
    p.add_argument('--output', required=True)  # output split CSV
    p.add_argument('--seed', type=int, default=42)  # random seed
    # share of Cambodian images for the holdout
    p.add_argument('--holdout-fraction', type=float, default=0.2)
    p.add_argument('--threshold', type=int, default=4)  # max differing bits for a near duplicate
    p.add_argument('--dry-run', action='store_true')  # calculate only, write nothing
    p.set_defaults(func=split)  # run split()
    args = parser.parse_args()  # read the options
    # check the limit and threshold
    if getattr(args, 'limit', 1) < 1 or not 0 <= getattr(args, 'threshold', 0) <= 64:
        # stop with a message
        parser.error('limit must be positive and threshold must be between 0 and 64')
    try:  # turn errors into clear messages
        args.func(args)  # run the chosen command
    except (ValueError, OSError, KeyError) as exc:  # something was wrong
        parser.exit(2, f'Error: {exc}\n')  # print the error and exit with code 2


if __name__ == '__main__':
    main()  # run the chosen command

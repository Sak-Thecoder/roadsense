"""Audit an extracted RDD dataset and create a review pilot without changing originals.

RDD2022 = Road Damage Dataset (photos with bounding boxes of cracks/potholes).
This script never modifies the source files; it only reads them and writes reports:
metadata.csv, pilot.csv, issues.csv, summary.json, audit_charts.png and REPORT.md.
"""

import argparse  # read command-line options
import csv  # write CSV reports
import hashlib  # SHA-256 checksums
import json  # read and write JSON
import random  # seeded random choice for the pilot
import re  # regular expressions (pattern matching)
import xml.etree.ElementTree as ET  # read Pascal VOC XML annotations
from collections import Counter, defaultdict  # counting, and dictionaries of lists
from concurrent.futures import ThreadPoolExecutor  # run work in several threads at once
from pathlib import Path  # file paths that work on every OS
from PIL import Image, ImageOps  # open images, fix rotation, resize

# image file extensions we look for
EXT = {'.jpg', '.jpeg', '.png', '.bmp', '.webp', '.tif', '.tiff'}
FIELDS = [  # columns of the metadata CSV
    'image_id',
    'image_path',
    'source',
    'country',
    'original_id',
    'original_split',
    'annotation_path',
    'annotation_format',
    'annotation_status',
    'damage_types',
    'damage_counts',
    'width',
    'height',
    'sha256',
    'dhash',
    'duplicate_group',
    'scene_group',
    'quality_label',
    'license',
    'attribution',
    'source_url',
]


def csv_write(path, rows, fields):
    """Write rows to CSV; extrasaction="ignore" silently drops columns not listed in `fields`."""
    with open(path, 'w', encoding='utf-8', newline='') as f:  # open the output file
        # CSV writer with fixed columns
        w = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
        w.writeheader()  # write the column names
        w.writerows(rows)  # write every row


def discover(root):
    """All image files under `root`, skipping macOS "__MACOSX" and "._" metadata files."""
    return sorted(
        p
        for p in root.rglob('*')  # every file below root
        if p.is_file()  # only files, not folders
        and p.suffix.lower() in EXT  # with an image extension
        and '__MACOSX' not in p.parts  # not inside a __MACOSX folder
        and not p.name.startswith('._')  # not a hidden '._' file
    )


def process(item):
    """Inspect one image: find its annotation, count damage boxes, hash it. Returns (row, errors)."""
    root, p = item  # dataset root and this image's path
    rel = p.relative_to(root)  # path relative to the root
    parts = rel.parts  # its folder names
    # the first folder named train/val/test, if any
    split = next((x for x in parts if x in ('train', 'val', 'test')), '')
    # RDD file names look like "Japan_001234"; removing "_<digits>" leaves the country prefix.
    country = re.sub(r'_\d+$', '', p.stem)
    # Possible annotation locations: next to the image, or in a sibling annotations/ (XML) or labels/ (YOLO) folder.
    candidates = [p.with_suffix('.xml')]  # first option: XML next to the image
    if p.parent.name == 'images':  # image is inside an 'images' folder
        candidates += [  # also look in sibling folders
            p.parent.parent / 'annotations' / (p.stem + '.xml'),
            p.parent.parent / 'labels' / (p.stem + '.txt'),
        ]
    ann = next((x for x in candidates if x.exists()), None)  # the first annotation file that exists
    counts = Counter()  # damage class -> number of boxes
    errors = []  # problems found with this image
    status = 'missing'  # default: no annotation
    fmt = ''  # annotation format ('xml' or 'txt')
    if ann:  # an annotation file was found
        fmt = ann.suffix.lower()[1:]  # file extension without the dot
        try:  # a broken file ends up in except
            if fmt == 'xml':  # XML annotation
                # Pascal VOC XML: every <object><name> is one damage box; count them per class.
                counts.update(
                    (x.text or '').strip()
                    for x in ET.parse(ann).findall('.//object/name')
                    if (x.text or '').strip()
                )
            else:  # otherwise a YOLO .txt file
                # YOLO text format: "class x_center y_center width height", coordinates between 0 and 1.
                for line in ann.read_text(encoding='utf-8-sig').splitlines():  # each line is one box
                    fields = line.split()  # split the line into its parts
                    if len(fields) != 5:  # a YOLO line has exactly 5 parts
                        raise ValueError('expected five YOLO fields')  # broken line
                    cls = int(fields[0])  # class number
                    values = [float(x) for x in fields[1:]]  # the 4 box coordinates
                    if any(not 0 <= x <= 1 for x in values):  # a coordinate outside 0..1
                        raise ValueError('YOLO coordinate outside [0,1]')  # broken line
                    counts['class_' + str(cls)] += 1  # count one box of this class
            status = 'annotated' if counts else 'empty'  # has boxes, or an empty file
        except (OSError, ValueError, ET.ParseError) as e:  # the annotation could not be read
            status = 'invalid'  # mark it as invalid
            errors.append({'path': str(ann), 'issue': str(e)})  # record the problem
    else:  # no annotation file found
        errors.append({'path': str(p), 'issue': 'annotation missing'})  # record the problem
    sha = hashlib.sha256()  # SHA-256 calculator
    width = height = ''  # filled in if the image opens
    dh = ''  # perceptual hash, filled in below
    try:  # unreadable images end up in except
        with p.open('rb') as f:  # open the file in binary mode
            # Hash the file in 1 MB blocks so large images don't have to fit in memory at once.
            for block in iter(lambda: f.read(1024 * 1024), b''):
                sha.update(block)  # add the block to the hash
        with Image.open(p) as im:  # open the image
            im.load()  # actually decode it (catches broken files)
            width, height = im.size  # image size in pixels
            # Difference hash (dHash), a 64-bit "perceptual" fingerprint: shrink the image to 9x8 grey
            # pixels and, for each row, record 1 if a pixel is brighter than its right neighbour.
            # Visually similar photos get hashes that differ in only a few bits, even after resizing.
            im = ImageOps.exif_transpose(im).convert('L').resize((9, 8))
            px = list(im.getdata())  # the 72 grey values
            val = 0  # the hash, built bit by bit
            for y in range(8):  # 8 rows
                for x in range(8):  # 8 comparisons per row
                    val = (val << 1) | (px[y * 9 + x] > px[y * 9 + x + 1])
            dh = f'{val:016x}'  # 64 bits as 16 hex characters
    except (OSError, ValueError) as e:  # the image could not be read
        sha = None  # no valid file hash
        errors.append({'path': str(p), 'issue': 'unreadable image: ' + str(e)})  # record the problem
    # image_id = first 20 hex characters of the SHA-256 of the relative path: stable and unique.
    row = dict(  # one CSV row for this image
        image_id=hashlib.sha256(str(rel).encode()).hexdigest()[:20],
        image_path=str(p),  # full path to the image
        source='RDD2022',  # dataset name
        country=country,  # country prefix from the file name
        original_id=p.stem,  # file name without extension
        original_split=split,  # train/val/test folder, if any
        annotation_path=str(ann) if ann else '',  # annotation file path
        annotation_format=fmt,  # xml or txt
        annotation_status=status,  # annotated, empty, missing or invalid
        damage_types='|'.join(sorted(counts)),  # damage classes found
        damage_counts=json.dumps(dict(counts), sort_keys=True),  # boxes per damage class
        width=width,  # image width
        height=height,  # image height
        sha256=sha.hexdigest() if sha else '',  # file fingerprint
        dhash=dh,  # perceptual fingerprint
        duplicate_group='',  # filled in later by group_duplicates
        scene_group='',  # filled in during review
        quality_label='',  # filled in during review
        license='',  # unknown until recorded
        attribution='',  # unknown until recorded
        source_url='',  # unknown until recorded
    )
    return row, errors  # the row and its problems


def group_duplicates(rows, threshold=4):
    """Give exact and near-duplicate images the same duplicate_group.

    Near-duplicate = dHash differs in at most `threshold` bits. Comparing every pair
    would be very slow for thousands of images, so hashes are split into 5 blocks and
    only images sharing at least one identical block are compared (see comment below).
    Returns (exact_duplicate_count, near_duplicate_links, number_of_groups).
    """
    # Five disjoint bit blocks: two hashes <=4 bits apart share at least one block.
    # Union-find: parent[i] leads to the representative of i's group.
    parent = list(range(len(rows)))

    def find(i):
        while parent[i] != i:  # not at the root yet
            parent[i] = parent[parent[i]]  # skip one level up (path shortening)
            i = parent[i]  # move up
        return i  # the group's representative

    def union(a, b):
        a, b = find(a), find(b)  # the roots of both groups
        if a != b:  # different groups
            parent[b] = a  # merge them

    # First pass: merge rows with identical SHA-256 (same file) or identical dHash.
    exact = {}  # file hash -> first row with it
    unique = {}  # perceptual hash -> first row with it
    exact_pairs = 0  # number of extra exact copies
    for i, r in enumerate(rows):  # go through every row
        sha = r['sha256']  # its file hash
        dh = r['dhash']  # its perceptual hash
        if sha:  # the image was readable
            if sha in exact:  # this file was seen before
                union(i, exact[sha])  # same group as the first copy
                exact_pairs += 1  # count the extra copy
            else:  # first time we see this file
                exact[sha] = i  # remember it
        if dh:  # it has a perceptual hash
            if dh in unique:  # same perceptual hash seen before
                union(i, unique[dh])  # same group
            else:  # first time we see this hash
                unique[dh] = i  # remember it
    # Second pass: near duplicates. 64 bits = blocks of 13+13+13+13+12 bits. If two hashes differ in
    # <= 4 bits, at most 4 blocks can differ, so at least one of the 5 blocks is identical (pigeonhole).
    buckets = defaultdict(list)  # (block number, block value) -> hashes
    near_edges = 0  # number of near-duplicate merges
    for h, i in unique.items():  # each distinct perceptual hash
        v = int(h, 16)  # hex text -> number
        candidates = set()  # earlier hashes that share a block
        for block in range(5):  # the 5 blocks
            shift = block * 13  # where this block starts
            bits = 12 if block == 4 else 13  # the last block has 12 bits
            key = (block, (v >> shift) & ((1 << bits) - 1))  # this block's value
            candidates.update(buckets[key])  # earlier hashes with the same block
            buckets[key].append((v, i))  # store this hash in the block's bucket
        for other, j in candidates:  # compare with each candidate
            # XOR marks differing bits; bit_count() counts them (Hamming distance).
            if (v ^ other).bit_count() <= threshold:
                if find(i) != find(j):  # not already in the same group
                    union(i, j)  # merge the groups
                    near_edges += 1  # count the merge
    components = defaultdict(list)  # root -> rows in that group
    for i in range(len(rows)):  # go through every row
        components[find(i)].append(i)  # add it to its group
    for members in components.values():  # each group
        if len(members) > 1:  # groups with more than one image
            # name based on the smallest ID
            group = 'dup_' + min(rows[i]['image_id'] for i in members)
            for i in members:  # every image in the group
                rows[i]['duplicate_group'] = group  # gets the group name
    return exact_pairs, near_edges, sum(len(v) > 1 for v in components.values())


def pilot(rows, size, seed):
    """Pick `size` images for manual review, spread evenly over (country, damage type) combinations.

    Round-robin: take one image from each combination in turn, never two from the same
    duplicate group, until enough images are chosen.
    """
    rng = random.Random(seed)  # seeded, so the same seed picks the same images
    # readable images with usable annotations
    eligible = [r for r in rows if r['sha256'] and r['annotation_status'] != 'invalid']
    rng.shuffle(eligible)  # random order
    strata = defaultdict(list)  # (country, damage type) -> images
    for r in eligible:  # go through the images
        # its damage types, or 'no boxes'
        types = r['damage_types'].split('|') if r['damage_types'] else ['no_recorded_boxes']
        for t in types:  # an image can belong to several combinations
            strata[(r['country'], t)].append(r)  # add it to that combination
    chosen = []  # the chosen images
    used = set()  # duplicate groups already used
    selected = set()  # image IDs already chosen
    keys = sorted(strata)  # all combinations, in a fixed order
    while len(chosen) < size and keys:  # until enough are chosen or none are left
        nextkeys = []  # combinations that still have images
        for key in keys:  # one round over the combinations
            bucket = strata[key]  # its remaining images
            while bucket:  # find one usable image
                r = bucket.pop()  # take an image
                group = r['duplicate_group'] or r['image_id']  # its duplicate group (or itself)
                # group not used and image not chosen yet
                if group not in used and r['image_id'] not in selected:
                    chosen.append(r)  # choose it
                    used.add(group)  # mark its group as used
                    selected.add(r['image_id'])  # mark the image as chosen
                    break  # one image per combination per round
            if bucket:  # images left in this combination
                nextkeys.append(key)  # keep it for the next round
            if len(chosen) >= size:  # enough images
                break  # stop this round
        keys = nextkeys  # next round
    return chosen  # the pilot images


def main():
    ap = argparse.ArgumentParser()  # command-line options
    ap.add_argument('--root', required=True)  # dataset folder
    ap.add_argument('--out', required=True)  # output folder
    ap.add_argument('--limit', type=int)  # only process the first N images
    ap.add_argument('--pilot-size', type=int, default=450)  # how many images to pick for review
    ap.add_argument('--seed', type=int, default=42)  # random seed
    ap.add_argument('--workers', type=int, default=8)  # number of threads
    ap.add_argument('--dry-run', action='store_true')  # calculate only, write nothing
    a = ap.parse_args()  # read the options
    root = Path(a.root).resolve()  # absolute dataset path
    out = Path(a.out)  # output path
    if not root.is_dir():  # the dataset folder doesn't exist
        ap.error('root must be a directory')  # stop with a message
    paths = discover(root)  # find every image
    paths = paths[: a.limit] if a.limit else paths  # keep only the first N if --limit is set
    # Process images in parallel threads (reading files and hashing is I/O-heavy).
    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        results = list(pool.map(process, ((root, p) for p in paths)))  # inspect every image
    # Each result is (row, errors); split them into one list of rows and one flat list of errors.
    rows = [r for r, e in results]
    errors = [x for r, e in results for x in e]
    exact, edges, groups = group_duplicates(rows)  # find duplicate groups
    selected = pilot(rows, a.pilot_size, a.seed)  # pick the review images
    countries = Counter(r['country'] for r in rows)  # images per country
    status = Counter(r['annotation_status'] for r in rows)  # images per annotation status
    classes = Counter()  # boxes per damage class
    co = Counter()  # pairs of damage types
    components = defaultdict(list)  # duplicate group -> rows
    for r in rows:  # go through every row
        if r['duplicate_group']:  # it belongs to a duplicate group
            components[r['duplicate_group']].append(r)  # add it to that group
    # Duplicate groups that span more than one original split (train/val/test) = possible data leakage.
    cross_splits = sum(
        len({r['original_split'] for r in g if r['original_split']}) > 1
        for g in components.values()
    )
    # annotation files per country
    country_annotations = Counter(r['country'] for r in rows if r['annotation_path'])
    for r in rows:  # go through every row
        classes.update(json.loads(r['damage_counts']))  # add its box counts
        types = sorted(filter(None, r['damage_types'].split('|')))  # its damage types, sorted
        # Count each pair of damage types that appear together in the same image.
        for i, x in enumerate(types):
            for y in types[i + 1 :]:
                co[(x, y)] += 1
    summary = {  # numbers for summary.json and the report
        'images': len(rows),
        'countries': dict(countries),
        'annotation_status': dict(status),
        'annotation_formats': dict(Counter(r['annotation_format'] or 'missing' for r in rows)),
        'box_counts': dict(classes),
        'co_occurrence_images': {' + '.join(k): v for k, v in co.items()},
        'unreadable_images': sum('unreadable image:' in x['issue'] for x in errors),
        'exact_duplicate_extra_images': exact,
        'duplicate_components': groups,
        'duplicate_component_images': sum(map(len, components.values())),
        'cross_original_split_components': cross_splits,
        'annotation_files_by_country': dict(country_annotations),
        'near_union_edges': edges,
        'pilot_images': len(selected),
        'pilot_countries': dict(Counter(r['country'] for r in selected)),
        'sample_limit': a.limit,
        'seed': a.seed,
    }
    print(json.dumps(summary, indent=2))  # print the summary
    if a.dry_run:  # dry run: write nothing
        return  # stop here
    out.mkdir(parents=True, exist_ok=True)  # create the output folder
    csv_write(out / 'metadata.csv', rows, FIELDS)  # all images
    csv_write(out / 'pilot.csv', selected, FIELDS)  # images chosen for review
    csv_write(out / 'issues.csv', errors, ['path', 'issue'])  # problems found
    (out / 'summary.json').write_text(json.dumps(summary, indent=2))  # the summary
    # ---- Charts and a Markdown report ----
    import matplotlib  # charting library

    matplotlib.use('Agg')  # draw straight to a file, no window
    import matplotlib.pyplot as plt  # charts

    fig, ax = plt.subplots(1, 2, figsize=(12, 5))  # two charts side by side
    ax[0].barh(list(countries), list(countries.values()))  # images per country
    ax[0].set_title('Images by filename prefix')  # chart title
    ax[1].bar(list(classes), list(classes.values()))  # boxes per damage class
    ax[1].set_title('Bounding boxes by recorded class')  # chart title
    fig.tight_layout()  # fit the charts neatly
    fig.savefig(out / 'audit_charts.png', dpi=150)  # save the charts
    plt.close(fig)  # free the charts from memory

    def table(d):
        # a Markdown table, one row per item
        return '\n'.join(f'| {k} | {v} |' for k, v in d.items()) or '| None | 0 |'

    report = f"""# Dataset audit\n\nRoot: `{root}`. Images: **{len(rows)}**. {'Sample only.' if a.limit else 'All discovered images.'}\n\n## Image filename prefixes\n\n| Prefix | Images |\n|---|---:|\n{table(countries)}\n\n## Annotation files by filename prefix\n\n| Prefix | Files |\n|---|---:|\n{table(country_annotations)}\n\n## Annotation status\n\n| Status | Images |\n|---|---:|\n{table(status)}\n\n## Bounding boxes\n\n| Recorded class | Boxes |\n|---|---:|\n{table(classes)}\n\n## Co-occurrences\n\nCounts are images containing both classes.\n\n| Pair | Images |\n|---|---:|\n{table(summary['co_occurrence_images'])}\n\n## Findings\n\n- Unreadable images: {summary['unreadable_images']}; missing and invalid annotations are detailed in issues.csv.\n- Exact duplicate extra images: {exact}; perceptual duplicate components: {groups}. Components use a 64-bit difference hash at distance <= 4 and can contain false positives and false negatives.\n- Duplicate components spanning existing splits: {cross_splits}; similarity candidates require manual review.\n- Existing splits and filename prefixes do not prove scene independence or geographic provenance. No sequence IDs were inferred.\n- Numeric YOLO IDs are preserved without class mapping. Empty annotations are not road-quality labels.\n- Pilot: {len(selected)} images, seed {a.seed}; one per detected duplicate component.\n\n![Audit charts](audit_charts.png)\n"""
    (out / 'REPORT.md').write_text(report, encoding='utf-8')  # save the Markdown report


if __name__ == '__main__':
    main()  # run the audit

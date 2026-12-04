"""Create a stratified mapping review gallery and provisional manifests."""

import csv, json, random, html, sys, collections, math  # import the necessary libraries
from pathlib import Path 
from PIL import Image, ImageOps  # import the necessary libraries

ROOT = Path(__file__).resolve().parents[3] # set the root path and the integration/baseline path
sys.path.insert(0, str(ROOT)) # insert the root path into the system path
OUT = ROOT / 'integration/baseline' # set the output path and the integration/baseline path
DATA = ROOT / 'dataset' # set the data path and the dataset path
OLD = ROOT / 'integration/audit_2026-11-15'  # set the root path and the data path


def read(p):  # read the file and return the rows
    with p.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))  # read the file and return the rows


def write(p, rows, fields): # write the rows to the file
    with p.open('w', encoding='utf-8', newline='') as f: # write the rows to the file
        w = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore') # create the csv writer and ignore the extra fields
        w.writeheader() # write the header
        w.writerows(rows)  # write the rows to the file


rows = read(OLD / 'unified_metadata.csv') # read the unified metadata file
street = [r for r in rows if r['source'] == 'streetSurfaceVis'] # filter the rows by the source and set the street rows
camb = [r for r in rows if r['source'] == 'RoadSense_Cambodian']
original = read(
    DATA / 'RoadSense_Cambodian/dataset_manifest.csv'
)  # read the unified metadata, street surface vis, road sense cambodian and original  manifest files
# No inferred Good/Moderate/Poor label becomes verified.
for r in street:
    r['original_split'] = ( 
        'train' if json.loads(r['source_metadata']).get('train') == 'True' else 'test'
    )  # set the original split to train if the train flag is True else set it to test
    r['country'] = 'Germany (dataset authors report bounding-box selection)' # set the country to Germany (dataset authors report bounding-box selection)
    r['license'] = 'CC BY-SA 4.0 (dataset-level; official source and file checksums matched)' # set the license to CC BY-SA 4.0 (dataset-level; official source and file checksums matched)
    r['permission_status'] = (
        # set the country, license and permission status
        'dataset_license_evidence; intended use review pending' # set the permission status to dataset_license_evidence; intended use review pending
    )
fields = list(rows[0]) # set the fields to the list of the rows
# set the fields
for path in [ # set the paths to the street provisional, cambodian review working, unified current and gallery index html files
    OUT / 'manifests/street_provisional.csv', # set the path to the street provisional manifest
    OUT / 'manifests/cambodian_review_working.csv', # set the path to the cambodian review working manifest
    OUT / 'manifests/unified_current.csv', # set the path to the unified current manifest
    OUT / 'gallery/index.html', # set the path to the gallery index html file
]:
    if path.exists(): # if the path exists, raise an error
        raise SystemExit(
            f'Refusing to overwrite existing output: {path}' # raise an error
        )  # if the path exists, raise an error
write(
    OUT / 'manifests/street_provisional.csv', street, fields
)  # write the street provisional manifest
write(
    OUT / 'manifests/cambodian_review_working.csv', original, list(original[0])
)  # write the cambodian review working manifest
write(OUT / 'manifests/unified_current.csv', rows, fields)  # write the unified current manifest
# Balanced strata, not prevalence-weighted; seeded random image selection avoids repeated perceptual
# components.
rng = random.Random(42)
strata = collections.defaultdict(list)  # set the random number generator and the strata
for r in street:
    strata[(r['original_label'], r['surface_type'], r['original_split'])].append(
        r
    )  # add the street rows to the strata
selected = []
seen = set()  # set the selected and seen sets
for key in sorted(strata): # sort the strata and set the key to the sorted strata
    candidates = strata[key] # set the candidates to the strata
    rng.shuffle(candidates) # shuffle the candidates
    count = 0  # shuffle the candidates and set the count to 0
    for r in candidates:
        group = r['duplicate_group'] or r['image_id']  # get the group
        if group in seen:
            continue  # if the group is in the seen set, continue
        selected.append(r)
        seen.add(group)
        count += 1  # add the row to the selected set and seen set and increment the count
        if count == 3:
            break  # if the count is 3, break
folder = OUT / 'gallery'
thumbs = folder / 'thumbs'
thumbs.mkdir(exist_ok=True)  # set the folder and thumbs path and create the thumbs folder
cards = []
for r in selected:
    src = Path(r['image_path'])
    name = r['original_id'] + '.jpg'  # set the source and name
    with Image.open(src) as im: # open the image and set the im to the image
        im = ImageOps.exif_transpose(im).convert('RGB')
        im.thumbnail((480, 300)) # thumbnail the image
        im.save(
            thumbs / name,
            quality=80, # save the image to the thumbs folder
            # transpose the image and convert it to RGB and thumbnail it and save it to the thumbs
            # folder
        )
    caption = ' | '.join( # join the original id, surface type, original label, proposed quality label and original split with a pipe
        [
            r['original_id'], # add the original id to the caption
            r['surface_type'], # add the surface type to the caption
            r['original_label'], # add the original label to the caption
            'proposed ' + r['proposed_quality_label'], # add the proposed quality label to the caption
            r['original_split'], # add the original split to the caption
        ]
    )
    cards.append(
        '<figure><img loading="lazy" src="thumbs/'
        + html.escape(name) # add the name to the card
        + '"><figcaption>' # add the figcaption to the card
        + html.escape(caption) # add the caption to the card
        + '</figcaption></figure>' # add the figure to the card
    )  # add the card to the cards list
(folder / 'index.html').write_text(
    '<!doctype html><meta charset="utf-8"><title>StreetSurfaceVis mapping review</title><style>body{font:16px system-ui;margin:2rem}main{display:grid;grid-template-columns:repeat(auto-fill,minmax(260px,1fr));gap:1rem}figure{margin:0;border:1px solid #ccc;padding:.5rem}img{width:100%;height:190px;object-fit:contain}figcaption{font-size:.86rem}</style><h1>StreetSurfaceVis mapping review</h1><p>Seed 42; up to three images per original rating, surface type and source split, excluding repeated detected similarity components. Stratified for coverage, not prevalence-representative. Proposed labels are not approved; compare with the original guide.</p><main>'
    + ''.join(cards)
    + '</main>',
    encoding='utf-8',
)
write(folder / 'selection.csv', selected, fields)  # write the selected rows to the selection csv
# Direct (not transitive) cross-split perceptual candidates, with distance and geo distance.
train = [r for r in street if r['original_split'] == 'train']
test = [r for r in street if r['original_split'] == 'test']
buckets = collections.defaultdict(list)  # set the train and test rows and buckets
for r in train:
    v = int(r['dhash'], 16)  # set the v to the dhash
    for block in range(5):
        bits = 12 if block == 4 else 13
        buckets[(block, (v >> (13 * block)) & ((1 << bits) - 1))].append(
            r
        )  # set the bits and add the row to the buckets
pairs = []  # set the pairs list


def distance(a, b):  # calculate the distance between two rows
    try:
        lat1, lat2 = map(math.radians, [float(a['latitude']), float(b['latitude'])])
        dlon = math.radians(float(a['longitude']) - float(b['longitude']))
        dlat = lat1 - lat2  # set the latitude and longitude
        q = (
            math.sin(dlat / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlon / 2) ** 2
        )  # set the q
        return round(12742000 * math.asin(min(1, math.sqrt(q))), 1)  # return the distance
    except (ValueError, KeyError):
        return ''  # if the value error or key error is raised, return an empty string


for t in test:
    v = int(t['dhash'], 16)
    cands = {}  # set the v to the dhash and cands to an empty dictionary
    for block in range(5):
        bits = 12 if block == 4 else 13  # set the bits
        for r in buckets[(block, (v >> (13 * block)) & ((1 << bits) - 1))]:
            cands[r['image_id']] = r  # add the row to the cands dictionary
    for r in cands.values():
        h = (v ^ int(r['dhash'], 16)).bit_count()  # set the h to the bit count
        if h <= 4:
            pairs.append(
                {
                    'train_id': r['original_id'],
                    'test_id': t['original_id'],
                    'dhash_distance': h,
                    'exact_sha256': r['sha256'] == t['sha256'],
                    'distance_m': distance(r, t),
                    'review_decision': '',
                }
            )  #
write(
    OUT / 'reports/street_cross_split_candidates.csv',
    pairs,
    ['train_id', 'test_id', 'dhash_distance', 'exact_sha256', 'distance_m', 'review_decision'],
)  # write the pairs to the street cross split candidates csv
print(
    json.dumps(
        {
            'gallery_images': len(selected),
            'gallery_strata': len(
                set((r['original_label'], r['surface_type'], r['original_split']) for r in selected)
            ),
            'direct_cross_split_candidates': len(pairs),
            'cross_split_exact': sum(x['exact_sha256'] for x in pairs),
            'within_100m_candidates': sum(
                isinstance(x['distance_m'], float) and x['distance_m'] <= 100 for x in pairs
            ),
        },
        indent=2,
    )
)  # print the summary

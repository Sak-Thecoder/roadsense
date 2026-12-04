"""Synchronize an explicitly confirmed Cambodian review export into versioned manifests."""

import argparse, csv, datetime, json
from collections import Counter
from pathlib import Path


# import the necessary libraries
def read(path):  # read the file and return the rows
    with open(path, encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))  # read the file and return the rows


def write(path, rows, fields):
    with open(path, 'x', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
        w.writeheader()
        w.writerows(rows)  # write the rows to the file


def sync(base, old, decision):  # synchronize the base and old files and return the new rows
    if not decision.get('approve_recorded_95'):
        raise ValueError('Explicit approval of recorded labels required')
    if len(base) != 100 or len({r['image_id'] for r in base}) != 100:
        raise ValueError(
            'Expected 100 unique Cambodian records'
            # if the length of the base is not 100 or the number of unique image ids is not 100,
            # raise an error
        )
    if Counter(r['review_status'] for r in base) != Counter({'reviewed': 5, 'unreviewed': 95}):
        raise ValueError(
            'Review statuses differ from confirmed snapshot'
        )  # if the review statuses differ from the confirmed snapshot, raise an error
    pending = Counter(
        r['review_label'] for r in base if r['review_status'] == 'unreviewed'
    )  # count the number of unreviewed labels
    if pending != Counter({'Good': 39, 'Moderate': 40, 'Poor': 15, 'Uncertain': 1}):
        raise ValueError(
            'Label values differ from confirmed snapshot'
        )  # if the label values differ from the confirmed snapshot, raise an error
    if sum(r['source'] == 'self_collected' for r in base) != 50:
        raise ValueError(
            'Self-collected count differs from confirmed snapshot'
        )  # if the self-collected count differs from the confirmed snapshot, raise an error
    for r in base:
        if r['review_status'] == 'unreviewed':
            r['review_status'] = 'reviewed'
            r['review_notes'] = (
                r.get('review_notes', '')
                + '; dataset owner confirmed previously recorded label; review date and reviewer name not supplied'
            ).strip(
                '; '
                # if the review status is unreviewed, set the review status to reviewed and add the
                # review notes
            )
        if r['source'] == 'self_collected' and decision.get('authorize_self_collected_50'):
            r['training_permission'] = 'confirmed'
            r['rights_notes'] = (
                r.get('rights_notes', '')
                + '; dataset owner confirmed ownership and RoadSense training use'
            ).strip(
                '; '
                # if the source is self-collected and the authorize self-collected 50 flag is set,
                # set the training permission to confirmed and add the rights notes
            )
    byid = {r['image_id']: r for r in base}
    used = 0  # create a dictionary of image ids to rows and set the used count to 0
    for r in old:
        if r['source'] != 'RoadSense_Cambodian':
            continue  # if the source is not RoadSense_Cambodian, continue
        c = byid.get(r['original_id'])  # get the row by the original id
        if not c:
            raise ValueError('Missing Cambodian record ' + r['original_id']) # raise an error if the record is missing
        r['verified_quality_label'] = c['review_label'] # set the verified quality label to the review label
        r['label_status'] = c['review_status'] # set the label status to the review status
        r['reviewer'] = c['reviewer'] # set the reviewer to the reviewer
        r['review_date'] = c['review_date'] # set the review date to the review date
        r['permission_status'] = c['training_permission'] # set the permission status to the training permission
        r['source_metadata'] = json.dumps(c, ensure_ascii=False, sort_keys=True) # set the source metadata to the source metadata
        reasons = [] # initialize the reasons list
        if c['review_label'] not in ('Good', 'Moderate', 'Poor'):
            reasons.append( # add the reason to the list if the review label is not in the list
                'not_three_class'
            )  # if the review label is not in the list, add the reason to the list
        if c['training_permission'] != 'confirmed':
            reasons.append( # add the reason to the list if the training permission is not confirmed
                'training_permission_unconfirmed'
            )  # if the training permission is not confirmed, add the reason to the list
        if not c['reviewer'] or not c['review_date']:
            reasons.append(
                'reviewer_or_date_missing'
            )  # if the reviewer or review date is missing, add the reason to the list
        if not c['group_id']:
            reasons.append(
                'capture_group_unverified'
            )  # if the capture group is missing, add the reason to the list
        if r.get('duplicate_group'):
            reasons.append(
                'duplicate_candidate_review'
            )  # if the duplicate group is not empty, add the reason to the list
        if c['image_id'] == 'CAM023':
            reasons.append(
                'exact_duplicate_of_CAM022'
            )  # if the image id is 'CAM023', add the reason to the list
        r['exclusion_reasons'] = '|'.join(reasons)
        r['eligible'] = str(not reasons)
        used += 1
    if used != 100:
        raise ValueError(
            'Unified metadata did not contain 100 Cambodian records'
        )  # if the used count is not 100, raise an error
    return base, old


def main():  # main function to synchronize the base and old files and return the new rows
    p = argparse.ArgumentParser() # create the argument parser and add the cambodian, unified and confirmation arguments
    p.add_argument('--cambodian', required=True) # add the cambodian argument
    p.add_argument('--unified', required=True) # add the unified argument
    p.add_argument('--confirmation', required=True) # add the confirmation argument
    p.add_argument('--output', required=True) # add the output argument
    a = p.parse_args()
    out = Path(a.output) # set the output path and the output directory
    if out.exists():
        p.error('Output already exists; choose a new version')
    base, rows = sync(
        read(a.cambodian), read(a.unified), json.loads(Path(a.confirmation).read_text())
    )
    out.mkdir(
        parents=True
        # read the cambodian and unified files, synchronize the base and old files and return the
        # new rows
    )
    write(out / 'cambodian_reviewed.csv', base, list(base[0])) # write the base to the cambodian reviewed file
    write(out / 'unified_metadata.csv', rows, list(rows[0])) # write the rows to the unified metadata file
    write(
        out / 'training_ready.csv',
        [r for r in rows if str(r['eligible']).lower() == 'true'],
        list(rows[0]), # write the rows to the training ready file
    )
    print(
        json.dumps( # write the base and rows to the output files
            {
                'reviewed': Counter(r['review_status'] for r in base), # count the number of reviewed labels
                'verified_labels': Counter(r['review_label'] for r in base), # count the number of verified labels
                'permission_by_source': Counter( # count the number of permission by source
                    (r['source'], r['training_permission']) for r in base
                ).__str__(),
                'cambodian_ready': sum(
                    r['source'] == 'RoadSense_Cambodian' and str(r['eligible']).lower() == 'true'
                    for r in rows
                ),
            },
            indent=2, # indent the output
        )
    )  # write the base and rows to the output files


if __name__ == '__main__':
    main()

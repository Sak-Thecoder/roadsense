"""Apply a corrected Cambodian review CSV into a new unified manifest version."""

import argparse, csv, json, datetime
from pathlib import Path


# import the necessary libraries
def read(p):
    with open(p, newline='', encoding='utf-8-sig') as f: # read the file and return the rows in a list of dictionaries
        return list(csv.DictReader(f))  # read the file and return the rows


def write(p, rows, fields): 
    with open(p, 'x', newline='', encoding='utf-8') as f: # write the rows to the file
        w = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore') # create the csv writer and ignore the extra fields
        w.writeheader() # write the header
        w.writerows(rows)  # write the rows to the file


def apply(review, rows):
    records = {r['image_id']: r for r in review}  # create a dictionary of the records
    if len(records) != 100 or len(review) != 100: # if the number of records is not 100 or the number of review is not 100, raise an error
        raise ValueError('Review file must have 100 unique IDs') # raise an error
    matched = 0  # initialize the matched count
    for row in rows:
        if row['source'] != 'RoadSense_Cambodian': # if the source is not RoadSense_Cambodian, continue
            continue
        c = records.get(row['original_id'])  # get the record from the dictionary
        if c is None:
            raise ValueError(
                'Missing ' + row['original_id'] # if the record is missing, raise an error
            )  # if the record is missing, raise an error
        if c['review_label'] not in ('Good', 'Moderate', 'Poor', 'Uncertain', 'Reject') or c[
            'review_status'
        ] not in ('reviewed', 'unreviewed'): # if the review label or status is invalid, raise an error
            raise ValueError(
                'Invalid review label or status' # raise an error
            )  # if the review label or status is invalid, raise an error
        if c['review_date']:
            try:
                datetime.date.fromisoformat(
                    c['review_date'] # try to convert the review date to a date
                )  # try to convert the review date to a date
            except ValueError:
                raise ValueError(
                    'Review date must be YYYY-MM-DD' # raise an error
                )  # if the review date is invalid, raise an error
        if (
            c['source'] == 'cambodia_online'
            and c['training_permission'] == 'confirmed'
            and not c.get('rights_notes', '').strip()
        ):
            raise ValueError(
                'Online permission confirmation requires evidence in rights_notes'
                # if the training permission is confirmed and the rights notes are empty, raise an error
            )
        row.update( # update the row with the review information
            verified_quality_label=c['review_label'] if c['review_status'] == 'reviewed' else '', # if the review status is reviewed, update the verified quality label
            label_status=c['review_status'], # update the label status
            reviewer=c['reviewer'], # update the reviewer
            review_date=c['review_date'], # update the review date
            capture_group=c['group_id'], # update the capture group
            permission_status=c['training_permission'], # update the permission status
            source_metadata=json.dumps(c, ensure_ascii=False, sort_keys=True), # update the source metadata
        )  # update the row with the review information
        reasons = [] # initialize the reasons list
        if c['review_status'] != 'reviewed' or c['review_label'] not in ( # if the review status is not reviewed or the review label is not in the list, add the reason to the list
            'Good',
            'Moderate',
            'Poor',
        ):
            reasons.append( # add the reason to the list if the review status is not reviewed or the review label is not in the list
                'not_reviewed_three_class'
                # if the review status is not reviewed or the review label is not in the list, add
                # the reason to the list
            )
        if c['training_permission'] != 'confirmed': # if the training permission is not confirmed, add the reason to the list
            reasons.append( # add the reason to the list if the training permission is not confirmed
                'training_permission_unconfirmed'
            )  # if the training permission is not confirmed, add the reason to the list
        if not c['reviewer'] or not c['review_date']: # if the reviewer or review date is missing, add the reason to the list
            reasons.append(
                'reviewer_or_date_missing'  
            )  # if the reviewer or review date is missing, add the reason to the list
        if not c['group_id']: # if the capture group is missing, add the reason to the list
            reasons.append(
                'capture_group_unverified' # add the reason to the list if the capture group is missing
            )  # if the capture group is missing, add the reason to the list
        if row.get('duplicate_group'):
            reasons.append( # add the reason to the list if the duplicate group is not empty
                'duplicate_candidate_review' # add the reason to the list if the duplicate group is not empty
            )  # if the duplicate group is not empty, add the reason to the list
        if c['image_id'] == 'CAM023': # if the image id is 'CAM023', add the reason to the list
            reasons.append(
                'exact_duplicate_of_CAM022' # add the reason to the list if the image id is 'CAM023'
            )  # if the image id is 'CAM023', add the reason to the list
        row['exclusion_reasons'] = '|'.join(reasons)
        row['eligible'] = str(not reasons)
        matched += 1
    if matched != 100:
        raise ValueError(
            'Unified metadata must have 100 Cambodian records'
        )  # if the matched count is not 100, raise an error
    return rows # return the rows


def main(): 
    p = argparse.ArgumentParser() # create the argument parser and add the review, unified and output arguments
    p.add_argument('--review', required=True) # add the review argument
    p.add_argument('--unified', required=True) # add the unified argument
    p.add_argument('--output', required=True) # add the output argument
    a = p.parse_args()
    out = Path(a.output)  # parse the arguments
    if out.exists(): # if the output directory exists, raise an error
        p.error('Choose a new output directory')
    review = read(a.review) # read the review file
    rows = apply(review, read(a.unified)) # apply the review to the unified file
    out.mkdir(parents=True) # create the output directory
    write(out / 'unified_metadata.csv', rows, list(rows[0])) # write the unified metadata to the file
    write(
        out / 'training_ready.csv',
        [r for r in rows if r['eligible'].lower() == 'true'],
        list(rows[0]), # write the training ready metadata to the file
    )
    print('Updated Cambodian records:', len(review))
    print(
        'Eligible:',
        sum(r['eligible'].lower() == 'true' for r in rows),
        # read the review and unified files, apply the review to the unified file, and write the
        # output files
    )


if __name__ == '__main__':
    main()

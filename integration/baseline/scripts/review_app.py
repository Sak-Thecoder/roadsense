"""Correct the saved Cambodian decisions without reopening or relabeling originals."""

import csv, datetime, json, sys  # import the csv, datetime, json and sys modules
from pathlib import Path
import pandas as pd
import streamlit as st

BASE = Path(__file__).resolve().parents[1]  # set the base path
st.title('RoadSense Cambodian label corrections')  # set the title
st.caption(
    'Your confirmed labels are prefilled. Edit only what needs correction; review and training permission are separate.'
)  # set the caption
source = Path(
    st.sidebar.text_input(
        'Review CSV', str(BASE / 'manifests/owner_confirmed/cambodian_reviewed.csv')
    )
)  # set the source path
if not source.exists():
    st.error('Review CSV not found')
    st.stop()
with source.open(newline='', encoding='utf-8-sig') as f:
    rows = list(csv.DictReader(f))  # read the rows from the source file
cols = [
    'image_id',
    'source',
    'review_label',
    'review_status',
    'reviewer',
    'review_date',
    'group_id',
    'training_permission',
    'rights_notes',
    'review_notes',
]  # set the columns list
data = pd.DataFrame(
    [{k: r.get(k, '') for k in cols} for r in rows]
)  # set the data to the dataframe
st.write(
    'Recorded labels:', data['review_label'].value_counts().to_dict()
)  # write the recorded labels
st.info(
    'Leave an unknown inspection date blank. CAM022 and CAM023 are identical; both records stay in the dataset.'
)  # set the info
edited = st.data_editor(
    data,
    hide_index=True,
    num_rows='fixed',
    column_config={
        'image_id': st.column_config.TextColumn(disabled=True),
        'source': st.column_config.TextColumn(disabled=True),
        'review_label': st.column_config.SelectboxColumn(
            options=['Good', 'Moderate', 'Poor', 'Uncertain', 'Reject']
        ),
        'review_status': st.column_config.SelectboxColumn(options=['reviewed', 'unreviewed']),
        'training_permission': st.column_config.SelectboxColumn(
            options=['confirmed', 'unconfirmed', 'denied']
        ),
    },
    use_container_width=True,
)  # set the edited data
if st.button('Save a new version'):
    values = edited.to_dict('records')
    changed = {v['image_id']: v for v in values}  # set the values and changed to the dictionary
    for r in rows:
        if r['image_id'] in changed:  # if the image id is in the changed dictionary
            for k in cols[2:]:
                r[k] = str(
                    changed[r['image_id']].get(k, '') or ''
                )  # set the k to the changed dictionary
    out = BASE / 'manifests' / 'review_versions'
    out.mkdir(exist_ok=True)
    file = out / (
        'review_' + datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f') + '.csv'
    )  # set the out path and create the out folder and file
    with file.open('x', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)  # write the rows to the file
    st.success(
        f'Saved {file}. Run the import command in the README to synchronize it with unified metadata.'
    )  # set the success

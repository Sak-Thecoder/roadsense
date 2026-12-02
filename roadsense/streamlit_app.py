"""Human review of a pilot CSV; decisions are stored separately from metadata.

Run with:  streamlit run roadsense/streamlit_app.py
Streamlit re-runs this whole script from top to bottom on every button click;
`st.session_state` keeps values (like the current image index) between runs.
"""

import csv  # read and write CSV files
import os  # replace files safely
import tempfile  # temporary file for safe saving
from pathlib import Path  # file paths that work on every OS
import streamlit as st  # Streamlit: turns this script into a web page
from PIL import Image, ImageOps  # open images and fix rotation

st.set_page_config(page_title='RoadSense review', layout='wide')  # browser tab title and wide layout
st.title('RoadSense road-quality review')  # page heading
st.caption(  # small explanation under the heading
    'Review the road surface visually. Damage annotations and empty annotations do not determine quality.'
)
# sidebar box for the pilot CSV path
pilot_path = Path(st.sidebar.text_input('Pilot CSV', 'work/full/pilot.csv'))
# sidebar box for the labels CSV path
labels_path = Path(st.sidebar.text_input('Label progress CSV', 'work/full/pilot_labels.csv'))
if not pilot_path.is_file():  # pilot file doesn't exist
    st.info('Enter the path to an existing pilot CSV.')  # ask for a valid path
    st.stop()  # stop drawing the page here
with pilot_path.open(newline='', encoding='utf-8-sig') as f:  # open the pilot CSV
    rows = list(csv.DictReader(f))  # load every row
if not rows:  # nothing to review
    st.warning('Pilot is empty.')  # show a warning
    st.stop()  # stop drawing the page here
labels = {}  # image ID -> label already given
if labels_path.exists():  # earlier progress exists
    with labels_path.open(newline='', encoding='utf-8-sig') as f:  # open it
        # load the saved labels
        labels = {r['image_id']: r['quality_label'] for r in csv.DictReader(f)}
valid = {'Good', 'Moderate', 'Poor', 'Uncertain', 'Reject'}  # labels a reviewer can choose
counts = {v: sum(x == v for x in labels.values()) for v in valid}  # how many images have each label
# progress in the sidebar
st.sidebar.write(f"Reviewed: {sum(r['image_id'] in labels for r in rows)} / {len(rows)}")
st.sidebar.write(counts)  # label counts in the sidebar
# On first load, start at the first image that has not been reviewed yet.
if 'idx' not in st.session_state:  # first run of this session
    st.session_state.idx = next((i for i, r in enumerate(rows) if r['image_id'] not in labels), 0)
st.session_state.idx = min(st.session_state.idx, len(rows) - 1)  # keep the index inside the list
a, b, c = st.columns([1, 1, 4])  # three columns for the buttons
if a.button('Previous'):  # 'Previous' button clicked
    st.session_state.idx = max(0, st.session_state.idx - 1)  # go back one photo
if b.button('Next'):  # 'Next' button clicked
    st.session_state.idx = min(len(rows) - 1, st.session_state.idx + 1)  # go forward one photo
row = rows[st.session_state.idx]  # the current row
st.subheader(f"{st.session_state.idx+1} / {len(rows)} — {row['original_id']}")  # photo number and ID
st.write(  # source, country and current decision
    f"Source: {row['source']} · Country/prefix: {row['country']} · Current decision: {labels.get(row['image_id'], 'Not reviewed')}"
)
try:  # a broken image ends up in except
    with Image.open(row['image_path']) as im:  # open the photo
        # show it upright, full width
        st.image(ImageOps.exif_transpose(im), use_container_width=True)
except OSError as e:  # the photo could not be opened
    st.error(f'Cannot open image: {e}')  # show the error instead
# damage boxes recorded for this photo
st.caption('Recorded damage categories: ' + (row.get('damage_types') or 'none recorded'))
cols = st.columns(5)  # five columns for the label buttons
# one button per label
for col, label in zip(cols, ('Good', 'Moderate', 'Poor', 'Uncertain', 'Reject')):
    if col.button(label, key=label, use_container_width=True):  # this button was clicked
        labels[row['image_id']] = label  # store the label
        labels_path.parent.mkdir(parents=True, exist_ok=True)  # create the labels folder if needed
        # Save safely: write a temporary file, then atomically replace the labels CSV.
        # create a temp file next to the labels CSV
        fd, tmp = tempfile.mkstemp(dir=labels_path.parent, suffix='.csv')
        try:  # always clean up the temp file
            with os.fdopen(fd, 'w', newline='', encoding='utf-8') as f:  # write into the temp file
                # CSV writer with two columns
                w = csv.DictWriter(f, fieldnames=['image_id', 'quality_label'])
                w.writeheader()  # write the column names
                # write all labels, sorted by ID
                w.writerows({'image_id': k, 'quality_label': v} for k, v in sorted(labels.items()))
            os.replace(tmp, labels_path)  # replace the labels CSV in one step
        finally:  # runs even if saving failed
            if os.path.exists(tmp):  # temp file still there
                os.unlink(tmp)  # delete it
        # Move to the next image and redraw the page.
        st.session_state.idx = min(st.session_state.idx + 1, len(rows) - 1)
        st.rerun()  # redraw the page now

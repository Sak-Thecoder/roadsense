"""Local desktop labeling UI. Saves each decision to the index CSV.

Shows one photo at a time (Tkinter window) with buttons Good / Moderate / Poor /
Uncertain. Every click is saved immediately, so no work is lost if the window closes.
"""

import argparse  # read command-line options
import os  # replace files safely
import tempfile  # temporary file for safe saving
import tkinter as tk  # Tkinter: Python's built-in window toolkit
from pathlib import Path  # file paths that work on every OS
from tkinter import messagebox  # pop-up error messages
from PIL import Image, ImageOps, ImageTk  # open images and show them in Tkinter
from roadsense.pipeline import FIELDS, LABELS, read_csv, write_csv  # CSV helpers from the pipeline


def main():
    parser = argparse.ArgumentParser(description=__doc__)  # command-line options
    # the CSV to label
    parser.add_argument('--input', required=True, help='Index CSV to update in place')
    args = parser.parse_args()  # read the options
    path = Path(args.input).resolve()  # absolute path to the CSV
    rows = read_csv(path)  # load every row
    if not rows:  # nothing to label
        parser.error('Index is empty')  # stop with a message
    root = tk.Tk()  # create the window
    root.title('RoadSense manual quality review')  # window title
    # Start at the first unlabelled image. A one-item list is used so inner functions can change it.
    index = [next((i for i, r in enumerate(rows) if not r.get('quality_label')), 0)]
    title = tk.Label(root, wraplength=900)  # label for the file name and info
    title.pack()  # add it to the window
    preview = tk.Label(root)  # label that shows the photo
    preview.pack()  # add it to the window
    status = tk.Label(root)  # label for the progress text
    status.pack()  # add it to the window

    def render():
        """Show the current image and progress."""
        row = rows[index[0]]  # the current row
        title.config(  # show the file name and its damage boxes
            text=f"{index[0]+1}/{len(rows)}  {row['original_path']}\nSource: {row['source']}   Damage annotations: {row.get('damage_types') or 'none recorded'}"
        )
        try:  # a broken image ends up in except
            with Image.open(row['original_path']) as im:  # open the photo
                im = ImageOps.exif_transpose(im).convert('RGB')  # upright, in colour
                im.thumbnail((900, 600))  # shrink it to fit 900x600
                # Keep a reference on the widget, otherwise Python frees the image and it disappears.
                preview.image = ImageTk.PhotoImage(im)
                preview.config(image=preview.image, text='')  # show it
        except OSError as exc:  # the photo could not be opened
            preview.config(image='', text=f'Cannot open image: {exc}')  # show the error instead
        done = sum(bool(r.get('quality_label')) for r in rows)  # number of labelled rows
        status.config(  # update the progress text
            text=f"Reviewed: {done}/{len(rows)}   Current: {row.get('quality_label') or 'Unlabeled'}"
        )

    def save(label):
        """Store the label and save the CSV safely: write a temporary file, then replace the original."""
        old = rows[index[0]].get('quality_label', '')  # remember the old label in case saving fails
        rows[index[0]]['quality_label'] = label  # set the new label
        tmp = None  # path of the temporary file
        try:  # failures end up in except
            # create an empty temp file next to the CSV
            with tempfile.NamedTemporaryFile(dir=path.parent, delete=False, suffix='.csv') as f:
                tmp = f.name  # remember its name
            # Preserve columns added by a user or later pipeline stage.
            write_csv(tmp, rows, list(rows[0].keys()))
            # os.replace is atomic: the CSV is either fully old or fully new, never half-written.
            os.replace(tmp, path)
        except OSError as exc:  # saving failed
            rows[index[0]]['quality_label'] = old  # undo the label change
            if tmp and os.path.exists(tmp):  # a temp file was created
                os.unlink(tmp)  # delete it
            messagebox.showerror('Save failed', str(exc))  # show the error
            return  # stay on this photo
        index[0] = min(index[0] + 1, len(rows) - 1)  # go to the next photo
        render()  # show it

    buttons = tk.Frame(root)  # row of buttons
    buttons.pack()  # add it to the window
    for label in ('Good', 'Moderate', 'Poor', 'Uncertain'):  # one button per label
        # `label=label` captures the current value; without it every button would use the last label.
        tk.Button(buttons, text=label, command=lambda label=label: save(label)).pack(side='left')

    def move(n):  # move n photos forward or back
        index[0] = max(0, min(len(rows) - 1, index[0] + n))  # stay within the first and last photo
        render()  # show it

    tk.Button(buttons, text='Previous', command=lambda: move(-1)).pack(side='left')  # back button
    tk.Button(buttons, text='Next', command=lambda: move(1)).pack(side='left')  # forward button
    render()  # show the first photo
    root.mainloop()  # keep the window open and react to clicks


if __name__ == '__main__':
    main()  # start the labelling window

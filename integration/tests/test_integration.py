import csv, subprocess, sys, tempfile, unittest, zipfile
from pathlib import Path
from PIL import Image

SCRIPT = Path(__file__).resolve().parents[1] / 'scripts' / 'audit_integration.py'  # get the script


class IntegrationTests(unittest.TestCase):  # test the integration
    def test_manifest_review_permissions_and_no_overwrite(
        self,
    ):  # test the manifest review permissions and no overwrite
        with tempfile.TemporaryDirectory() as d:  # create a temporary directory
            root = Path(d) / 'data'
            rdd = root / 'RDD_SPLIT/train'
            (rdd / 'images').mkdir(parents=True)
            (rdd / 'labels').mkdir()  # create the directories
            img = rdd / 'images/Japan_001.jpg'
            Image.new('RGB', (15, 15), 'red').save(img)
            (rdd / 'labels/Japan_001.txt').write_text(
                '0 .5 .5 .1 .1\n'
            )  # create the image and label
            street = root / 'streetSurfaceVis'
            (street / 's_1024').mkdir(parents=True)
            Image.new('RGB', (15, 15), 'blue').save(
                street / 's_1024/1.jpg'
            )  # create the street directory
            (street / 'streetSurfaceVis_v1_0.csv').write_text(
                'mapillary_image_id,train,surface_quality,user_name\n1,False,good,A\n'
            )  # create the street csv
            cam = root / 'RoadSense_Cambodian' # create the cambodian directory
            cam.mkdir() # create the cambodian directory
            with zipfile.ZipFile(cam / 'cambodia_road.zip', 'w') as z:
                z.write(img, 'photos/a.jpg')  # create the zip file
            with (cam / 'dataset_manifest.csv').open('w', newline='') as f:  # create the manifest
                w = csv.DictWriter(
                    f,
                    fieldnames=[ # create the fieldnames
                        'path_in_archive', # create the path in archive
                        'image_id', # create the image id
                        'review_status', # create the review status
                        'review_label', # create the review label
                        'training_permission',
                    ], # create the training permission
                )
                w.writeheader() # write the header
                w.writerow(
                    dict( # create the dictionary
                        path_in_archive='photos/a.jpg', # create the path in archive
                        image_id='1', # create the image id
                        review_status='reviewed',
                        review_label='Poor', # create the review label
                        training_permission='unconfirmed', # create the training permission
                    )
                )  # create the writer
            out = Path(d) / 'out'
            cmd = [ # create the command
                sys.executable, # create the executable 
                str(SCRIPT), # create the script
                '--dataset-root', # create the dataset root
                str(root), # create the root
                '--output', # create the output
                str(out), # create the output
            ]  # create the output
            run = subprocess.run(cmd, capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, run.stderr)  # run the command
            rows = list(csv.DictReader((out / 'unified_metadata.csv').open()))
            self.assertEqual(len(rows), 3)  # get the rows
            s = next(r for r in rows if r['source'] == 'streetSurfaceVis') # get the street row
            self.assertEqual(s['original_split'], 'non_train') # check the original split
            self.assertEqual(s['proposed_quality_label'], 'Good') # check the proposed quality label
            self.assertEqual(s['verified_quality_label'], '')  # get the street row
            c = next(r for r in rows if r['source'] == 'RoadSense_Cambodian') # get the cambodian row
            self.assertEqual(c['verified_quality_label'], 'Poor') # check the verified quality label
            self.assertEqual(c['eligible'], 'False')  # get the cambodian row
            self.assertEqual(
                len(list(csv.DictReader((out / 'training_ready.csv').open()))), 0
            )  # get the training ready row
            self.assertNotEqual(
                subprocess.run(cmd, capture_output=True).returncode, 0
            )  # run the command and check if the return code is not 0


if __name__ == '__main__':
    unittest.main()

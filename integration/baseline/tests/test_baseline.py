import csv, json, unittest, importlib.util
from pathlib import Path

# set the path to the tests folder
P = Path(__file__).resolve().parents[1]


# load the script
def load(name):
    # load the script
    spec = importlib.util.spec_from_file_location(name, P / 'scripts' / f'{name}.py')
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def read(p):
    # read the file and return the rows
    with p.open(newline='', encoding='utf8') as f:
        return list(csv.DictReader(f))


# test the baseline
class BaselineTests(unittest.TestCase):
    # if the cambodian review working and unified current manifests are not present, skip the test
    @unittest.skipUnless(
        all(
            (P / 'manifests' / name).is_file()
            for name in ('cambodian_review_working.csv', 'unified_current.csv')
        ),
        # requires the local cambodian and unified research manifests
        'Requires the local Cambodian and unified research manifests',
    )
    # test the approval required and separate online rights
    def test_approval_required_and_separate_online_rights(self):
        # load the sync cambodian script, read the cambodian review working and unified current
        # manifests
        m = load('sync_cambodian')
        cam = read(P / 'manifests/cambodian_review_working.csv')
        unified = read(P / 'manifests/unified_current.csv')
        # if the sync fails, raise an error
        with self.assertRaises(ValueError):
            m.sync(cam, unified, {})
        # sync the cambodian and unified manifests
        cam, unified = m.sync(
            cam, unified, {'approve_recorded_95': True, 'authorize_self_collected_50': True}
        )
        # check if the number of reviewed labels is 100
        self.assertEqual(sum(r['review_status'] == 'reviewed' for r in cam), 100)
        # check if the training permission is unconfirmed for the cambodia online source
        self.assertTrue(
            all(
                r['training_permission'] == 'unconfirmed'
                for r in cam
                if r['source'] == 'cambodia_online'
            )
        )
        # check if the training permission is confirmed for the self collected source
        self.assertTrue(
            all(
                r['training_permission'] == 'confirmed'
                for r in cam
                if r['source'] == 'self_collected'
            )
        )
        # check if the exact duplicate of CAM022 is in the exclusion reasons
        dup = next(r for r in unified if r['original_id'] == 'CAM023')
        self.assertIn('exact_duplicate_of_CAM022', dup['exclusion_reasons'])
        # check if the eligible is False for the RoadSense_Cambodian source
        self.assertFalse(
            any(r['eligible'] == 'True' for r in unified if r['source'] == 'RoadSense_Cambodian')
        )

    # if the street provisional manifest is not present, skip the test
    @unittest.skipUnless(
        (P / 'manifests/street_provisional.csv').is_file(),
        # requires the local StreetSurfaceVis research manifest
        'Requires the local StreetSurfaceVis research manifest',
    )
    # test the street mapping unverified and test preserved
    def test_street_mapping_unverified_and_test_preserved(self):
        # read the street provisional manifest and check if the length is 9122
        rows = read(P / 'manifests/street_provisional.csv')
        self.assertEqual(len(rows), 9122)
        # check if the number of test rows is 776
        self.assertEqual(sum(r['original_split'] == 'test' for r in rows), 776)
        # check if the verified quality label is not present for all rows
        self.assertTrue(all(not r['verified_quality_label'] for r in rows))
        # check if the number of Good rows is 4908
        self.assertEqual(sum(r['proposed_quality_label'] == 'Good' for r in rows), 4908)


# run the tests
if __name__ == '__main__':
    unittest.main()

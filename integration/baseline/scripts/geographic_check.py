"""Report each StreetSurfaceVis test image's nearest training coordinate."""

import csv, math, argparse 
from scipy.spatial import cKDTree  # import the cKDTree from the scipy library for calculating the distances between the training and test images

p = argparse.ArgumentParser() # create the argument parser and add the input and output arguments
p.add_argument('--input', required=True)
p.add_argument('--output', required=True)
a = p.parse_args()
with open(a.input, newline='', encoding='utf8') as f:
    rows = [
        r for r in csv.DictReader(f) if r['source'] == 'streetSurfaceVis' # filter the rows by the source
    ]  # read the input file and filter the rows by the source
train = [r for r in rows if r['original_split'] == 'train'] 
test = [r for r in rows if r['original_split'] == 'test']  # filter the rows by the original split


def xyz(r):
    lat, lon = map(math.radians, (float(r['latitude']), float(r['longitude'])))
    return [
        math.cos(lat) * math.cos(lon), # convert the latitude and longitude to radians
        math.cos(lat) * math.sin(lon), # convert the latitude and longitude to radians
        math.sin(lat),
    ]  # convert the latitude and longitude to radians


ds, indices = cKDTree([xyz(r) for r in train]).query([xyz(r) for r in test]) # calculate the distances between the training and test images
distances = [12742000 * math.asin(min(1, float(d) / 2)) for d in ds]  # calculate the distances
with open(a.output, 'x', newline='', encoding='utf8') as f:
    w = csv.DictWriter(f, fieldnames=['test_id', 'nearest_train_id', 'distance_m']) # write the output file
    w.writeheader() # write the header
    w.writerows( # write the rows
        {
            'test_id': r['original_id'], # write the test id
            'nearest_train_id': train[int(i)]['original_id'], # write the nearest train id
            'distance_m': round(d, 1),
        } # write the distance
        for r, i, d in zip(test, indices, distances) # write the rows
    )  # write the output file
print(  
    'Minimum distance (m):',
    round(min(distances), 1), # print the minimum distance
    'test images within 1 km:',
    sum(d < 1000 for d in distances), # print the number of test images within 1 km
)  # print the minimum distance and the number of test images within 1 km

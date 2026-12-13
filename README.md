# Camera-Based Runway and Pose Estimation as a GPS/ILS Backup

Estimating an aircraft's position relative to a runway from a single camera,
as a vision-based backup for GPS/ILS during landing approach.

## Pipeline
frame → runway segmentation (SegFormer) → corner extraction → PnP pose → Kalman filter (video) → evaluation

## Why this is hard
Four runway corners define the pose, but a 1-pixel corner error becomes ~100 m of range error at 1.5 km (see results). Range is the weak axis, so the project studies how segmentation quality, distance and weather affect pose accuracy, and how temporal filtering helps.

## Repo structure
runway-pose/
├── README.md
├── research_log.md
├── requirements.txt
├── .gitignore
├── configs/
│   └── default.yaml        # runway dims, camera K, paths, hyperparameters
├── data/                   # gitignored
├── src/
│   ├── data/               # dataset.py, splits.py          (partner)
│   ├── augment/            # degradations.py, later gan/    (partner)
│   ├── viz/                # overlay.py, small demo UI      (partner)
│   ├── segmentation/       # model.py, train.py, infer.py   (me)
│   ├── geometry/           # corners.py, pnp.py, camera.py  (me)
│   ├── tracking/           # kalman.py                      (me)
│   └── eval/               # metrics.py, sweeps.py          (me)
├── notebooks/              # exploration and analysis
├── results/                # figures and tables (commit), weights (don't)
└── docs/                   # proposal, report

## Status
- [x] Geometry: projection, PnP, mask → corners
- [x] Kalman filter on simulated approaches
- [ ] Dataset loader (LARD)
- [ ] Segmentation baseline
- [ ] Pose on predicted corners
- [ ] Weather robustness
- [ ] Demo interface

## Setup
pip install -r requirements.txt
python -m tests.test_geometry_loop

## Data
Uses the LARD dataset [DEEL-AI/LARD_V2](https://huggingface.co/datasets/DEEL-AI/LARD_V2). Not included in the repo; download it into data/.

## Team
Mahnoor Asad Khan
Laiba Fawad
Hafiza Sundas (Professor)

## Results

### test_geometry_loop
- dist  500 m | max corner error 0.4 px | pose error [along, lateral, height] = [21.2  0.   5.6] m
- dist 1000 m | max corner error 0.4 px | pose error [along, lateral, height] = [38.4  0.   5.9] m
- dist 1500 m | max corner error 0.3 px | pose error [along, lateral, height] = [12.7  0.   1.6] m
- dist 3000 m | max corner error 0.5 px | pose error [along, lateral, height] = [0.1  0.  4. ] m

### test_kalman_sim
- 4000 to -3000 m | raw RMSE [510.2  36.5  45.9] | filtered RMSE [334.5  11.8  18.2]  [along, lat, height] m
- 3000 to -2000 m | raw RMSE [308.1  22.3  27. ] | filtered RMSE [149.6   3.    8.3]  [along, lat, height] m
- 2000 to -1000 m | raw RMSE [154.5  11.9  14.2] | filtered RMSE [45.5  3.7  3.4]  [along, lat, height] m
- 1000 to  -300 m | raw RMSE [48.8  5.4  5.1] | filtered RMSE [19.5  1.6  2.2]  [along, lat, height] m

### test_attitude_ordering
3000 valid poses | old ordering correct: 100.0% | robust ordering correct: 100.0%

### test_metrics
=== corner noise 0.0 px ===
   dist_m | n | ok_% | along_med | along_p90 | lat_med | lat_p90 | height_med | height_p90 | rot_med_deg
   0-1000 | 225 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0
1000-2000 | 361 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0
2000-3000 | 326 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0
3000-4000 | 377 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0
4000-6000 | 711 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0

=== corner noise 1.0 px ===
   dist_m | n | ok_% | along_med | along_p90 | lat_med | lat_p90 | height_med | height_p90 | rot_med_deg
   0-1000 | 261 | 100.0 | 31.0 | 94.3 | 4.2 | 12.0 | 4.7 | 14.0 | 4.01
1000-2000 | 353 | 100.0 | 109.9 | 271.7 | 10.9 | 26.2 | 11.2 | 32.6 | 4.88
2000-3000 | 329 | 100.0 | 231.4 | 544.1 | 15.5 | 43.8 | 22.8 | 63.9 | 5.26
3000-4000 | 333 | 100.0 | 369.8 | 921.5 | 25.0 | 75.4 | 39.2 | 120.5 | 5.31
4000-6000 | 724 | 100.0 | 726.0 | 1901.6 | 49.8 | 151.8 | 74.1 | 189.3 | 8.70
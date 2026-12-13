# Research log

## 2026-12-12: Toy PnP Noise Sensitivity
Did: Projected a 3000x45 m runway into a camera 1.5 km out (100 m up, f=1000 px),
added Gaussian noise to the 4 corners, recovered pose with solvePnP (IPPE), 200 trials.
Saw: mean abs error [along, lateral, height]:
  0.5 px -> 61, 4, 6 m | 1 px -> 125, 9, 12 m | 5 px -> 847, 35, 68 m
Meaning: Range (along-track) is the weak axis, because depth is encoded only in
subtle perspective convergence. Lateral and height are far more robust.
Next: check how this changes with distance; build mask -> corners.

## 2026-12-13: Mask -> Corners -> Pose Loop on Perfect Masks
Did: Refactored into src/geometry. Filled the projected polygon as a mask,
recovered corners with findContours + approxPolyDP, ran PnP.
Saw: Corner error 0.3-0.5 px even with a perfect mask. Along-track error was
21, 38, 13, 0.1 m at 500, 1000, 1500, 3000 m. Lateral error 0.
Meaning: Integer pixel quantization alone adds a floor of error before the model
adds any of its own. It isn't smooth with distance (depends on where corners land).
Next: sub-pixel corner refinement (fit lines to edges) is a candidate improvement.

## Decisions

## Open Questions
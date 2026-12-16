# Aerospace Concepts for this Project
### Frame of Reference
Coordinate system relative to which position of something is measured. Position tells us how far along the target is along each axis. Consists of origin, three perpendicular axes, and a unit (meters).
In our project, the convention is:
- **origin:** center of the runway's near end on the ground
- **x-axis:** along the runway, in the landing direction
- **y-axis:** to the left from pilot's perspective
- **z-axis:**  up

Runway 3000m long and 45m has its near corners:
- (x, y, z)
- (0, 22.5, 0)
- (0, -22.5, 0)
- (3000, 22.5, 0)
- (3000, -22.5, 0)
### Camera Convention
- **origin:** camera's lens
- **x-axis:** right of image
- **y-axis:** down (image rows are counted from top)
- **z-axis:**  straight out of the lens

We need camera's convention to be converted into runway's. 
**Runway threshold:** [0, 0, 0]
**Camera position:** [-1500, 0, 100]
**Camera convention:** [0, 100, 1500]

### Plane Orientations
Every book or source uses different conventions of angles. Ours is as follows:
**Yaw:** Nose left-right (movement along up-down axis)
**Pitch:** Nose up-down (movement along left-right axis)
**Roll:** Tilt of the plane's wings (movement along the forward axis)

### Rotation Tables
A rotation matrix: a 3×3 grid of numbers that, applied to any arrow (a list of three numbers), gives that same arrow after the turn. Used because computers need a turn expressed as numbers. Columns of a rotation table are where the three axis arrows end up. A 90° yaw means:
[[ 0, -1, 0],
 [ 1,  0, 0],
 [ 0,  0, 1]]
yaw first, then pitch, then roll (the standard aerospace order).

### Pose (rotation table plus shift)
A full pose is the instruction for converting runway-frame numbers into camera-frame numbers.
`point in camera numbers = R · (point in runway numbers) + t`
R: rotation table
t: where the runway's origin appears in camera-frame numbers

### Projection Formula
For two triangles having the same shape but different sizes, we have the formula;
`v / f = y / z`
In images, pixels have (u, v) coordinates with origin at top-left. Image center is (cx, cy), the principle point. With this, the full projection formula becomes;
```u = f · x / z + cx
v = f · y / z + cy
```

### The K matrix
The projection formula packed into a table.
```
K = [[fx,  0, cx],
     [ 0, fy, cy],
     [ 0,  0,  1]]
```
Multiply it by a camera point (x, y, z) and you get three numbers: `fx·x + cx·z`, `fy·y + cy·z` and `z`. Then divide the first two by the third (z). That divide is the perspective step. Each entry sits where it does because the multiplication needs it there: row 1 builds u from x and the center, row 2 builds v from y, and row 3 just passes z along for the division.

### Field of View
The angle the camera sees from the left edge of the image to the right edge.At the image edge, the ray makes an angle of FOV/2 with the axis, and the edge sits `width/2` pixels from the center. So `width/2 = f · tan(FOV/2)`, which gives:
`f = (width / 2) / tan(FOV / 2)`
Wider FOV gives smaller f (zoomed out)
Narrower one gives larger f (zoomed in)

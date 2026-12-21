"""One-image inference: photo -> runway mask -> 4 corners -> camera position relative to the runway.
Used by the demo app. Assumes a 1024x1024 camera image with the dataset's field of view (resized if it is not)."""
import cv2
import numpy as np

from src.geometry.camera import intrinsics_from_fov
from src.geometry.corners import mask_to_corners
from src.geometry.pnp import runway_corners_3d, solve_pose

OFF, CROP, SIZE = 256, 512, 1024          # the model looks at the central 512x512 part of a 1024x1024 image
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


class RunwayPipeline:
    def __init__(self, model_dir=None, mask_fn=None):
        """model_dir: folder saved by train_segformer.py (runs/seg_b0/best). mask_fn: optional stand-in for tests,
        takes the 512x512 RGB crop and returns a 512x512 0/1 mask."""
        self.mask_fn = mask_fn
        if mask_fn is None:
            import torch
            import torch.nn.functional as F
            from transformers import SegformerForSemanticSegmentation
            self.torch, self.F = torch, F
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
            self.model = SegformerForSemanticSegmentation.from_pretrained(model_dir).to(self.device).eval()

    def _predict(self, crop):
        if self.mask_fn is not None:
            return self.mask_fn(crop)
        torch, F = self.torch, self.F
        x = ((crop.astype(np.float32) / 255 - MEAN) / STD).transpose(2, 0, 1)[None]
        with torch.no_grad():
            logits = self.model(pixel_values=torch.from_numpy(x).to(self.device)).logits
            logits = F.interpolate(logits.float(), size=(CROP, CROP), mode="bilinear", align_corners=False)
        return logits.argmax(1)[0].cpu().numpy().astype(np.uint8)

    def run(self, img_rgb, runway_length=3100.0, runway_width=46.0, fov_deg=60.0):
        img = cv2.resize(img_rgb, (SIZE, SIZE)) if img_rgb.shape[:2] != (SIZE, SIZE) else img_rgb
        mask = self._predict(img[OFF:OFF + CROP, OFF:OFF + CROP])
        corners = mask_to_corners(mask)
        out = dict(mask=mask, corners=None, camera=None, overlay=img.copy())
        tint = out["overlay"][OFF:OFF + CROP, OFF:OFF + CROP]
        tint[mask > 0] = (0.5 * tint[mask > 0] + 0.5 * np.array([255, 60, 60])).astype(np.uint8)
        cv2.rectangle(out["overlay"], (OFF, OFF), (OFF + CROP, OFF + CROP), (255, 255, 255), 1)    # the area the model looks at
        if corners is None:
            return out
        corners = corners + OFF
        out["corners"] = corners
        for k, (name, p) in enumerate(zip(["BL", "BR", "TR", "TL"], corners)):
            cv2.circle(out["overlay"], (int(p[0]), int(p[1])), 5, (0, 255, 255), -1)
        pose = solve_pose(runway_corners_3d(runway_length, runway_width), corners, intrinsics_from_fov(SIZE, SIZE, fov_deg))
        if pose is not None:
            X, Y, Z = pose[2]
            out["camera"] = dict(distance_m=float(-X), lateral_m=float(Y), height_m=float(Z))
        return out

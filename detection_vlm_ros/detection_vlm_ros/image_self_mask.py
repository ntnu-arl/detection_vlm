"""Exclude a rigid robot silhouette from instance masks in the rectified image."""

from dataclasses import dataclass, field, replace
from functools import lru_cache
from typing import List

import cv2
import numpy as np
from spark_config.config import Config

from detection_vlm_python import BoundingBox


@dataclass
class ImageSelfMaskConfig(Config):
    enabled: bool = True
    reference_size: List[int] = field(default_factory=lambda: [640, 480])
    polygon_xy: List[list] = field(default_factory=list)
    reject_overlap: float = 0.5


class ImageSelfMask:
    def __init__(self, config: ImageSelfMaskConfig) -> None:
        self.reject_overlap = config.reject_overlap
        self.reference_mask = None
        if not config.enabled or not config.polygon_xy:
            return

        if len(config.reference_size) != 2 or min(config.reference_size) <= 0:
            raise ValueError("self_mask.reference_size must be a positive [width, height]")
        if not 0.0 < config.reject_overlap <= 1.0:
            raise ValueError("self_mask.reject_overlap must be greater than zero and at most one")
        width, height = config.reference_size
        points = np.asarray(config.polygon_xy, dtype=np.int32)
        if points.shape != (len(config.polygon_xy), 2) or len(points) < 3:
            raise ValueError("self_mask.polygon_xy must contain at least three [x, y] points")
        if (points < 0).any() or (points >= [width, height]).any() or not cv2.contourArea(points):
            raise ValueError("self_mask.polygon_xy must enclose an area inside the reference image")

        mask = np.zeros((height, width), dtype=np.uint8)
        cv2.fillPoly(mask, [points], 1)
        self.reference_mask = mask

    @lru_cache(maxsize=4)
    def _region(self, height: int, width: int):
        mask = self.reference_mask
        reference_height, reference_width = mask.shape
        if height * reference_width != width * reference_height:
            return None
        if (height, width) != mask.shape:
            mask = cv2.resize(mask, (width, height), interpolation=cv2.INTER_NEAREST)
        x, y, w, h = cv2.boundingRect(mask)
        region = np.s_[y : y + h, x : x + w]
        return region, mask[region].view(np.bool_)

    def filter_detections(self, detections: List[BoundingBox], image_shape) -> List[BoundingBox]:
        if self.reference_mask is None or not detections:
            return detections
        height, width = image_shape[:2]
        mask_region = self._region(height, width)
        if mask_region is None:
            return detections
        region, blocked = mask_region

        kept = []
        for detection in detections:
            if detection.mask is None:
                kept.append(detection)
                continue
            mask = detection.mask.astype(np.bool_, copy=False)
            resized = mask.shape != (height, width)
            if resized:
                mask = cv2.resize(
                    mask.view(np.uint8), (width, height), interpolation=cv2.INTER_NEAREST
                ).view(np.bool_)
            overlap = np.count_nonzero(mask[region] & blocked)
            if not overlap and not resized:
                kept.append(detection)
                continue
            if overlap:
                if overlap >= self.reject_overlap * np.count_nonzero(mask):
                    continue
                mask = mask.copy()
                mask[region] &= ~blocked
            x, y, w, h = cv2.boundingRect(mask.view(np.uint8))
            if w and h:
                kept.append(replace(detection, x0=x, y0=y, x1=x + w, y1=y + h, mask=mask))
        return kept

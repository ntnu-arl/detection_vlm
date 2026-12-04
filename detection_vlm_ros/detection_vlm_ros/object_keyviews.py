"""Object identity and bounded visual evidence for the semantic map."""

from collections import Counter
from dataclasses import dataclass
from math import cos, radians
from typing import FrozenSet, List, Optional, Tuple

import cv2
import numpy as np

VoxelKey = Tuple[int, int, int]
SHARPNESS_KERNEL = np.ones((3, 3), dtype=np.uint8)
MAX_OBJECT_KEYVIEWS = 3


@dataclass(frozen=True, eq=False)
class KeyView:
    jpeg: bytes
    voxel_keys: FrozenSet[VoxelKey]
    bearing: np.ndarray
    quality: float


@dataclass(frozen=True)
class SemanticObjectCluster:
    center: np.ndarray
    extent: np.ndarray
    centroid: np.ndarray
    confidence: float
    voxel_keys: FrozenSet[VoxelKey]


@dataclass(frozen=True)
class MappedObject:
    object_id: int
    label: str
    cluster: SemanticObjectCluster
    views: Tuple[KeyView, ...]

    def __post_init__(self) -> None:
        if not 1 <= len(self.views) <= MAX_OBJECT_KEYVIEWS:
            raise ValueError("A mapped object needs one to three key views")

    def geometry(self) -> dict:
        return {
            "id": self.object_id,
            "label": self.label,
            "centroid": self.cluster.centroid.tolist(),
            "bounding_box": {
                "center": self.cluster.center.tolist(),
                "size": self.cluster.extent.tolist(),
            },
        }


def make_keyview(
    image: np.ndarray,
    mask: np.ndarray,
    voxel_keys: FrozenSet[VoxelKey],
    bearing: np.ndarray,
    padding: float,
    max_side: int,
) -> Optional[KeyView]:
    """Encode a context crop with an outline marking the associated instance."""
    # NumPy bool and uint8 both use one byte. OpenCV accepts the zero-copy view.
    mask = (
        mask.view(np.uint8)
        if mask.dtype == np.bool_
        else mask.astype(np.uint8, copy=False)
    )
    x, y, width, height = cv2.boundingRect(mask)
    if not width or not height:
        return None

    image_height, image_width = image.shape[:2]
    pad = round(max(width, height) * padding)
    x0, y0 = max(0, x - pad), max(0, y - pad)
    x1, y1 = min(image_width, x + width + pad), min(image_height, y + height + pad)
    crop_rgb = image[y0:y1, x0:x1]
    crop_mask = mask[y0:y1, x0:x1]
    subject_area = cv2.countNonZero(mask[y : y + height, x : x + width])
    area_score = min(1.0, np.sqrt(subject_area) / 160.0)
    support_score = min(1.0, np.sqrt(len(voxel_keys)) / 8.0)

    scale = min(1.0, max_side / max(crop_rgb.shape[:2]))
    if scale < 1.0:
        size = (
            max(1, round(crop_rgb.shape[1] * scale)),
            max(1, round(crop_rgb.shape[0] * scale)),
        )
        crop_rgb = cv2.resize(crop_rgb, size, interpolation=cv2.INTER_AREA)
        crop_mask = cv2.resize(crop_mask, size, interpolation=cv2.INTER_NEAREST)
    gray = cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2GRAY)
    mask_interior = cv2.erode(crop_mask, SHARPNESS_KERNEL).astype(bool)
    gradients = cv2.Laplacian(gray, cv2.CV_32F)[mask_interior]
    sharpness = min(1.0, float(gradients.var()) / 200.0) if gradients.size else 0.0
    clipped = x == 0 or y == 0 or x + width == image_width or y + height == image_height
    quality = 0.5 * area_score + 0.25 * sharpness + 0.25 * support_score
    if clipped:
        quality *= 0.65

    contours, _ = cv2.findContours(
        crop_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    crop = cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2BGR)
    cv2.drawContours(crop, contours, -1, (255, 255, 0), 1)
    ok, jpeg = cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 88])
    if not ok:
        return None
    return KeyView(jpeg.tobytes(), voxel_keys, bearing, quality)


class ObjectTracker:
    """Keep IDs across per-label cluster rebuilds and match views by voxel support."""

    def __init__(self, max_views: int, min_angle_deg: float) -> None:
        self.objects_by_label: dict[str, Tuple[MappedObject, ...]] = {}
        self.provisional_by_label: dict[str, int] = {}
        self.next_id = 1
        self.max_views = min(MAX_OBJECT_KEYVIEWS, max(1, max_views))
        self.bearing_scale = max(1e-6, 1.0 - cos(radians(min_angle_deg)))

    def _choose_views(
        self, candidates: List[Tuple[KeyView, int]], cluster_size: int
    ) -> Tuple[KeyView, ...]:
        # Shared voxels were selected under this 2D mask when the crop was taken.
        # Prefer crops that mostly support this object and show more of it.
        scores = [
            0.5 * view.quality
            + 0.35 * shared / len(view.voxel_keys)
            + 0.15 * shared / cluster_size
            for view, shared in candidates
        ]
        chosen = []
        remaining = list(range(len(candidates)))
        while remaining and len(chosen) < self.max_views:
            best = max(remaining, key=scores.__getitem__)
            view = candidates[best][0]
            chosen.append(view)
            remaining.remove(best)
            if len(chosen) == self.max_views:
                break
            # Reduce the score of redundant directions. A sharper crop from the
            # same direction can still replace a weaker one on the next rebuild.
            for index in remaining:
                candidate = candidates[index][0]
                similarity = float(np.dot(view.bearing, candidate.bearing))
                scores[index] -= 0.15 * max(
                    0.0, 1.0 - (1.0 - similarity) / self.bearing_scale
                )
        return tuple(chosen)

    def rebuild(
        self,
        label: str,
        clusters: List[SemanticObjectCluster],
        observations: List[KeyView],
    ) -> set[VoxelKey]:
        previous = self.objects_by_label.get(label, ())
        voxel_owner = None
        if len(clusters) >= 6:
            voxel_owner = {
                key: index
                for index, cluster in enumerate(clusters)
                for key in cluster.voxel_keys
            }

        def overlaps(keys):
            if voxel_owner is not None:
                return Counter(
                    index for key in keys if (index := voxel_owner.get(key)) is not None
                )
            return {
                index: overlap
                for index, cluster in enumerate(clusters)
                if (overlap := len(keys & cluster.voxel_keys))
            }

        candidates = [[] for _ in clusters]
        retained = [view for old in previous for view in old.views]
        for view in dict.fromkeys(retained + observations):
            # A detection may support several components after the map splits.
            # Every assignment requires an actual shared voxel from its mask.
            for cluster_idx, shared in overlaps(view.voxel_keys).items():
                candidates[cluster_idx].append((view, shared))

        matches = []
        for old in previous:
            old_keys = old.cluster.voxel_keys
            for cluster_idx, overlap in overlaps(old_keys).items():
                if not candidates[cluster_idx]:
                    continue
                smaller = min(len(clusters[cluster_idx].voxel_keys), len(old_keys))
                if overlap >= 0.25 * smaller:
                    matches.append((-overlap, old.object_id, cluster_idx))
        ids = {}
        used_ids = set()
        for _, object_id, cluster_idx in sorted(matches):
            if cluster_idx not in ids and object_id not in used_ids:
                ids[cluster_idx] = object_id
                used_ids.add(object_id)

        tracked_keys = set()
        objects = []
        for cluster_idx, (cluster, views) in enumerate(zip(clusters, candidates)):
            if not views:
                continue
            object_id = ids.get(cluster_idx)
            if object_id is None:
                object_id = self.next_id
                self.next_id += 1
            selected = self._choose_views(views, len(cluster.voxel_keys))
            objects.append(MappedObject(object_id, label, cluster, selected))
            tracked_keys.update(cluster.voxel_keys)

        self.objects_by_label[label] = tuple(objects)
        self.provisional_by_label[label] = len(clusters) - len(objects)
        return tracked_keys

    def provisional_count(self) -> int:
        return sum(self.provisional_by_label.values())

    def snapshot(self) -> List[MappedObject]:
        return sorted(
            (obj for objects in self.objects_by_label.values() for obj in objects),
            key=lambda obj: obj.object_id,
        )

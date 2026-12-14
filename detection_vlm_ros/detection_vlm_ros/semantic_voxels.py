"""Geometry and label evidence stored by the semantic voxel map."""

import struct
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple, Union

import numpy as np

from detection_vlm_ros.object_keyviews import KeyView, SemanticObjectCluster, VoxelKey
from detection_vlm_ros.spatial_clusters import euclidean_clusters

VISUAL_DTYPE = np.dtype(
    [
        ("point", np.float32, (4,)),
        ("confidence", np.float32),
    ]
)


@dataclass(slots=True)
class SemanticVoxel:
    visual_index: int
    scores: Optional[Union[Dict[int, float], np.ndarray]] = None
    observations: int = 0
    visual_state: Tuple[bool, Optional[int], float] = (False, None, 0.0)


class SemanticVoxelMap:
    """Store voxel evidence and its label index under the mapper's shared lock.

    Callers hold the lock for writes, so a frame can update votes and enqueue its
    key view together. Snapshot methods acquire the lock when reading.
    """

    def __init__(self, config, lock, update_method: str, colors, no_semantics_idx: int):
        self.config = config
        self.map_lock = lock
        self.semantic_update_method = update_method
        self.no_semantics_idx = no_semantics_idx
        self.label_packed_colors = np.array(
            [self._pack_rgb(color) for color in colors], dtype=np.float32
        )
        self._geometry = np.empty((0, 3), dtype=np.float32)
        self.geometry_key_to_index: Dict[VoxelKey, int] = {}
        self.semantic_voxels: Dict[VoxelKey, SemanticVoxel] = {}
        self._visual = np.empty(0, dtype=VISUAL_DTYPE)
        self.voxels_by_label: Dict[int, Dict[VoxelKey, float]] = {
            idx: {} for idx in range(len(colors))
        }
        # A provisional voxel references one real crop until it joins an object.
        self.keyview_seeds: List[Dict[VoxelKey, KeyView]] = [{} for _ in colors]
        self.tracked_voxels: List[set[VoxelKey]] = [set() for _ in colors]
        self.dirty_labels: Dict[int, None] = {}
        self.revision = 0
        self._prior = self._initial_scores()
        self._prior_state = self._visual_state(
            self.no_semantics_idx,
            self._prior[self.no_semantics_idx] / self._prior.sum(),
            1,
        )

    def update_labels(
        self,
        voxel_keys: List[VoxelKey],
        label_idx: int,
        confidence: Optional[float],
        view: Optional[KeyView] = None,
    ) -> None:
        detection_conf = confidence
        if detection_conf is None:
            detection_conf = self.config.default_detection_confidence
        detection_conf = float(np.clip(detection_conf, 1e-3, 0.999))
        seeds = self.keyview_seeds[label_idx]
        tracked = self.tracked_voxels[label_idx]
        for voxel_key in voxel_keys:
            voxel = self.semantic_voxels.get(voxel_key)
            if voxel is None:
                voxel = SemanticVoxel(len(self.semantic_voxels))
                self.semantic_voxels[voxel_key] = voxel
                self._append_visual_rows(
                    [voxel_key], voxel.visual_index, voxel.visual_state
                )
            was_active, old_label, _ = voxel.visual_state
            voxel.observations += 1
            self._apply_semantic_update(voxel, label_idx, detection_conf)
            active, new_label, new_confidence = voxel.visual_state
            self._set_visual_label(self._visual[voxel.visual_index], voxel.visual_state)

            if (
                was_active
                and old_label != self.no_semantics_idx
                and (not active or new_label != old_label)
            ):
                del self.voxels_by_label[old_label][voxel_key]
                self.keyview_seeds[old_label].pop(voxel_key, None)
                self.tracked_voxels[old_label].discard(voxel_key)
                self.dirty_labels.setdefault(old_label, None)
            if active and new_label != self.no_semantics_idx:
                self.voxels_by_label[new_label][voxel_key] = new_confidence
                self.dirty_labels.setdefault(new_label, None)
                if (
                    view is not None
                    and new_label == label_idx
                    and voxel_key not in tracked
                ):
                    previous = seeds.get(voxel_key)
                    if previous is None or view.quality > previous.quality:
                        seeds[voxel_key] = view

    def set_tracked_voxels(self, label_idx: int, keys: set[VoxelKey]) -> None:
        # Votes may have changed while the caller clustered a snapshot.
        keys.intersection_update(self.voxels_by_label[label_idx])
        self.tracked_voxels[label_idx] = keys
        seeds = self.keyview_seeds[label_idx]
        for key in seeds.keys() & keys:
            del seeds[key]

    def add_geometry(self, points_world: np.ndarray) -> None:
        if len(points_world) == 0:
            return
        voxel_indices = np.floor(points_world / self.config.voxel_size).astype(np.int32)
        unique_voxels, first_indices = unique_voxel_keys(
            voxel_indices, return_index=True
        )
        previous_size = len(self.geometry_key_to_index)
        geometry_indices = []
        new_semantic_keys = []
        first_semantic_index = len(self.semantic_voxels)
        for key in map(tuple, unique_voxels.tolist()):
            index = self.geometry_key_to_index.get(key)
            if index is None:
                index = len(self.geometry_key_to_index)
                self.geometry_key_to_index[key] = index
            geometry_indices.append(index)
            if key not in self.semantic_voxels:
                self.semantic_voxels[key] = SemanticVoxel(
                    len(self.semantic_voxels),
                    observations=1,
                    visual_state=self._prior_state,
                )
                new_semantic_keys.append(key)
        if new_semantic_keys:
            self._append_visual_rows(
                new_semantic_keys, first_semantic_index, self._prior_state
            )
        size = len(self.geometry_key_to_index)
        if size > len(self._geometry):
            expanded = np.empty(
                (max(size, 2 * len(self._geometry)), 3), dtype=np.float32
            )
            expanded[:previous_size] = self._geometry[:previous_size]
            self._geometry = expanded
        self._geometry[geometry_indices] = points_world[first_indices]
        if size != previous_size:
            self.revision += 1

    def active_geometry(self, active_center: Optional[np.ndarray]) -> np.ndarray:
        with self.map_lock:
            points = self._geometry[: len(self.geometry_key_to_index)]
            if len(points) == 0:
                return np.empty((0, 3), dtype=np.float32)
            if (
                self.config.active_window_enabled
                and self.config.active_window_apply_to_updates
                and active_center is not None
            ):
                points = points[self.active_window_mask(points, active_center)]
            if len(points) == 0:
                return np.empty((0, 3), dtype=np.float32)
            max_points = int(self.config.max_active_update_points)
            if max_points > 0 and len(points) > max_points:
                if active_center is not None:
                    dist2 = np.sum((points - active_center.reshape(1, 3)) ** 2, axis=1)
                    keep_idx = np.argpartition(dist2, max_points - 1)[:max_points]
                    points = points[keep_idx]
                else:
                    sample_idx = np.linspace(
                        0, len(points) - 1, max_points, dtype=np.int32
                    )
                    points = points[sample_idx]
            return points.copy()

    def active_window_mask(
        self, points: np.ndarray, center: Optional[np.ndarray]
    ) -> np.ndarray:
        if center is None or len(points) == 0 or not self.config.active_window_enabled:
            return np.ones(len(points), dtype=bool)
        dx = points[:, 0] - center[0]
        dy = points[:, 1] - center[1]
        dz = points[:, 2] - center[2]
        radius_mask = (dx * dx + dy * dy) <= (self.config.active_window_radius_xy**2)
        z_mask = (dz >= self.config.active_window_min_z) & (
            dz <= self.config.active_window_max_z
        )
        return radius_mask & z_mask

    def _initial_scores(self) -> np.ndarray:
        scores = np.full(len(self.label_packed_colors), 1e-3, dtype=np.float64)
        scores[self.no_semantics_idx] = 1.0
        if self.semantic_update_method == "bayes":
            scores /= np.sum(scores)
        return scores

    def _apply_semantic_update(
        self, voxel: SemanticVoxel, label_idx: int, confidence: float
    ) -> None:
        if self.semantic_update_method == "bayes":
            prior = self._prior if voxel.scores is None else voxel.scores
            posterior = prior * ((1.0 - confidence) / max(1, len(prior) - 1))
            posterior[label_idx] = prior[label_idx] * confidence
            total = posterior.sum()
            voxel.scores = self._prior if total <= 0 else posterior / total
            winner = int(np.argmax(voxel.scores))
            winner_confidence = float(voxel.scores[winner])
        else:
            # A class starts at 0.001. Only the background and classes that
            # actually receive votes need explicit entries.
            if voxel.scores is None:
                voxel.scores = {self.no_semantics_idx: 1.0}
            scores = voxel.scores
            if label_idx != self.no_semantics_idx:
                scores[self.no_semantics_idx] = max(
                    0.0, scores[self.no_semantics_idx] - confidence
                )
            scores[label_idx] = scores.get(label_idx, 1e-3) + max(0.1, confidence)
            winner = max(scores, key=lambda label: (scores[label], -label))
            total = sum(scores.values()) + (len(self._prior) - len(scores)) * 1e-3
            winner_confidence = scores[winner] / total
        voxel.visual_state = self._visual_state(
            winner, winner_confidence, voxel.observations
        )

    def _visual_state(
        self, winner: int, confidence: float, observations: int
    ) -> Tuple[bool, Optional[int], float]:
        if observations < self.config.semantic_publish_min_observations:
            return False, None, 0.0
        return (
            confidence >= self.config.semantic_publish_min_confidence,
            winner,
            confidence,
        )

    def voxel_centers(self, voxel_key: Union[VoxelKey, np.ndarray]) -> np.ndarray:
        return (np.asarray(voxel_key, dtype=np.float64) + 0.5) * self.config.voxel_size

    def _set_visual_label(self, rows, state) -> None:
        active, label, confidence = state
        has_label = active and label != self.no_semantics_idx
        color_index = label if has_label else self.no_semantics_idx
        rows["point"][..., 3] = self.label_packed_colors[color_index]
        # Prefer a semantic point over gray geometry in the same display cell.
        rows["confidence"] = confidence if has_label else 0.0

    def _append_visual_rows(self, keys, start, state) -> None:
        stop = start + len(keys)
        if stop > len(self._visual):
            expanded = np.empty(max(stop, 2 * len(self._visual)), dtype=VISUAL_DTYPE)
            expanded[:start] = self._visual[:start]
            self._visual = expanded
        rows = self._visual[start:stop]
        rows["point"][:, :3] = self.voxel_centers(keys)
        self._set_visual_label(rows, state)

    def visual_records(self) -> Tuple[np.ndarray, np.ndarray]:
        with self.map_lock:
            visible = self._visual[: len(self.semantic_voxels)].copy()
        return visible["point"], visible["confidence"]

    def export_records_locked(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Copy the full cloud and label IDs while the caller holds map_lock."""
        records = self._visual[: len(self.semantic_voxels)].copy()
        label_ids = np.full(len(records), self.no_semantics_idx, dtype=np.int32)
        for label, voxels in self.voxels_by_label.items():
            for key in voxels:
                label_ids[self.semantic_voxels[key].visual_index] = label
        return records["point"], records["confidence"], label_ids

    def downsample_indices(
        self,
        points: np.ndarray,
        confidences: np.ndarray,
        voxel_size: float,
        max_points: int,
    ) -> np.ndarray:
        if len(points) == 0:
            return np.empty((0,), dtype=np.int32)
        indices = np.arange(len(points), dtype=np.int32)
        if voxel_size > self.config.voxel_size:
            voxel_indices = np.floor(points / voxel_size).astype(np.int32)
            x, y, z = voxel_indices.T
            order = np.lexsort((-confidences, z, y, x))
            ordered_voxels = voxel_indices[order]
            keep = np.ones(len(order), dtype=bool)
            keep[1:] = np.any(ordered_voxels[1:] != ordered_voxels[:-1], axis=1)
            indices = indices[order[keep]]
        if max_points > 0 and len(indices) > max_points:
            sample_idx = np.linspace(0, len(indices) - 1, max_points, dtype=np.int32)
            indices = indices[sample_idx]
        return indices

    def extract_clusters(
        self, voxels: Dict[VoxelKey, float]
    ) -> List[SemanticObjectCluster]:
        if len(voxels) < max(1, self.config.semantic_object_min_voxels):
            return []
        voxel_keys = list(voxels)
        keys = np.asarray(voxel_keys)
        label_points = self.voxel_centers(keys).astype(np.float32)
        label_confidences = np.fromiter(voxels.values(), dtype=np.float32)
        label_clusters = []
        cluster_indices = euclidean_clusters(
            label_points,
            self.config.semantic_cluster_eps,
            self.config.semantic_cluster_min_points,
        )
        for indices in cluster_indices:
            cluster = label_points[indices]
            if len(cluster) < self.config.semantic_object_min_voxels:
                continue
            confidence = float(np.mean(label_confidences[indices]))
            mins = np.min(cluster, axis=0)
            maxs = np.max(cluster, axis=0)
            label_clusters.append(
                SemanticObjectCluster(
                    center=((mins + maxs) * 0.5).astype(np.float64),
                    extent=(maxs - mins).astype(np.float64),
                    centroid=cluster.mean(axis=0, dtype=np.float64),
                    confidence=confidence,
                    voxel_keys=frozenset(voxel_keys[idx] for idx in indices),
                )
            )
        return label_clusters

    @staticmethod
    def _pack_rgb(color: Tuple[int, int, int]) -> float:
        rgb_uint32 = (color[0] << 16) | (color[1] << 8) | color[2]
        return struct.unpack("f", struct.pack("I", rgb_uint32))[0]


def unique_voxel_keys(keys, return_index=False):
    # A signed, lexicographically ordered 63-bit representation for the usual
    # range. Keep the ordinary axis-based path for coordinates outside it.
    offset = 1 << 20
    if not len(keys) or keys.min() < -offset or keys.max() >= offset:
        return np.unique(keys, axis=0, return_index=return_index)
    x, y, z = keys.astype(np.int64).T + offset
    packed = (x << 42) | (y << 21) | z
    _, first = np.unique(packed, return_index=True)
    return (keys[first], first) if return_index else keys[first]

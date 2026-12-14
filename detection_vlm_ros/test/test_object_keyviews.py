"""Regression tests for admitting and updating objects with visual evidence."""

import unittest
from threading import Lock
from types import SimpleNamespace

import cv2
import numpy as np

from detection_vlm_ros.object_keyviews import (
    KeyView,
    ObjectTracker,
    SemanticObjectCluster,
    make_keyview,
)
from detection_vlm_ros.semantic_voxels import SemanticVoxelMap


class ObjectKeyViewsTest(unittest.TestCase):
    def setUp(self):
        self.tracker = ObjectTracker(max_views=9, min_angle_deg=25)
        self.keys = frozenset((i, 0, 0) for i in range(5))

    @staticmethod
    def cluster(keys):
        center = np.asarray(list(keys), dtype=float).mean(axis=0)
        return SemanticObjectCluster(center, np.ones(3), center, 0.9, keys)

    @staticmethod
    def view(keys, quality, direction=(1, 0, 0)):
        return KeyView(b"observation", keys, np.asarray(direction), quality)

    def test_cluster_needs_a_crop_with_shared_mask_support(self):
        cluster = self.cluster(self.keys)
        unrelated = self.view(frozenset({(100, 0, 0)}), 1)
        self.tracker.rebuild("chair", [cluster], [unrelated])
        self.assertEqual(self.tracker.snapshot(), [])
        self.assertEqual(self.tracker.provisional_count(), 1)

        seed = self.view(self.keys, 0.5)
        self.tracker.rebuild("chair", [cluster], [seed])
        self.assertEqual(self.tracker.snapshot()[0].views, (seed,))
        self.assertEqual(self.tracker.provisional_count(), 0)

    def test_observed_crop_can_follow_a_split(self):
        other = frozenset((i + 10, 0, 0) for i, _, _ in self.keys)
        seed = self.view(self.keys | other, 0.6)
        self.tracker.rebuild("chair", [self.cluster(seed.voxel_keys)], [seed])
        previous_id = self.tracker.snapshot()[0].object_id
        self.tracker.rebuild(
            "chair", [self.cluster(self.keys), self.cluster(other)], []
        )
        self.assertEqual(len(self.tracker.snapshot()), 2)
        self.assertEqual(self.tracker.snapshot()[0].object_id, previous_id)
        self.assertTrue(all(obj.views == (seed,) for obj in self.tracker.snapshot()))

    def test_new_crop_replaces_weaker_view_at_three_view_limit(self):
        cluster = self.cluster(self.keys)
        weak = self.view(self.keys, 0.2)
        side = self.view(self.keys, 0.6, (0, 1, 0))
        back = self.view(self.keys, 0.65, (-1, 0, 0))
        self.tracker.rebuild("chair", [cluster], [weak, side, back])
        old = self.tracker.snapshot()[0]

        best = self.view(self.keys, 0.95)
        distant_keys = frozenset((i, 1, 0) for i in range(100))
        weak_support = self.view(distant_keys | {(0, 0, 0)}, 1, (0, 0, 1))
        self.tracker.rebuild("chair", [cluster], [best, weak_support])
        updated = self.tracker.snapshot()[0]
        self.assertEqual(updated.object_id, old.object_id)
        self.assertEqual(updated.views, (best, back, side))

    def test_provisional_voxels_keep_seed_until_object_exists(self):
        config = SimpleNamespace(
            voxel_size=0.35,
            semantic_publish_min_observations=2,
            semantic_publish_min_confidence=0,
            default_detection_confidence=0.9,
        )
        grid = SemanticVoxelMap(
            config, Lock(), "counter", [(40, 50, 60), (200, 200, 200)], 1
        )
        seed = self.view(self.keys, 0.7)
        grid.update_labels(list(self.keys), 0, 0.95, seed)
        grid.update_labels(list(self.keys), 0, 0.95, seed)
        # Rebuild after the fresh-observation queue would have drained.
        seeds = list(dict.fromkeys(grid.keyview_seeds[0].values()))
        self.assertEqual(seeds, [seed])
        tracked = self.tracker.rebuild("chair", [self.cluster(self.keys)], seeds)
        grid.set_tracked_voxels(0, tracked)
        self.assertEqual(self.tracker.snapshot()[0].views, (seed,))
        self.assertEqual(grid.keyview_seeds[0], {})

    def test_visual_cloud_keeps_geometry_and_prefers_qualified_labels(self):
        config = SimpleNamespace(
            voxel_size=0.35,
            semantic_publish_min_observations=3,
            semantic_publish_min_confidence=0.0,
            default_detection_confidence=0.9,
        )
        grid = SemanticVoxelMap(
            config, Lock(), "counter", [(40, 50, 60), (200, 200, 200)], 1
        )
        background_key, object_key = (0, 0, 0), (1, 0, 0)
        grid.add_geometry(np.array([[0.05, 0.05, 0.05], [0.4, 0.05, 0.05]]))
        object_color, gray = grid.label_packed_colors
        points, _ = grid.visual_records()
        np.testing.assert_array_equal(points[:, 3], [gray, gray])

        grid.update_labels([object_key], 0, 0.55)
        points, _ = grid.visual_records()
        np.testing.assert_array_equal(points[:, 3], [gray, gray])
        self.assertFalse(grid.voxels_by_label[0])

        grid.update_labels([background_key], 1, 0.9)
        grid.update_labels([background_key], 1, 0.9)
        grid.update_labels([object_key], 0, 0.55)
        points, confidences = grid.visual_records()
        np.testing.assert_array_equal(points[:, 3], [gray, object_color])
        self.assertEqual(set(grid.voxels_by_label[0]), {object_key})
        selected = grid.downsample_indices(points[:, :3], confidences, 0.75, 0)
        np.testing.assert_array_equal(points[selected, 3], [object_color])

    def test_single_pixel_mask_still_encodes_a_crop(self):
        image = np.full((8, 8, 3), 100, dtype=np.uint8)
        mask = np.zeros(image.shape[:2], dtype=bool)
        mask[3, 3] = True
        view = make_keyview(image, mask, self.keys, np.array([1, 0, 0]), 0.2, 512)
        self.assertIsNotNone(view)
        decoded = cv2.imdecode(
            np.frombuffer(view.jpeg, dtype=np.uint8), cv2.IMREAD_COLOR
        )
        self.assertGreater(decoded.size, 0)


if __name__ == "__main__":
    unittest.main()

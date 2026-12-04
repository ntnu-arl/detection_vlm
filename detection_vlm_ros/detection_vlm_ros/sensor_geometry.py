"""Camera projection and LiDAR association shared by the ROS perception nodes."""

from dataclasses import dataclass
from functools import lru_cache
from typing import Optional, Tuple

import cv2
import numpy as np
import open3d as o3d
import tf2_sensor_msgs.tf2_sensor_msgs as tf2sm
from geometry_msgs.msg import TransformStamped
from rclpy.time import Time

from detection_vlm_ros import point_cloud2 as pc2


@dataclass(frozen=True)
class CameraCalibration:
    fx: Optional[float]
    fy: Optional[float]
    cx: Optional[float]
    cy: Optional[float]
    distortion: Tuple[Optional[float], ...]

    @classmethod
    def from_config(cls, intrinsics, distortion):
        return cls(
            intrinsics.fx,
            intrinsics.fy,
            intrinsics.cx,
            intrinsics.cy,
            (distortion.k1, distortion.k2, distortion.p1, distortion.p2),
        )

    @classmethod
    def from_message(cls, msg):
        distortion = tuple(msg.d[:4])
        return cls(
            msg.k[0],
            msg.k[4],
            msg.k[2],
            msg.k[5],
            distortion + (None,) * (4 - len(distortion)),
        )

    def undistort(self, image: np.ndarray) -> np.ndarray:
        if any(value is None for value in self.distortion):
            return image
        height, width = image.shape[:2]
        map_x, map_y = self._undistortion_maps(width, height)
        return cv2.remap(image, map_x, map_y, cv2.INTER_LINEAR)

    @lru_cache(maxsize=4)
    def _undistortion_maps(self, width: int, height: int):
        intrinsics = np.array([[self.fx, 0, self.cx], [0, self.fy, self.cy], [0, 0, 1]])
        return cv2.initUndistortRectifyMap(
            intrinsics,
            np.array(self.distortion),
            None,
            intrinsics,
            (width, height),
            cv2.CV_16SC2,
        )

    def project(self, points: np.ndarray) -> np.ndarray:
        x, y, depth = points.T
        return np.column_stack(
            (x * self.fx / depth + self.cx, y * self.fy / depth + self.cy)
        )


def tf_time(stamp, use_latest: bool) -> Time:
    return Time() if use_latest else Time.from_msg(stamp)


def lidar_points_in_target(
    msg, lidar_to_body, body_to_target, stamp, min_range, max_range, dtype
):
    """Return target-frame points whose body-frame range passes the filter."""
    transform = TransformStamped()
    transform.header.frame_id = body_to_target.child_frame_id
    transform.header.stamp = stamp
    transform.child_frame_id = "lidar"
    translation = lidar_to_body.translation
    quaternion = lidar_to_body.quaternion
    transform.transform.translation.x = translation.x
    transform.transform.translation.y = translation.y
    transform.transform.translation.z = translation.z
    transform.transform.rotation.x = quaternion.x
    transform.transform.rotation.y = quaternion.y
    transform.transform.rotation.z = quaternion.z
    transform.transform.rotation.w = quaternion.w

    body_cloud = tf2sm.do_transform_cloud(msg, transform)
    points_body = _xyz(body_cloud, dtype)
    ranges = np.linalg.norm(points_body, axis=1)
    within_range = (ranges >= min_range) & (ranges <= max_range)
    if not np.any(within_range):
        return np.empty((0, 3), dtype=dtype)
    target_cloud = tf2sm.do_transform_cloud(body_cloud, body_to_target)
    return _xyz(target_cloud, dtype)[within_range]


def _xyz(cloud, dtype) -> np.ndarray:
    xyz = pc2.read_points(cloud, field_names=("x", "y", "z"), skip_nans=True)
    return np.asarray(list(xyz), dtype=dtype).reshape(-1, 3)


def points_in_mask(points: np.ndarray, pixels: np.ndarray, mask: np.ndarray):
    height, width = mask.shape
    uv = np.round(pixels).astype(int)
    u, v = uv.T
    valid = (u >= 0) & (u < width) & (v >= 0) & (v < height) & (points[:, 2] > 0)
    uv = uv[valid]
    inside = mask[uv[:, 1], uv[:, 0]].astype(bool)
    return points[valid][inside], uv[inside]


def camera_to_target(points: np.ndarray, rotation: np.ndarray, translation: np.ndarray):
    return (rotation.T @ (points - translation.T).T).T


def dbscan_clusters(points: np.ndarray, eps: float, min_points: int):
    cloud = o3d.geometry.PointCloud()
    cloud.points = o3d.utility.Vector3dVector(points)
    labels = np.asarray(
        cloud.cluster_dbscan(eps=eps, min_points=min_points, print_progress=False)
    )
    return [points[labels == label] for label in np.unique(labels) if label >= 0]


def front_surface(points: np.ndarray, pixels: np.ndarray, config):
    """Select near points per image cell and return depth-rejected points for debugging."""
    if not len(points):
        return points, points
    cell_size = max(1, int(config.front_surface_cell_size_px))
    abs_band = max(1e-3, float(config.front_surface_depth_band))
    rel_band = max(0.0, float(config.front_surface_depth_band_scale))
    percentile = float(np.clip(config.front_surface_depth_percentile, 0.0, 100.0))
    cells = np.floor(pixels / cell_size).astype(np.int32)
    _, inverse = np.unique(cells, axis=0, return_inverse=True)
    keep = np.zeros(len(points), dtype=bool)
    for cell in range(np.max(inverse) + 1):
        in_cell = inverse == cell
        depths = points[in_cell, 2]
        near = np.percentile(depths, percentile) if len(depths) >= 3 else depths.min()
        keep[in_cell] = depths <= near + max(abs_band, rel_band * near)

    selected = points[keep]
    if len(selected) < config.min_points_per_cluster:
        return np.empty((0, 3)), points[~keep]
    if len(selected) >= 6:
        cloud = o3d.geometry.PointCloud()
        cloud.points = o3d.utility.Vector3dVector(selected)
        cloud, _ = cloud.remove_statistical_outlier(
            nb_neighbors=min(8, len(selected) - 1),
            std_ratio=max(0.1, float(config.front_surface_outlier_std_ratio)),
        )
        selected = np.asarray(cloud.points)
    return selected, points[~keep]

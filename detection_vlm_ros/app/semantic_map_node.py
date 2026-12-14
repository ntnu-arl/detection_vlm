#!/usr/bin/env python3
# BSD 3-Clause License

# Copyright (c) 2025, NTNU Autonomous Robots Lab
# All rights reserved.

# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:

# 1. Redistributions of source code must retain the above copyright notice, this
#    list of conditions and the following disclaimer.

# 2. Redistributions in binary form must reproduce the above copyright notice,
#    this list of conditions and the following disclaimer in the documentation
#    and/or other materials provided with the distribution.

# 3. Neither the name of the copyright holder nor the names of its
#    contributors may be used to endorse or promote products derived from
#    this software without specific prior written permission.

# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
# FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
# DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
# SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
# CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
# OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
#
"""Semantic map ROS 2 node."""

import hashlib
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Tuple

import cv2
import numpy as np
import rclpy
import tf2_ros
from geometry_msgs.msg import PoseArray, PoseStamped
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from rclpy.duration import Duration
from rclpy.executors import ExternalShutdownException, MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from rclpy.time import Time
from scipy.spatial.transform import Rotation as R
from sensor_msgs.msg import CameraInfo, CompressedImage, Image, PointCloud2, PointField
from spark_config.config import Config, config_field
from std_msgs.msg import Header
from std_srvs.srv import Trigger
from visualization_msgs.msg import MarkerArray

import detection_vlm_python.models  # noqa: F401 (registers model configs)
from detection_vlm_msgs.srv import QueryObjects, SetPrompt
from detection_vlm_python import BoundingBox
from detection_vlm_ros import ImageWorker, ImageWorkerConfig
from detection_vlm_ros.image_self_mask import ImageSelfMask, ImageSelfMaskConfig
from detection_vlm_ros.lidar_arrays import LidarCloudTransform
from detection_vlm_ros.map_export import save_semantic_map
from detection_vlm_ros.node_config import (
    CameraIntrinsics,
    DistortionCoeffs,
    Lidar2BodyTransform,
    load_node_config,
)
from detection_vlm_ros.object_keyviews import (
    KeyView,
    MappedObject,
    ObjectTracker,
    make_keyview,
)
from detection_vlm_ros.object_query import ObjectQuery, ObjectQueryConfig, ObjectQueryTrace
from detection_vlm_ros.ros_conversions import Conversions
from detection_vlm_ros.runtime_log import RuntimeLog
from detection_vlm_ros.semantic_voxels import SemanticVoxelMap, unique_voxel_keys
from detection_vlm_ros.sensor_geometry import (
    CameraCalibration,
    camera_to_target,
    dbscan_clusters,
    front_surface,
    points_in_mask,
    tf_time,
)
from detection_vlm_ros.spatial_clusters import largest_two_point_dbscan_cluster
from detection_vlm_ros.visualization import (
    draw_detections,
    query_goal_pose,
    query_result_messages,
    semantic_object_markers,
)

NO_SEMANTICS_COLOR = (200, 200, 200)


@dataclass
class SemanticMapNodeConfig(Config):
    vlm: Any = config_field("detection_vlm_model", default="openai")
    prompt: str = ""
    worker: ImageWorkerConfig = field(default_factory=ImageWorkerConfig)
    object_query: ObjectQueryConfig = field(default_factory=ObjectQueryConfig)
    self_mask: ImageSelfMaskConfig = field(default_factory=ImageSelfMaskConfig)
    verbose: bool = False
    target_frame: str = "world"
    camera_frame: str = "camera"
    body_frame: str = "body"
    lidar_to_body_transform: Lidar2BodyTransform = field(
        default_factory=Lidar2BodyTransform
    )
    min_point_r: float = 0.5
    max_point_r: float = 20.0
    use_tf_current_time: bool = False
    camera_time_offset_s: float = 0.0
    voxel_size: float = 0.10
    min_points_per_cluster: int = 8
    eps_dbscan: float = 0.3
    compressed_image: bool = False
    pointcloud_queue_size: int = 8
    classes_file: str = ""
    association_method: str = "dbscan"
    front_surface_cell_size_px: int = 20
    front_surface_depth_band: float = 0.20
    front_surface_depth_band_scale: float = 0.05
    front_surface_depth_percentile: float = 20.0
    front_surface_outlier_std_ratio: float = 1.5
    semantic_update_method: str = "counter"
    default_detection_confidence: float = 0.7
    semantic_publish_min_observations: int = 1
    semantic_publish_min_confidence: float = 0.0
    semantic_publish_period_s: float = 0.5
    publish_semantic_objects: bool = True
    semantic_objects_period_s: float = 2.0
    semantic_cluster_eps: float = 0.5
    semantic_cluster_min_points: int = 3
    semantic_object_min_voxels: int = 3
    # Accepted for compatibility with existing configs. Objects use voxel-level thresholds.
    semantic_object_min_confidence: float = 0.4
    semantic_object_node_height: float = 3.0
    semantic_object_node_radius: float = 0.02
    semantic_object_text_offset: float = 0.22
    show_confidence: bool = False
    active_window_enabled: bool = True
    active_window_radius_xy: float = 12.0
    active_window_min_z: float = -2.0
    active_window_max_z: float = 4.0
    active_window_apply_to_updates: bool = True
    active_window_apply_to_visualization: bool = False
    semantic_visualization_voxel_size: float = 0.75
    semantic_visualization_max_points: int = 50000
    # Accepted for compatibility. Object clustering uses the native map resolution.
    semantic_object_visualization_voxel_size: float = 0.75
    semantic_object_max_dirty_labels_per_cycle: int = 4
    max_active_update_points: int = 30000
    runtime_logging_enabled: bool = False
    runtime_log_file: str = "/tmp/semantic_map_runtimes.csv"
    map_save_directory: str = "/data/semantic_maps"
    camera_intrinsics: CameraIntrinsics = field(default_factory=CameraIntrinsics)
    distortion_coeffs: DistortionCoeffs = field(default_factory=DistortionCoeffs)


class SemanticMapNode(Node):
    """ROS 2 node that builds a semantic voxel map from image detections."""

    NO_SEMANTICS_LABEL = "no_semantics"

    def __init__(self) -> None:
        super().__init__("semantic_map_node")
        self.config = load_node_config(self, SemanticMapNodeConfig)
        self.image_self_mask = ImageSelfMask(self.config.self_mask)
        self.prompt = self.config.prompt
        self.vlm_model = self.config.vlm.create()
        self.confidence_threshold = getattr(
            self.vlm_model.config, "confidence_threshold", None
        )
        self.association_method = self.config.association_method.strip().lower()
        if self.association_method not in {"dbscan", "front_surface", "none"}:
            self.get_logger().warn(
                f"Unknown association_method={self.config.association_method!r}, falling back to 'none'."
            )
            self.association_method = "none"
        self.semantic_update_method = self.config.semantic_update_method.strip().lower()
        if self.semantic_update_method not in {"counter", "bayes"}:
            self.get_logger().warn(
                f"Unknown semantic_update_method={self.config.semantic_update_method!r}, falling back to 'counter'."
            )
            self.semantic_update_method = "counter"

        self._configure_classes()
        self.get_logger().info(f"Initializing with {self.config.show()}")

        self.runtime_log = RuntimeLog(
            self.get_logger(),
            self.config.runtime_logging_enabled,
            self.config.runtime_log_file,
            (
                "detections",
                "active_points",
                "updated",
                "semantic_objects",
                "markers",
                "notes",
            ),
        )

        latched_qos = QoSProfile(depth=1)
        latched_qos.durability = DurabilityPolicy.TRANSIENT_LOCAL
        latched_qos.reliability = ReliabilityPolicy.RELIABLE

        self.srv = self.create_service(SetPrompt, "set_prompt", self._handle_set_prompt)
        self.detections_image_pub = self.create_publisher(Image, "detections_image", 1)
        self.semantic_map_pub = self.create_publisher(
            PointCloud2, "semantic_map", latched_qos
        )
        self.semantic_objects_pub = self.create_publisher(
            MarkerArray, "semantic_objects", latched_qos
        )
        self.pointcloud_callback_group = MutuallyExclusiveCallbackGroup()
        self.pcl_sub = self.create_subscription(
            PointCloud2,
            "input_pointcloud",
            self._pcl_callback,
            max(1, self.config.pointcloud_queue_size),
            callback_group=self.pointcloud_callback_group,
        )
        self.camera_info_sub = self.create_subscription(
            CameraInfo, "input_camera_info", self._camera_info_callback, 1
        )

        self.lidar_transform = LidarCloudTransform(
            self.config.lidar_to_body_transform,
            self.config.min_point_r,
            self.config.max_point_r,
        )
        self.calibration = CameraCalibration.from_config(
            self.config.camera_intrinsics, self.config.distortion_coeffs
        )

        self.map_lock = threading.Lock()
        self.tf_buffer = tf2_ros.Buffer(cache_time=Duration(seconds=30.0))
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)
        self.semantic_map_published_revision = -1
        self.semantic_objects_revision = 0
        self.semantic_objects_published_revision = -1
        self.latest_output_stamp = self.get_clock().now().to_msg()

        self.label_names = list(getattr(self.vlm_model, "names", {}).values())
        if self.NO_SEMANTICS_LABEL not in self.label_names:
            self.label_names.append(self.NO_SEMANTICS_LABEL)
        self.label_to_index = {name: idx for idx, name in enumerate(self.label_names)}
        self.no_semantics_idx = self.label_to_index[self.NO_SEMANTICS_LABEL]
        self.class_colors = {
            name: self._color_for_label(name) for name in self.label_names
        }
        self.voxel_map = SemanticVoxelMap(
            self.config,
            self.map_lock,
            self.semantic_update_method,
            [self.class_colors[label] for label in self.label_names],
            self.no_semantics_idx,
        )
        self.semantic_cloud_fields = [
            PointField(name="x", offset=0, datatype=PointField.FLOAT32, count=1),
            PointField(name="y", offset=4, datatype=PointField.FLOAT32, count=1),
            PointField(name="z", offset=8, datatype=PointField.FLOAT32, count=1),
            PointField(name="rgb", offset=12, datatype=PointField.FLOAT32, count=1),
        ]

        query_config = self.config.object_query
        self.object_clusters_lock = threading.Lock()
        self.object_tracker = ObjectTracker(
            query_config.max_keyviews, query_config.min_view_angle_deg
        )
        self.pending_keyviews: Dict[int, Deque[KeyView]] = {
            idx: deque(maxlen=max(1, query_config.pending_views_per_label))
            for idx in range(len(self.label_names))
        }
        self.object_query: Optional[ObjectQuery] = None
        self.map_export_session: Optional[Path] = None
        self.pending_query_goals: Deque[MappedObject] = deque()
        self.highlighted_query_goal: Optional[MappedObject] = None
        self.query_callback_group = MutuallyExclusiveCallbackGroup()
        self.query_service = self.create_service(
            QueryObjects,
            "query_objects",
            self._handle_query_objects,
            callback_group=self.query_callback_group,
        )
        self.query_markers_pub = self.create_publisher(
            MarkerArray, "query_result_markers", latched_qos
        )
        self.query_poses_pub = self.create_publisher(
            PoseArray, "query_result_poses", latched_qos
        )
        self.query_goal_pub = self.create_publisher(
            PoseStamped, "/move_base_simple/goal", 10
        )
        self.publish_next_goal_service = self.create_service(
            Trigger,
            "publish_next_goal",
            self._handle_publish_next_goal,
            callback_group=self.query_callback_group,
        )
        self.clear_query_results_service = self.create_service(
            Trigger,
            "clear_query_results",
            self._handle_clear_query_results,
            callback_group=self.query_callback_group,
        )
        self.save_map_service = self.create_service(
            Trigger, "save_map", self._handle_save_map,
            callback_group=self.query_callback_group,
        )

        self.semantic_map_timer = None
        if self.config.semantic_publish_period_s > 0.0:
            self.semantic_map_timer = self.create_timer(
                self.config.semantic_publish_period_s,
                self._semantic_map_timer_callback,
            )
        object_period = self.config.semantic_objects_period_s
        self.semantic_objects_timer = self.create_timer(
            object_period if object_period > 0.0 else 2.0,
            self._semantic_objects_timer_callback,
        )

        self.worker = ImageWorker(
            self,
            self.config.worker,
            "input_image",
            CompressedImage if self.config.compressed_image else Image,
            self._spin_once,
        )

        model = getattr(self.vlm_model, "model", None)
        device = getattr(model, "device", "api")
        self.get_logger().info(f"Device: {device}")
        self.get_logger().info("Semantic map node initialized.")

    def _configure_classes(self) -> None:
        vlm_model_name = getattr(self.config.vlm, "model", "")
        if "pf" in vlm_model_name:
            return
        classes_file = Path(self.config.classes_file)
        if not classes_file.exists():
            if self.config.classes_file:
                self.get_logger().warn(
                    f"Classes file {classes_file} does not exist. Using model defaults."
                )
            return
        with classes_file.open("r") as handle:
            class_names = [line.strip() for line in handle.readlines() if line.strip()]
        if not hasattr(self.vlm_model, "set_classes"):
            success = False
        else:
            success = self.vlm_model.set_classes(class_names)
        if not success:
            self.get_logger().warn("Model does not support setting classes.")
        else:
            self.get_logger().info(
                f"Loaded {len(class_names)} classes from {classes_file}."
            )

    def _camera_info_callback(self, msg: CameraInfo) -> None:
        self.calibration = calibration = CameraCalibration.from_message(msg)
        self.destroy_subscription(self.camera_info_sub)
        self.get_logger().info(
            f"Camera intrinsics set: fx={calibration.fx}, fy={calibration.fy}, "
            f"cx={calibration.cx}, cy={calibration.cy}"
        )

    def _handle_set_prompt(self, req: SetPrompt, response):
        self.prompt = req.prompt
        self.get_logger().info(f"Prompt updated to: {self.prompt}")
        response.success = True
        return response

    def _pcl_callback(self, msg: PointCloud2) -> None:
        stamp = msg.header.stamp
        if stamp.sec == 0 and stamp.nanosec == 0:
            return
        started = time.perf_counter()
        try:
            body2world = self.tf_buffer.lookup_transform(
                self.config.target_frame,
                self.config.body_frame,
                tf_time(msg.header.stamp, self.config.use_tf_current_time),
                Duration(seconds=3.0),
            )
            points = self.lidar_transform.points_in_target(msg, body2world)
            if not len(points):
                return

            with self.map_lock:
                self.voxel_map.add_geometry(points)
                self.latest_output_stamp = msg.header.stamp
            self.runtime_log.write(
                "lidar_ingest",
                (time.perf_counter() - started) * 1000,
                msg.header,
                active_points=len(points),
            )
        except (
            tf2_ros.LookupException,
            tf2_ros.ExtrapolationException,
            tf2_ros.ConnectivityException,
        ) as e:
            self.get_logger().warn(f"TF lookup failed: {e}")
        except Exception as e:
            self.get_logger().error(f"Error processing pointcloud: {e}")

    def _spin_once(self, header: Header, image: np.ndarray) -> None:
        calibration = self.calibration
        image = calibration.undistort(image)

        start_time = time.time()
        bboxes: List[BoundingBox] = self.vlm_model.detect(
            cv2.cvtColor(image, cv2.COLOR_RGB2BGR),
            self.prompt,
            confidence_threshold=self.confidence_threshold,
        )
        detection_ms = (time.time() - start_time) * 1000.0
        self.runtime_log.write(
            "vlm_2d_object_detection",
            detection_ms,
            header,
            detections=len(bboxes),
        )
        if self.config.verbose:
            self.get_logger().info(
                f"Detected {len(bboxes)} objects in {detection_ms:.2f} ms."
            )

        bboxes = self.image_self_mask.filter_detections(bboxes, image.shape)
        if self.detections_image_pub.get_subscription_count():
            self._publish_detections_image(image, bboxes)
        if calibration.fx is None or not any(bbox.mask is not None for bbox in bboxes):
            return

        image_tf_time = self._image_tf_time(header.stamp)
        if image_tf_time is None:
            return
        active_center = self._lookup_active_window_center(image_tf_time)
        with self.map_lock:
            self.latest_output_stamp = header.stamp
        active_points = self.voxel_map.active_geometry(active_center)
        if not len(active_points):
            return

        started = time.perf_counter()
        updated = self._update_semantic_map(
            image_tf_time, bboxes, active_points, image, calibration
        )
        self.runtime_log.write(
            "semantic_map_update",
            (time.perf_counter() - started) * 1000,
            header,
            detections=len(bboxes),
            active_points=len(active_points),
            updated=int(updated),
        )

    def _publish_detections_image(
        self, image: np.ndarray, bboxes: List[BoundingBox]
    ) -> None:
        annotated = draw_detections(
            image,
            bboxes,
            lambda label: self.class_colors.get(label) or self._color_for_label(label),
        )
        self.detections_image_pub.publish(
            Conversions.to_sensor_image(annotated, encoding="bgr8")
        )

    @classmethod
    def _color_for_label(cls, label: str) -> Tuple[int, int, int]:
        if label == cls.NO_SEMANTICS_LABEL:
            return NO_SEMANTICS_COLOR
        digest = hashlib.sha1(label.encode("utf-8")).digest()
        return (
            64 + digest[0] % 160,
            64 + digest[1] % 160,
            64 + digest[2] % 160,
        )

    def _image_tf_time(self, stamp) -> Optional[Time]:
        lookup_time = tf_time(stamp, self.config.use_tf_current_time)
        offset = self.config.camera_time_offset_s
        if self.config.use_tf_current_time or offset == 0.0:
            return lookup_time
        corrected_ns = lookup_time.nanoseconds + round(offset * 1e9)
        if lookup_time.nanoseconds == 0 or corrected_ns <= 0:
            self.get_logger().warn("Camera timestamp is invalid for the configured TF time offset.")
            return None
        return Time(nanoseconds=corrected_ns, clock_type=lookup_time.clock_type)

    def _lookup_active_window_center(self, lookup_time: Time) -> Optional[np.ndarray]:
        if not self.config.active_window_enabled:
            return None
        try:
            transform = self.tf_buffer.lookup_transform(
                self.config.target_frame,
                self.config.body_frame,
                lookup_time,
                Duration(seconds=0.5),
            )
            return np.array(
                [
                    transform.transform.translation.x,
                    transform.transform.translation.y,
                    transform.transform.translation.z,
                ],
                dtype=np.float32,
            )
        except (
            tf2_ros.LookupException,
            tf2_ros.ExtrapolationException,
            tf2_ros.ConnectivityException,
        ) as e:
            self.get_logger().warn(f"Active-window TF lookup failed: {e}")
            return None

    def _current_output_header(self) -> Header:
        with self.map_lock:
            stamp = self.latest_output_stamp
        if stamp.sec == 0 and stamp.nanosec == 0:
            stamp = self.get_clock().now().to_msg()
        return Header(frame_id=self.config.target_frame, stamp=stamp)

    def _semantic_map_timer_callback(self) -> None:
        with self.map_lock:
            revision = self.voxel_map.revision
        if revision == self.semantic_map_published_revision:
            return
        self._publish_semantic_map(self._current_output_header())
        self.semantic_map_published_revision = revision

    def _semantic_objects_timer_callback(self) -> None:
        object_detection_start = time.perf_counter()
        with self.map_lock:
            revision = self.semantic_objects_revision
            if (
                revision == self.semantic_objects_published_revision
                and not self.voxel_map.dirty_labels
            ):
                return
        with self.object_clusters_lock:
            self._rebuild_dirty_object_clusters()
            objects = self.object_tracker.snapshot()
            provisional = self.object_tracker.provisional_count()
        if (
            self.config.publish_semantic_objects
            and self.config.semantic_objects_period_s > 0.0
        ):
            header = self._current_output_header()
            markers_count = self._publish_semantic_objects(header, objects)
            view_counts = [len(obj.views) for obj in objects]
            self.runtime_log.write(
                "object_detection_3d",
                (time.perf_counter() - object_detection_start) * 1000.0,
                header,
                semantic_objects=len(objects),
                markers=markers_count,
                notes=(
                    f"keyviews={sum(view_counts)} min_keyviews={min(view_counts, default=0)} "
                    f"max_keyviews={max(view_counts, default=0)} provisional={provisional}"
                ),
            )
        self.semantic_objects_published_revision = revision

    def _select_dbscan_cluster(
        self,
        box_points_camera: np.ndarray,
        rot: np.ndarray,
        t: np.ndarray,
    ) -> np.ndarray:
        if self.config.min_points_per_cluster == 2:
            selected = largest_two_point_dbscan_cluster(
                box_points_camera, self.config.eps_dbscan
            )
            return camera_to_target(selected, rot, t)

        clusters = dbscan_clusters(
            box_points_camera,
            self.config.eps_dbscan,
            self.config.min_points_per_cluster,
        )
        if not clusters:
            return np.empty((0, 3))
        selected_idx = max(range(len(clusters)), key=lambda idx: len(clusters[idx]))
        return camera_to_target(clusters[selected_idx], rot, t)

    def _select_front_surface_points(
        self,
        box_points_camera: np.ndarray,
        box_uv: np.ndarray,
        rot: np.ndarray,
        t: np.ndarray,
    ) -> np.ndarray:
        selected, _ = front_surface(box_points_camera, box_uv, self.config)
        return camera_to_target(selected, rot, t)

    def _associate_points(
        self,
        box_points_camera: np.ndarray,
        box_uv: np.ndarray,
        rot: np.ndarray,
        t: np.ndarray,
    ) -> np.ndarray:
        if self.association_method == "front_surface":
            return self._select_front_surface_points(box_points_camera, box_uv, rot, t)
        if self.association_method == "dbscan":
            return self._select_dbscan_cluster(box_points_camera, rot, t)
        return camera_to_target(box_points_camera, rot, t)

    def _update_semantic_map(
        self,
        image_tf_time: Time,
        bboxes: List[BoundingBox],
        points_world: np.ndarray,
        image: np.ndarray,
        calibration: CameraCalibration,
    ) -> bool:
        try:
            transform = self.tf_buffer.lookup_transform(
                self.config.camera_frame,
                self.config.target_frame,
                image_tf_time,
                Duration(seconds=3.0),
            )
            translation = np.array(
                [
                    transform.transform.translation.x,
                    transform.transform.translation.y,
                    transform.transform.translation.z,
                ]
            )
            quat = np.array(
                [
                    transform.transform.rotation.x,
                    transform.transform.rotation.y,
                    transform.transform.rotation.z,
                    transform.transform.rotation.w,
                ]
            )
            rot = R.from_quat(quat).as_matrix()
            t = translation.reshape(3, 1)
            points_camera = (rot @ points_world.T + t).T
            valid_depth = points_camera[:, 2] > 0
            points_camera = points_camera[valid_depth]
            if len(points_camera) == 0:
                return False

            projected = calibration.project(points_camera)
            u, v = projected.T
            height, width = image.shape[:2]
            in_image = (u >= 0) & (u < width) & (v >= 0) & (v < height)
            points_camera = points_camera[in_image]
            proj_points_uv = projected[in_image]
            if not len(points_camera):
                return False
            uv = np.round(proj_points_uv).astype(np.int32)
            rounded_inside = (uv[:, 0] < width) & (uv[:, 1] < height)
            mask_uv = uv[rounded_inside]
            mask_points = points_camera[rounded_inside]
            mask_u, mask_v = mask_uv.T

            updated = False
            camera_position = (-rot.T @ t).ravel()
            for bbox in bboxes:
                label_idx = self.label_to_index.get(bbox.details)
                if label_idx is None:
                    self.get_logger().warn(f"Skipping unknown label {bbox.details!r}.")
                    continue
                if bbox.mask is None:
                    continue
                if bbox.mask.shape == (height, width):
                    inside = bbox.mask[mask_v, mask_u].astype(bool, copy=False)
                    box_points_camera, box_uv = mask_points[inside], mask_uv[inside]
                else:
                    box_points_camera, box_uv = points_in_mask(
                        points_camera, proj_points_uv, bbox.mask
                    )
                if len(box_points_camera) < self.config.min_points_per_cluster:
                    continue
                selected_world = self._associate_points(
                    box_points_camera, box_uv, rot, t
                )
                if len(selected_world) < self.config.min_points_per_cluster:
                    continue
                self._update_semantic_voxels(
                    selected_world,
                    label_idx,
                    bbox.confidence,
                    image,
                    bbox.mask,
                    camera_position,
                )
                updated = True
            if updated:
                with self.map_lock:
                    self.voxel_map.revision += 1
                    self.semantic_objects_revision += 1
            return updated
        except Exception as e:
            self.get_logger().error(f"Error updating semantic map: {e}")
            return False

    def _update_semantic_voxels(
        self,
        points_world: np.ndarray,
        label_idx: int,
        confidence: Optional[float],
        image: np.ndarray,
        mask: np.ndarray,
        camera_position: np.ndarray,
    ) -> None:
        if len(points_world) == 0:
            return
        unique_voxels = unique_voxel_keys(
            np.floor(points_world / self.config.voxel_size).astype(np.int32)
        )
        voxel_keys = list(map(tuple, unique_voxels.tolist()))
        view = None
        bearing = camera_position - points_world.mean(axis=0)
        length = np.linalg.norm(bearing)
        if label_idx != self.no_semantics_idx:
            config = self.config.object_query
            try:
                view = make_keyview(
                    image,
                    mask,
                    frozenset(voxel_keys),
                    bearing / length if length > 0 else bearing,
                    max(0.0, config.crop_padding),
                    max(1, config.crop_max_side),
                )
            except cv2.error as exc:
                self.get_logger().warn(f"Could not encode a key view: {exc}")

        with self.map_lock:
            if view is not None:
                self.pending_keyviews[label_idx].append(view)
                self.voxel_map.dirty_labels.setdefault(label_idx, None)
            self.voxel_map.update_labels(voxel_keys, label_idx, confidence, view)

    def _build_semantic_cloud_message(self, header: Header) -> Optional[PointCloud2]:
        records, confidences = self.voxel_map.visual_records()
        if len(records) == 0:
            return None
        if self.config.active_window_apply_to_visualization:
            active_center = self._lookup_active_window_center(
                tf_time(header.stamp, self.config.use_tf_current_time)
            )
            if active_center is not None:
                mask = self.voxel_map.active_window_mask(records[:, :3], active_center)
                records = records[mask]
                confidences = confidences[mask]
        publish_idx = self.voxel_map.downsample_indices(
            records[:, :3],
            confidences,
            self.config.semantic_visualization_voxel_size,
            self.config.semantic_visualization_max_points,
        )
        if len(publish_idx) == 0:
            return None
        publish_records = records[publish_idx]
        msg = PointCloud2()
        msg.header = Header(frame_id=self.config.target_frame, stamp=header.stamp)
        msg.height = 1
        msg.width = len(publish_records)
        msg.fields = self.semantic_cloud_fields
        msg.is_bigendian = False
        msg.point_step = 16
        msg.row_step = msg.point_step * msg.width
        msg.is_dense = True
        msg.data = publish_records.astype(np.float32, copy=False).tobytes()
        return msg

    def _publish_semantic_map(self, header: Header) -> None:
        started = time.perf_counter()
        cloud_msg = self._build_semantic_cloud_message(header)
        if cloud_msg is not None:
            self.semantic_map_pub.publish(cloud_msg)
            self.runtime_log.write(
                "semantic_cloud_publish",
                (time.perf_counter() - started) * 1000,
                header,
                active_points=cloud_msg.width,
            )

    def _rebuild_dirty_object_clusters(
        self, all_pending: bool = False, *, capture_map: bool = False
    ):
        map_snapshot = None
        with self.map_lock:
            if capture_map:
                header = Header(
                    frame_id=self.config.target_frame, stamp=self.latest_output_stamp
                )
                map_snapshot = (header, self.voxel_map.export_records_locked())
            limit = max(1, self.config.semantic_object_max_dirty_labels_per_cycle)
            labels = list(self.voxel_map.dirty_labels)
            if not all_pending:
                labels = labels[:limit]
            snapshots = {
                label: (
                    self.voxel_map.voxels_by_label[label].copy(),
                    list(self.pending_keyviews[label])
                    + list(dict.fromkeys(self.voxel_map.keyview_seeds[label].values())),
                )
                for label in labels
            }
            for label in labels:
                self.pending_keyviews[label].clear()
                self.voxel_map.dirty_labels.pop(label)

        for label_idx, (voxels, views) in snapshots.items():
            clusters = self.voxel_map.extract_clusters(voxels)
            tracked_keys = self.object_tracker.rebuild(
                self.label_names[label_idx], clusters, views
            )
            with self.map_lock:
                self.voxel_map.set_tracked_voxels(label_idx, tracked_keys)
        return map_snapshot

    def _publish_semantic_objects(
        self, header: Header, objects: List[MappedObject]
    ) -> int:
        markers = semantic_object_markers(
            header, objects, self.class_colors, self.config
        )
        self.semantic_objects_pub.publish(markers)
        return len(markers.markers)

    def _handle_query_objects(
        self, request: QueryObjects.Request, response: QueryObjects.Response
    ) -> QueryObjects.Response:
        query = request.query.strip()
        if not query:
            response.message = "Query must contain text."
            return response

        try:
            header, cloud, objects = self._capture_map_snapshot()
            trace = ObjectQueryTrace(
                verification_enabled=self.config.object_query.verify_keyviews
            )
            selected = []
            query_error = None
            try:
                if objects:
                    if self.object_query is None:
                        self.object_query = ObjectQuery(self.config.object_query)
                    selected = self.object_query.select(
                        query, header.frame_id, objects, trace=trace
                    )
            except Exception as exc:
                query_error = type(exc).__name__
                self.get_logger().error(f"Object query failed ({query_error}).")

            archive = {
                **vars(trace),
                "query": query,
                "status": "failed" if query_error else "completed",
                "error": query_error,
            }
            output = self._save_map_snapshot(header, cloud, objects, query_trace=archive)
            report = output / "index.html"
            if query_error:
                response.message = f"Object query failed ({query_error}). Archive saved to {report}."
                return response

            self._publish_query_results(header, selected)
            self.pending_query_goals = deque(selected)
            response.success = True
            response.object_ids = [obj.object_id for obj in selected]
            response.message = (
                f"Selected {len(selected)} of {len(objects)} mapped objects. "
                f"Archive saved to {report}."
            )
        except Exception as exc:
            response.message = f"Could not complete the object query archive: {exc}"
            self.get_logger().error(response.message)

        return response

    def _handle_publish_next_goal(
        self, request: Trigger.Request, response: Trigger.Response
    ) -> Trigger.Response:
        if not self.pending_query_goals:
            response.message = "No pending object goals. Run an object query to select goals."
            self.get_logger().error(response.message)
            return response

        obj = self.pending_query_goals[0]
        header = Header(
            frame_id=self.config.target_frame, stamp=self.get_clock().now().to_msg()
        )
        self.query_goal_pub.publish(PoseStamped(header=header, pose=query_goal_pose(obj)))
        self.pending_query_goals.popleft()
        self.highlighted_query_goal = obj
        self._publish_query_results(header, list(self.pending_query_goals))

        response.success = True
        response.message = (
            f"Published goal for {obj.label} (ID {obj.object_id}). "
            f"{len(self.pending_query_goals)} goals remaining."
        )
        return response

    def _handle_clear_query_results(
        self, request: Trigger.Request, response: Trigger.Response
    ) -> Trigger.Response:
        cleared = len(self.pending_query_goals)
        self.pending_query_goals.clear()
        self.highlighted_query_goal = None
        self._publish_query_results(self._current_output_header(), [])
        response.success = True
        response.message = f"Cleared {cleared} pending object goals."
        return response

    def _handle_save_map(
        self, request: Trigger.Request, response: Trigger.Response
    ) -> Trigger.Response:
        try:
            header, cloud, objects = self._capture_map_snapshot()
            output = self._save_map_snapshot(header, cloud, objects)
        except Exception as exc:
            response.message = f"Could not save semantic map: {exc}"
            self.get_logger().error(response.message)
            return response

        response.success = True
        response.message = f"Saved {len(cloud[0])} points and {len(objects)} objects to {output}."
        return response

    def _capture_map_snapshot(self):
        with self.object_clusters_lock:
            header, cloud = self._rebuild_dirty_object_clusters(
                all_pending=True, capture_map=True
            )
            objects = self.object_tracker.snapshot()
        return header, cloud, objects

    def _save_map_snapshot(self, header, cloud, objects, *, query_trace=None) -> Path:
        captions = {}
        if self.object_query is not None:
            captions = {
                object_id: record["caption"]
                for object_id, record in self.object_query.captions_for(objects).items()
            }
        self.map_export_session = save_semantic_map(
            self.config.map_save_directory, header, self.config.voxel_size,
            self.label_names, cloud, objects,
            session=self.map_export_session, captions=captions, query_trace=query_trace,
        )
        return self.map_export_session

    def _publish_query_results(
        self, header: Header, objects: List[MappedObject]
    ) -> None:
        poses, markers = query_result_messages(
            header, objects, self.config.voxel_size, self.highlighted_query_goal
        )
        self.query_poses_pub.publish(poses)
        self.query_markers_pub.publish(markers)

    def destroy_node(self) -> bool:
        self.worker.stop()
        if self.object_query is not None:
            self.object_query.client.close()
        self.runtime_log.close()
        return super().destroy_node()


def main(args=None) -> None:
    rclpy.init(args=args)
    node = SemanticMapNode()
    executor = MultiThreadedExecutor(num_threads=3)
    executor.add_node(node)
    try:
        executor.spin()
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        executor.shutdown()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()

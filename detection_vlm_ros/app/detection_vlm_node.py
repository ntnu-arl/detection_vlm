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
"""Detection VLM ROS node."""

import struct
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, List, Optional, Tuple

import cv2
import numpy as np
import open3d as o3d
import rclpy
import tf2_ros
from builtin_interfaces.msg import Duration as DurationMsg
from geometry_msgs.msg import Pose
from rcl_interfaces.msg import SetParametersResult
from rclpy.duration import Duration
from rclpy.node import Node
from scipy.spatial.transform import Rotation as R
from sensor_msgs.msg import CameraInfo, CompressedImage, Image, PointCloud2, PointField
from spark_config.config import Config, config_field
from std_msgs.msg import Header
from vision_msgs.msg import BoundingBox3D, BoundingBox3DArray
from visualization_msgs.msg import Marker, MarkerArray

import detection_vlm_python.models  # noqa: F401 (registers model configs)
import detection_vlm_ros.point_cloud2 as pc2
from detection_vlm_msgs.srv import SetPrompt
from detection_vlm_python import BoundingBox
from detection_vlm_ros import ImageWorker, ImageWorkerConfig
from detection_vlm_ros.node_config import (
    CameraIntrinsics,
    DistortionCoeffs,
    Lidar2BodyTransform,
    load_node_config,
)
from detection_vlm_ros.ros_conversions import Conversions, stamp_seconds
from detection_vlm_ros.sensor_geometry import (
    CameraCalibration,
    camera_to_target,
    dbscan_clusters,
    front_surface,
    lidar_points_in_target,
    points_in_mask,
    tf_time,
)
from detection_vlm_ros.visualization import (
    BOX_EDGES,
    box_corners,
    draw_detections,
    point,
)


@dataclass
class DetectionVLMNodeConfig(Config):
    vlm: Any = config_field("detection_vlm_model", default="openai")
    prompt: str = ""
    worker: ImageWorkerConfig = field(default_factory=ImageWorkerConfig)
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
    voxel_size: float = 0.05
    min_points_per_cluster: int = 30
    eps_dbscan: float = 0.2
    compressed_image: bool = False
    use_masks_for_projection: bool = True
    publish_debug_clusters: bool = False
    association_method: str = "dbscan"
    front_surface_cell_size_px: int = 20
    front_surface_depth_band: float = 0.20
    front_surface_depth_band_scale: float = 0.05
    front_surface_depth_percentile: float = 20.0
    front_surface_outlier_std_ratio: float = 1.5
    keep_boxes: bool = False
    classes_file: str = ""
    camera_intrinsics: CameraIntrinsics = field(default_factory=CameraIntrinsics)
    distortion_coeffs: DistortionCoeffs = field(default_factory=DistortionCoeffs)


class DetectionVLMNode(Node):
    """ROS node for detection VLM."""

    def __init__(self) -> None:
        """Initialize the Detection VLM ROS node."""
        super().__init__("detection_vlm_node")
        self.config = load_node_config(self, DetectionVLMNodeConfig)
        self.prompt = self.config.prompt
        # Initialize VLM model
        self.vlm_model = self.config.vlm.create()
        self.confidence_threshold = getattr(
            self.vlm_model.config, "confidence_threshold", None
        )
        if self.confidence_threshold is not None:
            self.declare_parameter(
                "confidence_threshold", float(self.confidence_threshold)
            )
            self.confidence_threshold = (
                self.get_parameter("confidence_threshold")
                .get_parameter_value()
                .double_value
            )
            self.add_on_set_parameters_callback(self._on_parameter_update)
        self.association_method = self.config.association_method.strip().lower()
        if self.association_method not in {"dbscan", "front_surface"}:
            self.get_logger().warn(
                f"Unknown association_method={self.config.association_method!r}, falling back to 'dbscan'."
            )
            self.association_method = "dbscan"
        self.get_logger().info(f"Initializing with {self.config.show()}")

        vlm_model_name = getattr(self.config.vlm, "model", "")
        if "pf" not in vlm_model_name:
            classes_file = Path(self.config.classes_file)
            if classes_file.exists():
                with classes_file.open("r") as f:
                    class_names = [
                        line.strip() for line in f.readlines() if line.strip()
                    ]
                if not hasattr(self.vlm_model, "set_classes"):
                    success = False
                else:
                    success = self.vlm_model.set_classes(class_names)
                if not success:
                    self.get_logger().warn("Model does not support setting classes.")
                elif self.config.verbose:
                    self.get_logger().info(
                        f"Loaded {len(class_names)} classes from {classes_file}."
                    )

        # Set up image worker and ROS interfaces
        self.worker = ImageWorker(
            self,
            self.config.worker,
            "input_image",
            CompressedImage if self.config.compressed_image else Image,
            self._spin_once,
        )
        self.srv = self.create_service(SetPrompt, "set_prompt", self._handle_set_prompt)
        self.detections_image_pub = self.create_publisher(Image, "detections_image", 1)

        self.pcl_sub = self.create_subscription(
            PointCloud2, "input_pointcloud", self._pcl_callback, 1
        )
        self.pcl_pub = self.create_publisher(PointCloud2, "accumulated_pointcloud", 1)
        self.debug_clusters_pub = self.create_publisher(
            PointCloud2, "debug_clusters_pointcloud", 1
        )
        self.bbox3d_pub = self.create_publisher(
            BoundingBox3DArray, "detected_bboxes_3d", 1
        )
        self.vis_3dboxes_pub = self.create_publisher(
            MarkerArray, "visualization_3d_bboxes", 1
        )
        self.camera_info_sub = self.create_subscription(
            CameraInfo, "input_camera_info", self._camera_info_callback, 1
        )

        self.boxes_id = 0

        self.calibration = CameraCalibration.from_config(
            self.config.camera_intrinsics, self.config.distortion_coeffs
        )

        # Set up TF2 listener
        self.tf_buffer = tf2_ros.Buffer(cache_time=Duration(seconds=30.0))
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)

        self.accumulated_cloud = o3d.geometry.PointCloud()

        # Generate N different random colors for visualization, N is number of classes
        names = list(getattr(self.vlm_model, "names", {}).values())
        colors = np.random.randint(0, 255, size=(len(names), 3))
        # Generate a dict mapping class names to colors
        self.class_colors = {
            names[i]: tuple(int(c) for c in colors[i]) for i in range(len(names))
        }

        model = getattr(self.vlm_model, "model", None)
        device = getattr(model, "device", "api")
        self.get_logger().info(f"Device: {device}")
        self.get_logger().info("Detection VLM node initialized.")

    def _camera_info_callback(self, msg: CameraInfo) -> None:
        """Callback to process incoming camera info messages.
        :param msg: Incoming CameraInfo message.
        """
        self.calibration = calibration = CameraCalibration.from_message(msg)
        self.destroy_subscription(self.camera_info_sub)
        self.get_logger().info(
            f"Camera intrinsics set: fx={calibration.fx}, fy={calibration.fy}, "
            f"cx={calibration.cx}, cy={calibration.cy}"
        )

    def _on_parameter_update(self, params):
        for param in params:
            if param.name == "confidence_threshold":
                try:
                    self.confidence_threshold = float(param.value)
                except (TypeError, ValueError):
                    return SetParametersResult(
                        successful=False,
                        reason="confidence_threshold must be a number",
                    )
                self.get_logger().info(
                    f"Updated confidence threshold: {self.confidence_threshold}"
                )
        return SetParametersResult(successful=True)

    def _pcl_callback(self, msg: PointCloud2) -> None:
        """Callback to process incoming point cloud messages.
        :param msg: Incoming PointCloud2 message.
        """
        try:
            body2world = self.tf_buffer.lookup_transform(
                self.config.target_frame,
                self.config.body_frame,
                tf_time(msg.header.stamp, self.config.use_tf_current_time),
                Duration(seconds=3.0),
            )
            points = lidar_points_in_target(
                msg,
                self.config.lidar_to_body_transform,
                body2world,
                self.get_clock().now().to_msg(),
                self.config.min_point_r,
                self.config.max_point_r,
                dtype=np.float64,
            )
            if not len(points):
                return

            # Convert to Open3D cloud and merge
            new_cloud = o3d.geometry.PointCloud()
            new_cloud.points = o3d.utility.Vector3dVector(points)

            # Combine with existing
            self.accumulated_cloud += new_cloud

            # Apply voxel downsampling in place (keeps only one downsampled cloud)
            self.accumulated_cloud = self.accumulated_cloud.voxel_down_sample(
                self.config.voxel_size
            )

        except (
            tf2_ros.LookupException,
            tf2_ros.ExtrapolationException,
            tf2_ros.ConnectivityException,
        ) as e:
            self.get_logger().warn(
                f"[PersistentVoxelAccumulator] TF lookup failed: {e}"
            )
        except Exception as e:
            self.get_logger().error(
                f"[PersistentVoxelAccumulator] Error processing pointcloud: {e}"
            )

        if len(self.accumulated_cloud.points) > 0:
            if self.config.verbose:
                self.get_logger().info(
                    f"Accumulated cloud has {len(self.accumulated_cloud.points)} points."
                )
            # Publish accumulated cloud
            pcl_msg = pc2.create_cloud_xyz32(
                Header(frame_id=self.config.target_frame, stamp=msg.header.stamp),
                np.asarray(self.accumulated_cloud.points),
            )
            self.pcl_pub.publish(pcl_msg)
            if self.config.verbose:
                self.get_logger().info("Published accumulated point cloud.")

    def _handle_set_prompt(self, req: SetPrompt, response):
        """Handle set prompt service call.
        :param req: Service request containing the new prompt.
        :return: Service response indicating success.
        """
        self.prompt = req.prompt
        self.get_logger().info(f"Prompt updated to: {self.prompt}")
        response.success = True
        return response

    def _spin_once(self, header: Header, image: np.ndarray) -> None:
        """Process a single image.
        :param header: ROS message header.
        :param image: Input image as a NumPy array.
        """
        if self.config.verbose:
            self.get_logger().info(
                f"Processing image at time {stamp_seconds(header.stamp)}"
            )
        calibration = self.calibration
        image = calibration.undistort(image)

        start_time = time.time()
        bboxes: List[BoundingBox] = self.vlm_model.detect(
            cv2.cvtColor(image, cv2.COLOR_RGB2BGR),
            self.prompt,
            confidence_threshold=self.confidence_threshold,
        )
        if len(bboxes) == 0:
            if self.config.verbose:
                self.get_logger().info("No objects detected.")
            return
        if self.config.verbose:
            self.get_logger().info(
                f"Detected {len(bboxes)} objects in {time.time() - start_time:.2f} seconds."
            )

        def color_for_label(label):
            if label in self.class_colors:
                return self.class_colors[label]
            return tuple(np.random.randint(0, 255, size=3).tolist())

        annotated = draw_detections(image, bboxes, color_for_label)
        self.detections_image_pub.publish(
            Conversions.to_sensor_image(annotated, encoding="bgr8")
        )

        if len(self.accumulated_cloud.points) > 0 and calibration.fx is not None:
            self.process_3d_bboxes(header, bboxes, self.accumulated_cloud, calibration)

    def _get_detection_points(
        self,
        points_camera: np.ndarray,
        proj_points_uv: np.ndarray,
        bbox: BoundingBox,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Get projected map points associated with a 2D detection."""
        if self.config.use_masks_for_projection and bbox.mask is not None:
            return points_in_mask(points_camera, proj_points_uv, bbox.mask)

        uv = np.round(proj_points_uv).astype(int)
        mask = (
            (uv[:, 0] >= bbox.x0)
            & (uv[:, 0] <= bbox.x1)
            & (uv[:, 1] >= bbox.y0)
            & (uv[:, 1] <= bbox.y1)
            & (points_camera[:, 2] > 0)
        )
        return points_camera[mask], uv[mask]

    def _select_dbscan_cluster(
        self,
        box_points_camera: np.ndarray,
        selected_color: Tuple[int, int, int],
        rot: np.ndarray,
        t: np.ndarray,
    ) -> Tuple[np.ndarray, List[Tuple[float, float, float, float]]]:
        """Select a DBSCAN cluster and prepare optional debug points."""
        clusters = dbscan_clusters(
            box_points_camera,
            self.config.eps_dbscan,
            self.config.min_points_per_cluster,
        )
        if not clusters:
            return np.empty((0, 3)), []

        largest_cluster = max(range(len(clusters)), key=lambda idx: len(clusters[idx]))
        closest_z_cluster = int(
            np.argmin([np.mean(cluster[:, 2]) for cluster in clusters])
        )
        if largest_cluster == closest_z_cluster:
            selected_idx = largest_cluster
        elif len(clusters[largest_cluster]) >= 20 * len(clusters[closest_z_cluster]):
            selected_idx = largest_cluster
        else:
            selected_idx = closest_z_cluster

        debug_points = []
        if self.config.publish_debug_clusters:
            for cluster_idx, cluster in enumerate(clusters):
                cluster_world = camera_to_target(cluster, rot, t)
                color = (
                    selected_color
                    if cluster_idx == selected_idx
                    else self._random_color_from_points(cluster_world)
                )
                debug_points.extend(
                    self._build_colored_point_entries(cluster_world, color)
                )

        return camera_to_target(clusters[selected_idx], rot, t), debug_points

    def _select_front_surface_points(
        self,
        box_points_camera: np.ndarray,
        box_uv: np.ndarray,
        selected_color: Tuple[int, int, int],
        rot: np.ndarray,
        t: np.ndarray,
    ) -> Tuple[np.ndarray, List[Tuple[float, float, float, float]]]:
        """Select a robust front surface from projected accumulated points."""
        selected_camera, rejected_camera = front_surface(
            box_points_camera, box_uv, self.config
        )
        if (
            not len(selected_camera)
            or len(selected_camera) < self.config.min_points_per_cluster
        ):
            return np.empty((0, 3)), []

        debug_points = []
        if self.config.publish_debug_clusters:
            selected_world = camera_to_target(selected_camera, rot, t)
            debug_points.extend(
                self._build_colored_point_entries(selected_world, selected_color)
            )
            if len(rejected_camera) > 0:
                rejected_world = camera_to_target(rejected_camera, rot, t)
                debug_points.extend(
                    self._build_colored_point_entries(
                        rejected_world, self._random_color_from_points(rejected_world)
                    )
                )

        return camera_to_target(selected_camera, rot, t), debug_points

    def process_3d_bboxes(
        self,
        header: Header,
        bboxes: List[BoundingBox],
        cloud_map: o3d.geometry.PointCloud,
        calibration: Optional[CameraCalibration] = None,
    ) -> None:
        """Project detections into the map, associate points, and publish 3D boxes."""
        try:
            points_world = np.asarray(cloud_map.points)
            if points_world.size == 0:
                return

            transform = self.tf_buffer.lookup_transform(
                self.config.camera_frame,
                self.config.target_frame,
                tf_time(header.stamp, self.config.use_tf_current_time),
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
                return

            calibration = calibration or self.calibration
            proj_points_uv = calibration.project(points_camera)

            bbs3d = BoundingBox3DArray()
            bbs3d.header = header
            all_labels = []
            all_confidences = []
            debug_cluster_points = []

            for bbox in bboxes:
                box_points_camera, box_uv = self._get_detection_points(
                    points_camera, proj_points_uv, bbox
                )
                if len(box_points_camera) < self.config.min_points_per_cluster:
                    continue

                selected_color = self.class_colors.get(
                    bbox.details,
                    tuple(np.random.randint(0, 255, size=3).tolist()),
                )

                if self.association_method == "front_surface":
                    selected_world, debug_points = self._select_front_surface_points(
                        box_points_camera, box_uv, selected_color, rot, t
                    )
                else:
                    selected_world, debug_points = self._select_dbscan_cluster(
                        box_points_camera, selected_color, rot, t
                    )

                if len(selected_world) < self.config.min_points_per_cluster:
                    continue
                debug_cluster_points.extend(debug_points)

                cluster_cloud = o3d.geometry.PointCloud()
                cluster_cloud.points = o3d.utility.Vector3dVector(selected_world)
                aabb = cluster_cloud.get_axis_aligned_bounding_box()

                center = aabb.get_center()
                extent = aabb.get_extent()

                bbox3d = BoundingBox3D()
                bbox3d.center.position.x = center[0]
                bbox3d.center.position.y = center[1]
                bbox3d.center.position.z = center[2]
                bbox3d.center.orientation.w = 1.0
                bbox3d.size.x = extent[0]
                bbox3d.size.y = extent[1]
                bbox3d.size.z = extent[2]
                bbs3d.boxes.append(bbox3d)
                all_labels.append(bbox.details)
                all_confidences.append(bbox.confidence)

            if len(bbs3d.boxes) > 0:
                self.bbox3d_pub.publish(bbs3d)
                self._pub_visualization_3dboxes(bbs3d, all_labels, all_confidences)
            if self.config.publish_debug_clusters and debug_cluster_points:
                self.debug_clusters_pub.publish(
                    self._create_colored_pointcloud_msg(header, debug_cluster_points)
                )

        except Exception as e:
            self.get_logger().error(f"Error in process_3d_bboxes: {e}")

    @staticmethod
    def _pack_rgb(color: Tuple[int, int, int]) -> float:
        """Pack RGB bytes into the float format expected by PointCloud2 rgb fields."""
        rgb_uint32 = (color[0] << 16) | (color[1] << 8) | color[2]
        return struct.unpack("f", struct.pack("I", rgb_uint32))[0]

    @staticmethod
    def _random_color_from_points(points: np.ndarray) -> Tuple[int, int, int]:
        """Generate a stable pseudo-random color for a cluster from its centroid."""
        centroid = np.mean(points, axis=0)
        seed = int(np.abs(np.round(np.sum(centroid) * 1000.0))) % (2**32)
        rng = np.random.default_rng(seed)
        return tuple(int(c) for c in rng.integers(0, 256, size=3))

    def _build_colored_point_entries(
        self, points: np.ndarray, color: Tuple[int, int, int]
    ) -> List[Tuple[float, float, float, float]]:
        """Convert XYZ points to PointCloud2 entries with a packed rgb field."""
        packed_rgb = self._pack_rgb(color)
        return [
            (float(point[0]), float(point[1]), float(point[2]), packed_rgb)
            for point in points
        ]

    def _create_colored_pointcloud_msg(
        self, header: Header, points: List[Tuple[float, float, float, float]]
    ) -> PointCloud2:
        """Create a colored PointCloud2 message in the target frame."""
        fields = [
            PointField(name="x", offset=0, datatype=PointField.FLOAT32, count=1),
            PointField(name="y", offset=4, datatype=PointField.FLOAT32, count=1),
            PointField(name="z", offset=8, datatype=PointField.FLOAT32, count=1),
            PointField(name="rgb", offset=12, datatype=PointField.FLOAT32, count=1),
        ]
        cloud_header = Header(frame_id=self.config.target_frame, stamp=header.stamp)
        return pc2.create_cloud(cloud_header, fields, points)

    def _pub_visualization_3dboxes(
        self,
        msg: BoundingBox3DArray,
        labels: List[str],
        confidences: List[Optional[float]],
    ) -> None:
        markers = MarkerArray()
        for i, box in enumerate(msg.boxes):
            # --- Wireframe marker ---
            m = Marker()
            m.header = msg.header
            m.header.frame_id = self.config.target_frame
            m.ns = "bbox3d_wireframe"
            m.id = i + self.boxes_id
            m.type = Marker.LINE_LIST
            m.action = Marker.ADD
            m.pose = box.center

            corners = box_corners((box.size.x, box.size.y, box.size.z))
            m.points = [point(corners[i]) for edge in BOX_EDGES for i in edge]

            # Line color and thickness
            random_color = tuple(np.random.rand(3).tolist())
            if i < len(labels) and labels[i] in self.class_colors:
                random_color = tuple(c / 255.0 for c in self.class_colors[labels[i]])
            m.color.r = random_color[0]
            m.color.g = random_color[1]
            m.color.b = random_color[2]
            m.color.a = 1.0
            m.scale.x = 0.05 / 9.0  # line thickness

            m.lifetime = self._marker_lifetime()
            markers.markers.append(m)

            # --- Label marker ---
            label = Marker()
            label.header = msg.header
            label.header.frame_id = self.config.target_frame
            label.ns = "bbox3d_labels"
            label.id = 10000 + i + self.boxes_id
            label.type = Marker.TEXT_VIEW_FACING
            label.action = Marker.ADD

            # Position label slightly above the box
            label.pose = Pose()
            label.pose.position.x = box.center.position.x
            label.pose.position.y = box.center.position.y
            label.pose.position.z = box.center.position.z + box.size.z / 2.0 + 0.2
            label.pose.orientation.w = 1.0

            label.scale.z = 1.0
            label.color.r = 1.0
            label.color.g = 1.0
            label.color.b = 1.0
            label.color.a = 1.0

            # Set label text (adjust depending on your message)
            label.text = labels[i] if i < len(labels) else "Object"
            if i < len(confidences) and confidences[i] is not None:
                label.text += f" {confidences[i]:.2f}"

            label.lifetime = self._marker_lifetime()
            markers.markers.append(label)

        if self.config.keep_boxes:
            self.boxes_id += len(msg.boxes)
        self.vis_3dboxes_pub.publish(markers)

    def _marker_lifetime(self) -> DurationMsg:
        lifetime = DurationMsg()
        if self.config.keep_boxes:
            return lifetime
        lifetime.sec = int(self.config.worker.min_separation_s)
        lifetime.nanosec = int((self.config.worker.min_separation_s % 1.0) * 1e9)
        return lifetime


def main(args=None) -> None:
    """Main function to run the Detection VLM ROS node."""
    rclpy.init(args=args)
    node = DetectionVLMNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()

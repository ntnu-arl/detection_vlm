"""Image overlays and ROS marker construction for mapped objects."""

import cv2
import numpy as np
from geometry_msgs.msg import Point, Pose, PoseArray
from visualization_msgs.msg import Marker, MarkerArray

BOX_EDGES = (
    (0, 1),
    (1, 2),
    (2, 3),
    (3, 0),
    (4, 5),
    (5, 6),
    (6, 7),
    (7, 4),
    (0, 4),
    (1, 5),
    (2, 6),
    (3, 7),
)


def draw_detections(image, detections, color_for_label):
    """Draw detections on an RGB image and return a BGR overlay."""
    annotated = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    for box in detections:
        color = color_for_label(box.details)[::-1]
        cv2.rectangle(annotated, (box.x0, box.y0), (box.x1, box.y1), color, 2)
        text = box.details
        if box.confidence is not None:
            text += f" {box.confidence:.2f}"
        cv2.putText(
            annotated,
            text,
            (box.x0, box.y0 - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            color,
            2,
        )
        if box.mask is not None:
            mask_bytes = box.mask.astype(bool, copy=False).view(np.uint8)
            x, y, width, height = cv2.boundingRect(mask_bytes)
            if width and height:
                region = annotated[y : y + height, x : x + width]
                overlay = np.zeros_like(region)
                overlay[
                    box.mask[y : y + height, x : x + width].astype(bool, copy=False)
                ] = color
                cv2.addWeighted(region, 1.0, overlay, 0.5, 0, dst=region)
    return annotated


def box_corners(extent):
    x, y, z = np.asarray(extent, dtype=np.float64) / 2.0
    return np.array(
        [
            (-x, -y, -z),
            (x, -y, -z),
            (x, y, -z),
            (-x, y, -z),
            (-x, -y, z),
            (x, -y, z),
            (x, y, z),
            (-x, y, z),
        ]
    )


def point(values):
    x, y, z = map(float, values)
    return Point(x=x, y=y, z=z)


def _pose(position):
    pose = Pose(position=point(position))
    pose.orientation.w = 1.0
    return pose


def _marker(header, namespace, marker_id, marker_type, rgba):
    marker = Marker(header=header, ns=namespace, id=marker_id, type=marker_type)
    marker.pose.orientation.w = 1.0
    marker.color.r, marker.color.g, marker.color.b, marker.color.a = rgba
    return marker


def semantic_object_markers(header, objects, colors, config):
    markers = MarkerArray(markers=[Marker(action=Marker.DELETEALL)])
    for index, obj in enumerate(objects):
        cluster = obj.cluster
        first_id = index * 4
        rgb = tuple(channel / 255.0 for channel in colors[obj.label])
        corners = box_corners(cluster.extent) + cluster.center
        node_position = (*cluster.center[:2], config.semantic_object_node_height)

        box = _marker(
            header, "semantic_objects", first_id, Marker.LINE_LIST, (*rgb, 1.0)
        )
        box.points = [point(corners[i]) for edge in BOX_EDGES for i in edge]
        box.scale.x = 0.5 / 18.0

        connector = _marker(
            header,
            "semantic_object_connectors",
            first_id + 1,
            Marker.LINE_LIST,
            (*rgb, 0.8),
        )
        connector.points = [
            point(position)
            for corner in corners[4:]
            for position in (corner, node_position)
        ]
        connector.scale.x = 0.5 / 18.0

        node = _marker(
            header, "semantic_object_nodes", first_id + 2, Marker.SPHERE, (*rgb, 0.95)
        )
        node.pose = _pose(node_position)
        radius = config.semantic_object_node_radius
        node.scale.x = node.scale.y = node.scale.z = 2.0 * radius

        label = _marker(
            header,
            "semantic_object_labels",
            first_id + 3,
            Marker.TEXT_VIEW_FACING,
            (1.0, 1.0, 1.0, 1.0),
        )
        label.pose = _pose(node_position)
        label.pose.position.z += radius + config.semantic_object_text_offset
        label.scale.z = 0.3125
        label.text = obj.label
        if config.show_confidence:
            label.text += f" {cluster.confidence:.2f}"
        markers.markers.extend((box, connector, node, label))
    return markers


def query_goal_pose(obj):
    return _pose(obj.cluster.centroid)


def query_result_messages(header, objects, voxel_size, highlighted_goal=None):
    poses = PoseArray(header=header, poses=[query_goal_pose(obj) for obj in objects])
    markers = MarkerArray(markers=[Marker(header=header, action=Marker.DELETEALL)])
    displayed = list(enumerate(objects, start=1))
    if highlighted_goal is not None:
        displayed = [
            (rank, obj) for rank, obj in displayed
            if obj.object_id != highlighted_goal.object_id
        ]
        displayed.append((None, highlighted_goal))

    for marker_id, (rank, obj) in enumerate(displayed, start=1):
        cluster = obj.cluster
        if rank is None:
            box_color = (0.0, 1.0, 0.15, 0.6)
            label_color = (0.2, 1.0, 0.3, 1.0)
            prefix = "Staged goal"
        else:
            box_color = (0.0, 0.85, 1.0, 0.4)
            label_color = (0.1, 0.9, 1.0, 1.0)
            prefix = str(rank)

        box = _marker(header, "query_matches", marker_id, Marker.CUBE, box_color)
        box.pose = _pose(cluster.center)
        box.scale.x, box.scale.y, box.scale.z = (
            float(max(size, voxel_size)) for size in cluster.extent
        )

        label = _marker(
            header, "query_labels", marker_id, Marker.TEXT_VIEW_FACING, label_color
        )
        label.pose = _pose(cluster.center)
        label.pose.position.z += box.scale.z / 2 + 0.3
        label.scale.z = 0.32
        label.text = f"{prefix}. {obj.label} (ID {obj.object_id})"
        markers.markers.extend((box, label))
    return poses, markers

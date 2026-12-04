"""Array-based PointCloud2 transforms for the semantic mapper."""

import numpy as np
from scipy.spatial.transform import Rotation
from sensor_msgs.msg import PointField

XYZ_TYPES = {
    PointField.FLOAT32: "f4",
    PointField.FLOAT64: "f8",
    PointField.INT8: "i1",
    PointField.UINT8: "u1",
    PointField.INT16: "i2",
    PointField.UINT16: "u2",
    PointField.INT32: "i4",
    PointField.UINT32: "u4",
}


def read_xyz(cloud):
    """Decode XYZ while respecting PointCloud2 field offsets, strides and byte order."""
    fields = {field.name: field for field in cloud.fields}
    endian = ">" if cloud.is_bigendian else "<"
    axes = []
    for axis in "xyz":
        field = fields[axis]
        if field.count != 1:
            raise ValueError(f"PointCloud2 field {axis} must be scalar")
        dtype = np.dtype(endian + XYZ_TYPES[field.datatype])
        axes.append(
            np.ndarray(
                (cloud.height, cloud.width),
                dtype=dtype,
                buffer=cloud.data,
                offset=field.offset,
                strides=(cloud.row_step, cloud.point_step),
            )
        )
    return np.stack(axes, axis=2).reshape(-1, 3)


def rotation_matrix(quaternion):
    return Rotation.from_quat(
        (quaternion.x, quaternion.y, quaternion.z, quaternion.w)
    ).as_matrix()


def translation_vector(translation):
    return np.array((translation.x, translation.y, translation.z))


class LidarCloudTransform:
    """Cache fixed calibration and transform only in-range points into the map frame."""

    def __init__(self, lidar_to_body, min_range, max_range):
        self.rotation = rotation_matrix(lidar_to_body.quaternion)
        self.translation = translation_vector(lidar_to_body.translation)
        self.min_range = min_range
        self.max_range = max_range

    def points_in_target(self, msg, body_to_target):
        if msg.height == 0 or msg.width == 0:
            return np.empty((0, 3), dtype=np.float32)
        xyz = read_xyz(msg)
        xyz = xyz[np.isfinite(xyz).all(axis=1)]
        body = (xyz @ self.rotation.T + self.translation).astype(np.float32)
        ranges = np.linalg.norm(body, axis=1)
        keep = (ranges >= self.min_range) & (ranges <= self.max_range)
        body = body[keep]
        transform = body_to_target.transform
        return (
            body @ rotation_matrix(transform.rotation).T
            + translation_vector(transform.translation)
        ).astype(np.float32)

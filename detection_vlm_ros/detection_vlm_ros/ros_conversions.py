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
"""Module containing ROS message conversions."""

import cv2
import cv_bridge
import numpy as np
from sensor_msgs.msg import CompressedImage, Image


def stamp_seconds(stamp) -> float:
    return stamp.sec + stamp.nanosec * 1e-9


class Conversions:
    """Conversion namespace."""

    bridge = cv_bridge.CvBridge()

    @classmethod
    def to_image(cls, msg):
        """Decode a ROS image, using RGB order for color images."""
        if isinstance(msg, Image):
            # Color images are expected to be in RGB format
            # Depth images are expected to be in 32FC1 format
            image = cls.bridge.imgmsg_to_cv2(msg, desired_encoding="passthrough")
            if msg.encoding == "16UC1":
                # Convert depth image from 16-bit unsigned int to float32
                image = image.astype(np.float32) / 1000.0
            elif msg.encoding == "32FC1":
                # Ensure depth image is in meters
                image = image.astype(np.float32)
            elif msg.encoding == "bgr8":
                # Convert BGR to RGB
                image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            return image
        elif isinstance(msg, CompressedImage):
            image = cls.bridge.compressed_imgmsg_to_cv2(
                msg, desired_encoding="passthrough"
            )
            # OpenCV decodes color images in BGR order regardless of the format string.
            if image.ndim == 3 and image.shape[2] == 3:
                image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            return image
        else:
            raise ValueError(f"Message type '{type(msg)}' not supported!")

    @classmethod
    def to_sensor_image(cls, img, header=None, encoding="passthrough"):
        """
        Create a sensor image from a tensor/array.

        Args:
            img (np.ndarray): image
        """
        return cls.bridge.cv2_to_imgmsg(img, encoding=encoding, header=header)

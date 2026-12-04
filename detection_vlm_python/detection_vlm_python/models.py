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
"""Set of VLM models for object detection in images."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import List

import numpy as np
import torch
import ultralytics.utils.ops
from spark_config import Config, register_config
from torch.nn import functional as F
from ultralytics.engine.model import Model

from detection_vlm_python import BoundingBox, ReasoningOutput
from detection_vlm_python.openai_client import OpenAIClient, OpenAIClientConfig

_ = torch.cuda.is_available()


class OpenAIVLM:
    """Base class for OpenAI Vision-Language Models."""

    def __init__(self, config) -> None:
        """Initialize OpenAI VLM model with given configuration."""
        self.config = config
        system_prompt_path = Path(config.system_prompt_path)
        if system_prompt_path.exists() and system_prompt_path.is_file():
            with open(system_prompt_path, "r") as f:
                self.config.client_config.system_prompt = f.read()
        self.client = OpenAIClient(self.config.client_config)


class OpenAIDetectionVLM(OpenAIVLM):
    """OpenAI Vision-Language Model for object detection in images."""

    def __init__(self, config) -> None:
        """Initialize OpenAI VLM model with given configuration."""
        super().__init__(config)

    @classmethod
    def construct(cls, **kwargs):
        """Load model from configuration dictionary."""
        config = OpenAIDetectionVLMConfig()
        config.update(kwargs)
        return cls(config)

    def detect(
        self, image: np.ndarray, prompt: str, confidence_threshold: float = None
    ) -> List[BoundingBox]:
        """Detect objects in the image based on the given prompt.

        :param image: Input image as a NumPy array.
        :param prompt: Text prompt specifying what to detect.
        :return: List of BoundingBox instances representing detected objects.
        """
        result, success = self.client.inference(image, prompt)
        if not success:
            return []

        bboxes = [BoundingBox(**box) for box in result]
        return bboxes


class OpenAIReasonVLM(OpenAIVLM):
    """OpenAI Vision-Language Model for reasoning about images."""

    def __init__(self, config) -> None:
        """Initialize OpenAI VLM model with given configuration."""
        super().__init__(config)

    @classmethod
    def construct(cls, **kwargs):
        """Load model from configuration dictionary."""
        config = OpenAIReasonVLMConfig()
        config.update(kwargs)
        return cls(config)

    def reason(self, image: np.ndarray, prompt: str) -> ReasoningOutput:
        """Generate reasoning about the image based on the given prompt.

        :param image: Input image as a NumPy array.
        :param prompt: Text prompt specifying the reasoning task.
        :return: ReasoningOutput instance containing the reasoning results.
        """
        result, success = self.client.inference(image, prompt)
        if not success:
            return ReasoningOutput(
                select=False, probability=0.0, explanation="Reasoning failed."
            )

        return ReasoningOutput(**result)


class YOLOEDetection:
    """YOLOE Detection model."""

    def __init__(self, config) -> None:
        """Initialize YOLOE Detection model with given configuration."""
        from ultralytics import YOLOE

        self.config = config
        self.model = YOLOE(self.config.model)
        if self.config.cuda:
            self.model.to("cuda")
        self.names = self.model.names

    @classmethod
    def construct(cls, **kwargs):
        """Load model from configuration dictionary."""
        config = YOLOEDetectionConfig()
        config.update(kwargs)
        return cls(config)

    def set_classes(self, class_names: List[str]) -> bool:
        if "pf" in self.config.model:
            return False  # PF models do not support setting classes
        self.model.set_classes(class_names, self.model.get_text_pe(class_names))
        self.names = {i: name for i, name in enumerate(class_names)}
        return True

    def detect(
        self, image: np.ndarray, prompt: str, confidence_threshold: float = None
    ) -> List[BoundingBox]:
        """Detect objects in the image based on the given prompt.

        :param image: Input image as a NumPy array.
        :param prompt: Text prompt specifying what to detect (not used in YOLOE).
        :return: List of BoundingBox instances representing detected objects.
        """
        # This path uses a fixed vocabulary and has no visual prompts. The
        # generic Ultralytics entry point retains its predictor across images.
        predict = self.model.predict
        if self.config.reuse_predictor:
            predict = self._predict_with_cached_backend

        results = predict(
            image,
            device="cuda" if self.config.cuda else "cpu",
            conf=confidence_threshold
            if confidence_threshold is not None
            else self.config.confidence_threshold,
            imgsz=self.config.output_size,
            verbose=self.config.verbose,
        )

        result = results[0]
        if not len(result.boxes):
            return []
        boxes = result.boxes.cpu().numpy()
        if result.masks is None:
            masks = [None] * len(boxes)
        else:
            masks = self._scale_masks(result.masks.data, image.shape[:2])
        return [
            BoundingBox(
                x0=int(box[0]),
                y0=int(box[1]),
                x1=int(box[2]),
                y1=int(box[3]),
                details=str(self.model.names[int(label)]),
                confidence=float(confidence),
                mask=mask,
            )
            for box, label, confidence, mask in zip(
                boxes.xyxy, boxes.cls, boxes.conf, masks
            )
        ]

    def _scale_masks(
        self, masks: torch.Tensor, image_size: tuple[int, int]
    ) -> np.ndarray:
        if not self.config.gpu_mask_resize or not masks.is_cuda:
            scaled = ultralytics.utils.ops.scale_image(
                masks.permute(1, 2, 0).cpu().numpy(), image_size
            )
            return scaled.transpose(2, 0, 1) > 0.5

        height, width = image_size
        mask_height, mask_width = masks.shape[-2:]
        if (mask_height, mask_width) == image_size:
            return (masks > 0.5).cpu().numpy()

        # Match Ultralytics' removal of letterbox padding and OpenCV's sampling
        # coordinates. Threshold on CUDA before copying the binary mask to RAM.
        gain = min(mask_height / height, mask_width / width)
        pad_x = (mask_width - width * gain) / 2
        pad_y = (mask_height - height * gain) / 2
        cropped = masks[
            ...,
            int(pad_y) : int(mask_height - pad_y),
            int(pad_x) : int(mask_width - pad_x),
        ]
        binary = np.empty((len(masks), height, width), dtype=bool)
        # Bound the temporary full-resolution floating-point allocation on CUDA.
        for first in range(0, len(masks), 4):
            last = first + 4
            scaled = F.interpolate(
                cropped[first:last, None].float(),
                image_size,
                mode="bilinear",
                align_corners=False,
            )
            binary[first:last] = (scaled[:, 0] > 0.5).cpu().numpy()
        return binary

    def _predict_with_cached_backend(self, image: np.ndarray, **kwargs):
        return Model.predict(self.model, image, **kwargs)


@register_config("detection_vlm_model", name="openai", constructor=OpenAIDetectionVLM)
@dataclass
class OpenAIDetectionVLMConfig(Config):
    """Configuration for OpenAI VLM model."""

    client_config: OpenAIClientConfig = field(default_factory=OpenAIClientConfig)
    system_prompt_path: str = ""

    @classmethod
    def load(cls, filepath):
        """Load config from file."""
        return Config.load(cls, filepath)


@register_config("reason_vlm_model", name="openai", constructor=OpenAIReasonVLM)
@dataclass
class OpenAIReasonVLMConfig(Config):
    """Configuration for OpenAI VLM reasoning model."""

    client_config: OpenAIClientConfig = field(default_factory=OpenAIClientConfig)
    system_prompt_path: str = ""

    @classmethod
    def load(cls, filepath):
        """Load config from file."""
        return Config.load(cls, filepath)


@register_config("detection_vlm_model", name="yoloe", constructor=YOLOEDetection)
@dataclass
class YOLOEDetectionConfig(Config):
    """YOLOE Detection model configuration."""

    model: str = "yoloe-11l-seg-pf.pt"
    confidence_threshold: float = 0.25
    output_size: int = 736
    verbose: bool = False
    cuda: bool = True
    reuse_predictor: bool = False
    gpu_mask_resize: bool = False

    @classmethod
    def load(cls, filepath):
        """Load config from file."""
        return Config.load(cls, filepath)

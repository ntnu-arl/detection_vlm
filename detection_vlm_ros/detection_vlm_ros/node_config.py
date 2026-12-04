"""Shared ROS node configuration loading and sensor calibration settings."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Type, TypeVar

import yaml
from spark_config.config import Config

ConfigType = TypeVar("ConfigType", bound=Config)


def load_node_config(node, config_type: Type[ConfigType]) -> ConfigType:
    overrides_yaml = node.declare_parameter("config", "").value
    config_path = node.declare_parameter("config_path", "").value
    if config_path:
        path = Path(config_path).expanduser().absolute()
        if path.exists():
            config = Config.load(config_type, path)
        else:
            node.get_logger().warn(f"config path '{path}' does not exist!")
            config = config_type()
    else:
        config = config_type()

    overrides = yaml.safe_load(overrides_yaml) if overrides_yaml else {}
    if overrides:
        config.update(overrides)
    return config


@dataclass
class Translation(Config):
    x: float = 0.0
    y: float = 0.0
    z: float = 0.0


@dataclass
class Quaternion(Config):
    x: float = 0.0
    y: float = 0.0
    z: float = 0.0
    w: float = 1.0


@dataclass
class Lidar2BodyTransform(Config):
    translation: Translation = field(default_factory=Translation)
    quaternion: Quaternion = field(default_factory=Quaternion)


@dataclass
class CameraIntrinsics(Config):
    fx: float = None
    fy: float = None
    cx: float = None
    cy: float = None


@dataclass
class DistortionCoeffs(Config):
    k1: float = None
    k2: float = None
    p1: float = None
    p2: float = None

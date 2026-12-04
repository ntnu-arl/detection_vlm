"""CSV runtime log shared by ROS nodes with background image workers."""

import csv
import os
import threading
import time
from pathlib import Path

from detection_vlm_ros.ros_conversions import stamp_seconds


class RuntimeLog:
    def __init__(self, logger, enabled: bool, filename: str, fields):
        self.logger = logger
        self.lock = threading.Lock()
        self.file = self.writer = None
        if not enabled:
            return

        path = Path(os.path.expandvars(filename)).expanduser()
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            needs_header = not path.exists() or path.stat().st_size == 0
            self.file = path.open("a", newline="", buffering=1)
            self.writer = csv.DictWriter(
                self.file,
                fieldnames=(
                    "wall_time_s",
                    "ros_time_s",
                    "module",
                    "duration_ms",
                    *fields,
                ),
            )
            if needs_header:
                self.writer.writeheader()
        except (OSError, csv.Error) as exc:
            self.close()
            logger.error(f"Failed to initialize runtime logger at {path}: {exc}")
        else:
            logger.info(f"Runtime logging enabled: {path}")

    def write(self, module: str, duration_ms: float, header=None, **fields) -> None:
        with self.lock:
            if self.writer is None:
                return
            stamp = header.stamp if header is not None else None
            try:
                self.writer.writerow(
                    {
                        "wall_time_s": f"{time.time():.9f}",
                        "ros_time_s": ""
                        if stamp is None
                        else f"{stamp_seconds(stamp):.9f}",
                        "module": module,
                        "duration_ms": f"{duration_ms:.3f}",
                        **fields,
                    }
                )
            except (OSError, csv.Error, ValueError) as exc:
                self.logger.warn(f"Failed to write runtime log row: {exc}")

    def close(self) -> None:
        with self.lock:
            if self.file is None:
                return
            try:
                self.file.close()
            except OSError as exc:
                self.logger.warn(f"Failed to close runtime log file: {exc}")
            finally:
                self.file = self.writer = None

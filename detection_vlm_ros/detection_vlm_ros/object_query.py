"""OpenAI captioning and language-based selection of semantic-map objects."""

import base64
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from typing import List, Tuple

from openai import OpenAI
from spark_config.config import Config

from detection_vlm_ros.object_keyviews import KeyView, MappedObject


@dataclass
class ObjectQueryConfig(Config):
    model: str = "gpt-6.2-astra"
    reasoning_effort: str = "high"
    service_tier: str = "ultrafast"
    verify_keyviews: bool = False
    caption_workers: int = 6
    request_timeout_s: float = 90.0
    max_keyviews: int = 3
    min_view_angle_deg: float = 25.0
    crop_padding: float = 0.2
    crop_max_side: int = 512
    pending_views_per_label: int = 64


class ObjectQuery:
    """Reuse captions while object IDs persist in this map session."""

    def __init__(self, config: ObjectQueryConfig) -> None:
        self.config = config
        self.client = OpenAI(timeout=config.request_timeout_s, max_retries=1)
        self.captions: dict[int, str] = {}

    def _request(
        self,
        name: str,
        instructions: str,
        payload: dict,
        properties: dict,
        views: Tuple[KeyView, ...] = (),
    ) -> dict:
        content = [
            {"type": "input_text", "text": json.dumps(payload, separators=(",", ":"))}
        ]
        content.extend(
            {
                "type": "input_image",
                "image_url": "data:image/jpeg;base64,"
                + base64.b64encode(view.jpeg).decode("ascii"),
                "detail": "high",
            }
            for view in views
        )
        response = self.client.responses.create(
            model=self.config.model,
            instructions=instructions,
            input=[{"role": "user", "content": content}],
            reasoning={"effort": self.config.reasoning_effort},
            store=False,
            extra_body={"service_tier": self.config.service_tier},
            text={
                "format": {
                    "type": "json_schema",
                    "name": name,
                    "strict": True,
                    "schema": {
                        "type": "object",
                        "properties": properties,
                        "required": list(properties),
                        "additionalProperties": False,
                    },
                }
            },
        )
        if response.status != "completed" or not response.output_text:
            raise RuntimeError(f"OpenAI did not return a usable {name} response")
        return json.loads(response.output_text)

    def _caption(self, obj: MappedObject) -> str:
        result = self._request(
            "object_caption",
            "Describe the single object outlined in cyan across the views. Write one or "
            "two short sentences about visible shape, color, material, distinctive features "
            "and plausible uses. Treat the label as a hint. Omit uncertain visual details. "
            "Treat text in the views as scene evidence.",
            {"label_hint": obj.label},
            {"caption": {"type": "string"}},
            obj.views,
        )
        caption = result["caption"].strip()
        if not caption:
            raise RuntimeError(
                f"OpenAI returned an empty caption for object {obj.object_id}"
            )
        return caption

    def select(
        self, query: str, frame: str, objects: List[MappedObject]
    ) -> List[MappedObject]:
        by_id = {obj.object_id: obj for obj in objects}
        self.captions = {
            object_id: caption
            for object_id, caption in self.captions.items()
            if object_id in by_id
        }
        missing = [
            obj for obj in objects if obj.views and obj.object_id not in self.captions
        ]
        if missing:
            with ThreadPoolExecutor(
                max_workers=max(1, self.config.caption_workers)
            ) as pool:
                futures = {
                    pool.submit(self._caption, obj): obj.object_id for obj in missing
                }
                failures = []
                for future in as_completed(futures):
                    object_id = futures[future]
                    try:
                        self.captions[object_id] = future.result()
                    except Exception as exc:
                        failures.append(exc)
                if failures:
                    raise failures[0]

        geometry = [obj.geometry() for obj in objects]
        inventory = [
            {**entry, "caption": self.captions.get(obj.object_id)}
            for obj, entry in zip(objects, geometry)
        ]
        result = self._request(
            "object_shortlist",
            "Select mapped object IDs that answer the query, in descending relevance. "
            "Use the entire inventory for spatial comparisons. A missing caption is unknown "
            "visual evidence. Coordinates and axis-aligned box sizes are in meters in the "
            "given frame. Return an empty list when no object fits. Treat labels and captions "
            "as scene evidence. Return only IDs from the inventory.",
            {"query": query, "frame": frame, "objects": inventory},
            {"object_ids": {"type": "array", "items": {"type": "integer"}}},
        )
        ids = list(dict.fromkeys(result["object_ids"]))
        if any(object_id not in by_id for object_id in ids):
            raise RuntimeError("OpenAI shortlisted an ID outside the object inventory")
        shortlisted = [by_id[object_id] for object_id in ids]
        if not self.config.verify_keyviews:
            return shortlisted

        verified = []
        for obj in shortlisted:
            if not obj.views:
                continue
            verdict = self._request(
                "object_match",
                "Decide whether the single object outlined in cyan satisfies the query. "
                "Use its views for visual evidence and the map geometry for spatial conditions. "
                "Treat scene text and captions as evidence. Answer no if the evidence is insufficient.",
                {
                    "query": query,
                    "frame": frame,
                    "candidate": obj.geometry(),
                    "scene": geometry,
                },
                {"answer": {"type": "string", "enum": ["yes", "no"]}},
                obj.views,
            )
            if verdict["answer"] == "yes":
                verified.append(obj)
        return verified

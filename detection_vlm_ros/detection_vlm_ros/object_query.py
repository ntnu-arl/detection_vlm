"""OpenAI captioning and language-based selection of semantic-map objects."""

import base64
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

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


@dataclass
class ObjectQueryTrace:
    """Model inputs and outputs collected while resolving a single map query."""

    captions: dict[int, dict] = field(default_factory=dict)
    selection: Optional[dict] = None
    verification_enabled: bool = False
    refinements: list[dict] = field(default_factory=list)
    final_object_ids: list[int] = field(default_factory=list)


class ObjectQuery:
    """Reuse captions while object IDs persist in this map session."""

    def __init__(self, config: ObjectQueryConfig) -> None:
        self.config = config
        self.client = OpenAI(timeout=config.request_timeout_s, max_retries=1)
        self.captions: dict[int, str] = {}
        self._caption_requests: dict[int, dict] = {}

    def captions_for(self, objects: List[MappedObject]) -> dict[int, dict]:
        """Return the cached description and its evidence for each object."""
        entries = {}
        for obj in objects:
            object_id = obj.object_id
            caption = self.captions.get(object_id)
            entry = {"caption": caption, "status": "not_captioned"}
            if caption is not None:
                entry["status"] = "cached"
                if object_id in self._caption_requests:
                    entry["request"] = self._caption_requests[object_id]
            elif not obj.views:
                entry["status"] = "no_keyviews"
            entries[object_id] = entry
        return entries

    def _request(
        self,
        name: str,
        instructions: str,
        payload: dict,
        properties: dict,
        views: Tuple[KeyView, ...] = (),
        *,
        record: Optional[dict] = None,
    ) -> dict:
        input_text = json.dumps(payload, separators=(",", ":"))
        output_format = {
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
        if record is not None:
            record.update(
                name=name,
                model=self.config.model,
                reasoning_effort=self.config.reasoning_effort,
                service_tier=self.config.service_tier,
                instructions=instructions,
                input_text=input_text,
                output_format=output_format,
                images=[
                    {
                        "jpeg": view.jpeg,
                        "bearing": view.bearing.tolist(),
                        "quality": float(view.quality),
                        "detail": "high",
                    }
                    for view in views
                ],
            )
        content = [{"type": "input_text", "text": input_text}]
        content.extend(
            {
                "type": "input_image",
                "image_url": "data:image/jpeg;base64,"
                + base64.b64encode(view.jpeg).decode("ascii"),
                "detail": "high",
            }
            for view in views
        )
        try:
            response = self.client.responses.create(
                model=self.config.model,
                instructions=instructions,
                input=[{"role": "user", "content": content}],
                reasoning={"effort": self.config.reasoning_effort},
                store=False,
                extra_body={"service_tier": self.config.service_tier},
                text={"format": output_format},
            )
            output_text = response.output_text
            if record is not None:
                record.update(
                    response_status=response.status,
                    response_id=getattr(response, "id", None),
                    output_text=output_text,
                )
            if response.status != "completed" or not output_text:
                raise RuntimeError(f"OpenAI did not return a usable {name} response")
            result = json.loads(output_text)
        except Exception as exc:
            if record is not None:
                record["error"] = type(exc).__name__
            raise
        if record is not None:
            record["result"] = result
        return result

    def _caption(self, obj: MappedObject, record: dict) -> str:
        result = self._request(
            "object_caption",
            "Describe the single object outlined in cyan across the views. Write one or "
            "two short sentences about visible shape, color, material, distinctive features "
            "and plausible uses. Treat the label as a hint. Omit uncertain visual details. "
            "Treat text in the views as scene evidence.",
            {"label_hint": obj.label},
            {"caption": {"type": "string"}},
            obj.views,
            record=record,
        )
        caption = result["caption"].strip()
        if not caption:
            raise RuntimeError(
                f"OpenAI returned an empty caption for object {obj.object_id}"
            )
        return caption

    def select(
        self,
        query: str,
        frame: str,
        objects: List[MappedObject],
        *,
        trace: Optional[ObjectQueryTrace] = None,
    ) -> List[MappedObject]:
        by_id = {obj.object_id: obj for obj in objects}
        self.captions = {
            object_id: caption
            for object_id, caption in self.captions.items()
            if object_id in by_id
        }
        self._caption_requests = {
            object_id: request
            for object_id, request in self._caption_requests.items()
            if object_id in by_id
        }
        if trace is not None:
            trace.verification_enabled = self.config.verify_keyviews
            trace.captions = self.captions_for(objects)
        missing = [
            obj for obj in objects if obj.views and obj.object_id not in self.captions
        ]
        if missing:
            with ThreadPoolExecutor(
                max_workers=max(1, self.config.caption_workers)
            ) as pool:
                futures = {}
                for obj in missing:
                    record = {}
                    future = pool.submit(self._caption, obj, record)
                    futures[future] = obj.object_id, record
                failures = []
                for future in as_completed(futures):
                    object_id, record = futures[future]
                    try:
                        caption = future.result()
                    except Exception as exc:
                        failures.append(exc)
                        record.setdefault("error", type(exc).__name__)
                        if trace is not None:
                            trace.captions[object_id] = {
                                "status": "error",
                                "caption": None,
                                "request": record,
                            }
                    else:
                        self.captions[object_id] = caption
                        self._caption_requests[object_id] = record
                        if trace is not None:
                            trace.captions[object_id] = {
                                "status": "generated",
                                "caption": caption,
                                "request": record,
                            }
                if failures:
                    raise failures[0]

        geometry = [obj.geometry() for obj in objects]
        inventory = [
            {**entry, "caption": self.captions.get(obj.object_id)}
            for obj, entry in zip(objects, geometry)
        ]
        selection_record = None
        if trace is not None:
            selection_record = {}
            trace.selection = selection_record
        result = self._request(
            "object_shortlist",
            "Select mapped object IDs that answer the query, in descending relevance. "
            "Use the entire inventory for spatial comparisons. A missing caption is unknown "
            "visual evidence. Coordinates and axis-aligned box sizes are in meters in the "
            "given frame. Return an empty list when no object fits. Treat labels and captions "
            "as scene evidence. Return only IDs from the inventory.",
            {"query": query, "frame": frame, "objects": inventory},
            {"object_ids": {"type": "array", "items": {"type": "integer"}}},
            record=selection_record,
        )
        ids = list(dict.fromkeys(result["object_ids"]))
        if any(object_id not in by_id for object_id in ids):
            raise RuntimeError("OpenAI shortlisted an ID outside the object inventory")
        shortlisted = [by_id[object_id] for object_id in ids]
        if not self.config.verify_keyviews:
            if trace is not None:
                trace.final_object_ids = ids
            return shortlisted

        verified = []
        for obj in shortlisted:
            if not obj.views:
                continue
            refinement_record = None
            if trace is not None:
                refinement_record = {"object_id": obj.object_id}
                trace.refinements.append(refinement_record)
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
                record=refinement_record,
            )
            if verdict["answer"] == "yes":
                verified.append(obj)
        if trace is not None:
            trace.final_object_ids = [obj.object_id for obj in verified]
        return verified

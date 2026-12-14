"""Save portable semantic map snapshots with native voxel and image data."""

import json
from datetime import datetime, timezone
from html import escape
from pathlib import Path
from shutil import rmtree
from tempfile import TemporaryDirectory
from threading import Lock
from uuid import uuid4

import numpy as np


PLY_FIELDS = (
    ("x", "float", "<f4"),
    ("y", "float", "<f4"),
    ("z", "float", "<f4"),
    ("red", "uchar", "u1"),
    ("green", "uchar", "u1"),
    ("blue", "uchar", "u1"),
    ("label_id", "int", "<i4"),
    ("confidence", "float", "<f4"),
)
PLY_DTYPE = np.dtype([(name, dtype) for name, _, dtype in PLY_FIELDS])
LATEST_FILES = (
    "semantic_map.ply", "objects.json", "keyviews", "captions.json", "map.html"
)
_EXPORT_LOCK = Lock()


def _write_cloud(path, points, confidences, label_ids):
    header = [
        "ply",
        "format binary_little_endian 1.0",
        f"element vertex {len(points)}",
        *(f"property {kind} {name}" for name, kind, _ in PLY_FIELDS),
        "end_header",
        "",
    ]
    chunk_size = 65536
    with path.open("wb") as cloud:
        cloud.write("\n".join(header).encode("ascii"))
        for start in range(0, len(points), chunk_size):
            batch = slice(start, start + chunk_size)
            xyzrgb = points[batch]
            vertices = np.empty(len(xyzrgb), dtype=PLY_DTYPE)
            vertices["x"], vertices["y"], vertices["z"] = xyzrgb[:, :3].T
            rgb = xyzrgb[:, 3].view(np.uint32)
            vertices["red"] = (rgb >> 16) & 255
            vertices["green"] = (rgb >> 8) & 255
            vertices["blue"] = rgb & 255
            vertices["label_id"] = label_ids[batch]
            vertices["confidence"] = confidences[batch]
            cloud.write(vertices.tobytes())


def _write_keyviews(directory, obj, image_refs):
    object_dir = Path("keyviews") / str(obj.object_id)
    (directory / object_dir).mkdir(parents=True)
    views = []
    for index, view in enumerate(obj.views, start=1):
        image = object_dir / f"{index:02d}.jpg"
        (directory / image).write_bytes(view.jpeg)
        image_refs.setdefault(view.jpeg, image.as_posix())
        views.append({
            "image": image.as_posix(),
            "bearing": view.bearing.tolist(),
            "quality": float(view.quality),
        })
    return views


def _write_json(path, data):
    with path.open("w", encoding="utf-8") as output:
        json.dump(data, output, indent=2, ensure_ascii=False, allow_nan=False)
        output.write("\n")


def _write_page(path, title, body):
    path.write_text(
        f"""<!doctype html>
<html lang="en"><head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>{escape(title)}</title>
<style>
:root {{ color-scheme: light dark; }}
body {{ font: 16px/1.5 system-ui, sans-serif; max-width: 70rem; margin: 2rem auto; padding: 0 1rem; }}
a {{ color: LinkText; }}
article {{ border-top: 1px solid GrayText; padding: .6rem 0 1rem; }}
details {{ margin: .75rem 0; }}
summary {{ cursor: pointer; }}
pre {{ border-inline-start: 2px solid GrayText; padding-left: .75rem; white-space: pre-wrap; overflow-wrap: anywhere; }}
.gallery {{ display: flex; flex-wrap: wrap; gap: .5rem; }}
.gallery img {{ display: block; max-width: min(18rem, 80vw); height: auto; max-height: 14rem; object-fit: contain; }}
</style>
</head><body><main><h1>{escape(title)}</h1>{body}</main></body></html>
""",
        encoding="utf-8",
    )


def _gallery(views):
    images = []
    for index, view in enumerate(views, 1):
        image = escape(view["image"], quote=True)
        images.append(
            f'<a href="{image}"><img src="{image}" alt="View {index}" loading="lazy"></a>'
        )
    return '<div class="gallery">' + "".join(images) + "</div>"


def _write_map_page(folder, manifest):
    objects = []
    for record in manifest["objects"]:
        object_id = record["id"]
        centroid = ", ".join(f"{value:.2f}" for value in record["centroid"])
        caption = escape(record["caption"] or "Caption unavailable")
        objects.append(
            f'<article id="object-{object_id}"><h3>#{object_id} {escape(record["label"])}</h3>'
            f'<p>Centroid ({centroid}) m · Confidence {record["confidence"]:.2f}</p>'
            f'<p>{caption}</p>{_gallery(record["keyviews"])}</article>'
        )
    _write_page(
        folder / "map.html",
        "Semantic map",
        '<p><a href="semantic_map.ply">Point cloud (PLY)</a> · '
        '<a href="objects.json">Object catalog (JSON)</a> · '
        '<a href="captions.json">Captions (JSON)</a></p>'
        f'<p>{manifest["point_count"]:,} points in {escape(manifest["frame_id"])}.</p>'
        f'<h2>Objects ({len(objects)})</h2>{"".join(objects)}',
    )


def _write_evidence(directory, value, image_refs):
    """Replace model-request image bytes with links to the actual JPEGs sent."""
    if isinstance(value, list):
        return [_write_evidence(directory, item, image_refs) for item in value]
    if isinstance(value, dict):
        archived = {}
        for key, item in value.items():
            if key != "jpeg":
                archived[key] = _write_evidence(directory, item, image_refs)
                continue
            if item not in image_refs:
                image = f"evidence/{len(image_refs) + 1:04d}.jpg"
                path = directory / image
                path.parent.mkdir(exist_ok=True)
                path.write_bytes(item)
                image_refs[item] = image
            archived["image"] = image_refs[item]
        return archived
    return value


def _details(title, content):
    return f"<details><summary>{title}</summary><pre>{escape(content)}</pre></details>"


def _request_html(record):
    if not record:
        return ""
    result = record.get("result")
    if result is not None:
        result = json.dumps(result, ensure_ascii=False, indent=2)
    else:
        result = record.get("error") or record.get("output_text") or "No usable response"
    request_status = [record.get(key) for key in ("model", "response_status", "error")]
    status = " · ".join(escape(value) for value in request_status if value)
    return (
        f'<p>{status}</p>'
        + _details("System instructions", record.get("instructions", ""))
        + _details("User input", record.get("input_text", ""))
        + _details("Result", result)
        + _gallery(record.get("images", []))
    )


def _write_query_page(folder, trace):
    selected = ", ".join(
        f'<a href="map.html#object-{object_id}">#{object_id}</a>'
        for object_id in trace.get("final_object_ids", [])
    )
    captions = []
    for object_id, record in trace.get("captions", {}).items():
        headline = f'<a href="map.html#object-{object_id}">Object #{object_id}</a>'
        caption = escape(record.get("caption") or "Caption unavailable")
        status = escape(record.get("status", ""))
        captions.append(
            f'<article><h3>{headline}</h3><p>{caption} <small>{status}</small></p>'
            f'{_request_html(record.get("request"))}</article>'
        )
    refinements = []
    for record in trace.get("refinements", []):
        object_id = record["object_id"]
        request = record.get("request", record)
        refinements.append(
            f'<article><h3><a href="map.html#object-{object_id}">Object #{object_id}</a></h3>'
            f'{_request_html(request)}</article>'
        )
    error = trace.get("error")
    selection = _request_html(trace.get("selection")) or '<p>No selection request.</p>'
    refinement = "".join(refinements)
    if not refinement:
        refinement = (
            '<p>No refinement requests.</p>' if trace.get("verification_enabled")
            else '<p>Keyview verification was disabled.</p>'
        )
    _write_page(
        folder / "index.html", "Semantic map query",
        '<p><a href="map.html">Map snapshot and object gallery</a> · '
        '<a href="query.json">Query record (JSON)</a></p>'
        f'<p>{escape(trace.get("query", ""))}</p>'
        f'<p>Final selection · {selected or "No objects"}</p>'
        + (f'<p>{escape(error)}</p>' if error else "")
        + '<h2>LLM selection</h2>' + selection
        + '<h2>VLM refinement</h2>' + refinement
        + '<h2>Object captions</h2>' + ("".join(captions) or '<p>No caption records.</p>'),
    )


def _write_snapshot(folder, header, voxel_size, labels, cloud, objects, captions, query_trace):
    _write_cloud(folder / "semantic_map.ply", *cloud)
    (folder / "keyviews").mkdir()
    object_records, image_refs = [], {}
    for obj in objects:
        record = obj.geometry()
        record["confidence"] = float(obj.cluster.confidence)
        record["caption"] = captions.get(obj.object_id)
        record["keyviews"] = _write_keyviews(folder, obj, image_refs)
        object_records.append(record)
    manifest = {
        "schema_version": 1,
        "frame_id": header.frame_id,
        "stamp": {"sec": header.stamp.sec, "nanosec": header.stamp.nanosec},
        "voxel_size_m": voxel_size,
        "pointcloud": "semantic_map.ply",
        "point_count": len(cloud[0]),
        "labels": list(labels),
        "objects": object_records,
    }
    _write_json(folder / "objects.json", manifest)
    _write_json(folder / "captions.json", [
        {key: record[key] for key in ("id", "label", "caption")}
        for record in object_records
    ])
    _write_map_page(folder, manifest)
    if query_trace is not None:
        trace = _write_evidence(folder, query_trace, image_refs)
        _write_json(folder / "query.json", trace)
        _write_query_page(folder, trace)


def _archive_id():
    utc = datetime.now(timezone.utc)
    return f"{utc.strftime('%Y%m%dT%H%M%S%fZ')}-{uuid4().hex[:8]}"


def _write_session_index(path, session, new_query):
    links = []
    prior = [snapshot.relative_to(session) for snapshot in (session / "queries").iterdir()]
    if new_query is not None:
        prior.append(new_query)
    for query_dir in sorted(prior, reverse=True):
        folder = path.parent / "snapshot" if query_dir == new_query else session / query_dir
        title = "Object query"
        try:
            metadata = json.loads((folder / "query.json").read_text(encoding="utf-8"))
            title = metadata.get("query") or title
        except (OSError, ValueError):
            # An older report can be moved independently of the current export.
            pass
        links.append(
            f'<li><a href="{query_dir.as_posix()}/index.html">{escape(title)}</a>'
            f' · {query_dir.name}</li>'
        )
    history = '<ul>' + "".join(links) + '</ul>' if links else '<p>No archived queries.</p>'
    _write_page(
        path, "Semantic map session", '<p><a href="map.html">Latest map and object gallery</a></p>'
        '<h2>Query history</h2>' + history,
    )


def _update_session(session, header, voxel_size, labels, cloud, objects, captions, query_trace):
    snapshot_id = _archive_id()
    new_snapshot = Path("snapshots" if query_trace is None else "queries") / snapshot_id
    latest = session / "latest"
    previous = latest.readlink() if latest.is_symlink() else None
    update_index = query_trace is not None or not (session / "index.html").exists()
    with TemporaryDirectory(prefix=".export-", dir=session) as temporary:
        staging = Path(temporary)
        folder = staging / "snapshot"
        folder.mkdir()
        _write_snapshot(folder, header, voxel_size, labels, cloud, objects, captions, query_trace)
        if update_index:
            _write_session_index(
                staging / "index.html", session, new_snapshot if query_trace is not None else None
            )
        # Publish only after all map, image, and report files have been written.
        folder.rename(session / new_snapshot)
        (staging / "latest").symlink_to(new_snapshot, target_is_directory=True)
        (staging / "latest").replace(latest)
        if update_index:
            (staging / "index.html").replace(session / "index.html")
    if previous is not None and previous.parent == Path("snapshots"):
        rmtree(session / previous, ignore_errors=True)


def save_semantic_map(
    destination, header, voxel_size, labels, cloud, objects, *,
    captions=None, session=None, query_trace=None,
):
    """Archive a query or refresh a snapshot and return the stable session folder."""
    captions = captions or {}
    with _EXPORT_LOCK:
        if session is not None:
            session = Path(session)
            _update_session(session, header, voxel_size, labels, cloud, objects, captions, query_trace)
            return session

        destination = Path(destination).expanduser().resolve()
        destination.mkdir(parents=True, exist_ok=True)
        output = destination / f"semantic-map-{_archive_id()}"
        with TemporaryDirectory(prefix=".semantic-map-", dir=destination) as temporary:
            folder = Path(temporary) / output.name
            folder.mkdir()
            (folder / "queries").mkdir()
            (folder / "snapshots").mkdir()
            for filename in LATEST_FILES:
                (folder / filename).symlink_to(
                    Path("latest") / filename, target_is_directory=filename == "keyviews"
                )
            _update_session(folder, header, voxel_size, labels, cloud, objects, captions, query_trace)
            folder.rename(output)
        return output

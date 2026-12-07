"""Aggregate dataset statistics from core records and SfM headers.

Snippet records are processed in parallel and summarized on standard output.

Usage:
    python scripts/dataset_stats.py
"""

from __future__ import annotations

import argparse
import json
import math
import struct
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

# ----- Configuration -------------------------------------------------------------
RELEASE_ROOT = Path(__file__).resolve().parents[1]
SNIPPET_LIST = RELEASE_ROOT / "snippets.txt"
N_WORKERS = 16
SFM_HEADERS = True   # read num_reg_images / num_points3D from .bin headers
# ---------------------------------------------------------------------------


def _polyline_len_2d(pts) -> float:
    if len(pts) < 2:
        return 0.0
    total = 0.0
    px, py = pts[0][0], pts[0][1]
    for x, y in pts[1:]:
        dx, dy = x - px, y - py
        total += math.hypot(dx, dy)
        px, py = x, y
    return total


def _colmap_header_count(path: Path) -> int:
    """First 8 bytes of a COLMAP .bin file is num_entries (uint64 LE)."""
    with open(path, "rb") as f:
        return struct.unpack("<Q", f.read(8))[0]


def _city_from_name(name: str) -> str:
    # boston_<hex>_..., los_angeles_<hex>_..., pittsburgh_<hex>_...
    parts = name.split("_")
    # The nuplan log id is 32 hex chars; everything before it is the city.
    for i, p in enumerate(parts):
        if len(p) == 32 and all(c in "0123456789abcdef" for c in p):
            return "_".join(parts[:i])
    return parts[0]


def _log_id_from_name(name: str) -> str | None:
    parts = name.split("_")
    for p in parts:
        if len(p) == 32 and all(c in "0123456789abcdef" for c in p):
            return p
    return None


def stats_for_snippet(name: str) -> dict:
    s = {"name": name}
    core = RELEASE_ROOT / "core" / name

    with open(core / "manifest.json") as f:
        m = json.load(f)
    s["n_frames"] = m["n_frames"]
    s["duration_s"] = m["duration_s"]
    s["fps"] = m["source_fps"]
    s["W"] = m["image"]["width"]
    s["H"] = m["image"]["height"]
    s["lat0"] = m["projection_origin"]["lat"]
    s["lon0"] = m["projection_origin"]["lon"]
    s["city"] = _city_from_name(name)
    s["log_id"] = _log_id_from_name(name)

    # tracks.json: per-instance metadata
    with open(core / "tracks.json") as f:
        tr = json.load(f)
    cat_counts = Counter()
    kind_counts = Counter()
    track_lens = []
    for inst in tr["instances"].values():
        cat_counts[inst["category"]] += 1
        kind_counts[inst["kind"]] += 1
        track_lens.append(int(inst["last_frame"]) - int(inst["first_frame"]) + 1)
    s["track_categories"] = dict(cat_counts)
    s["track_kinds"] = dict(kind_counts)
    s["track_lens_sum"] = sum(track_lens)
    s["track_lens_n"] = len(track_lens)

    # frames.json: per-frame annotations -> total box count
    with open(core / "frames.json") as f:
        fr = json.load(f)
    box_count = 0
    box_count_by_kind = Counter()
    box_count_by_cat = Counter()
    iid_to_meta = {int(k): v for k, v in tr["instances"].items()}
    for fi in fr["frames"]:
        for ann in fi["annotations"]:
            iid = int(ann["instance_id"])
            inst = iid_to_meta.get(iid)
            if inst is None:
                continue
            box_count += 1
            box_count_by_kind[inst["kind"]] += 1
            box_count_by_cat[inst["category"]] += 1
    s["boxes_total"] = box_count
    s["boxes_by_kind"] = dict(box_count_by_kind)
    s["boxes_by_cat"] = dict(box_count_by_cat)

    # ego trajectory length (in ENU metres)
    with open(core / "ego_trajectory.json") as f:
        eg = json.load(f)
    pts = [fi["position_enu"][:2] for fi in eg["frames"]]
    s["ego_len_m"] = _polyline_len_2d(pts)

    # lanes
    with open(core / "lanes.json") as f:
        ln = json.load(f)
    s["n_lanes"] = len(ln["lanes"])
    lane_len = 0.0
    for lane in ln["lanes"]:
        lane_len += _polyline_len_2d(lane["centerline_enu"])
    s["lane_len_m"] = lane_len

    # buildings
    with open(core / "buildings.json") as f:
        bd = json.load(f)
    s["n_buildings"] = len(bd["buildings"])

    # SfM headers
    if SFM_HEADERS:
        sfm_dir = RELEASE_ROOT / "sfm" / name
        try:
            s["sfm_n_images"] = _colmap_header_count(sfm_dir / "images.bin")
        except FileNotFoundError:
            s["sfm_n_images"] = None
        try:
            s["sfm_n_points"] = _colmap_header_count(sfm_dir / "points3D.bin")
        except FileNotFoundError:
            s["sfm_n_points"] = None

    return s


def _safe(name: str):
    try:
        return stats_for_snippet(name)
    except Exception as e:
        return {"name": name, "_error": f"{type(e).__name__}: {e}"}


def _load_snippets(filter_yaml: Path | None) -> list[str]:
    if filter_yaml is None:
        return [s.strip() for s in SNIPPET_LIST.read_text().splitlines() if s.strip()]
    import yaml
    cfg = yaml.safe_load(filter_yaml.read_text())
    return [str(t) for t in cfg["scenario_tokens"]]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--filter", type=Path, default=None, metavar="YAML",
                    help="Scenario-filter YAML; use only its scenario_tokens "
                         "instead of snippets.txt.")
    args = ap.parse_args()

    snippets = _load_snippets(args.filter)
    n = len(snippets)
    src = args.filter if args.filter is not None else SNIPPET_LIST
    print(f"# Aggregating stats over {n} snippets from {src} with {N_WORKERS} workers…")

    rows: list[dict] = []
    errors: list[dict] = []
    with ProcessPoolExecutor(max_workers=N_WORKERS) as ex:
        futs = {ex.submit(_safe, s): s for s in snippets}
        done = 0
        for fut in as_completed(futs):
            r = fut.result()
            done += 1
            if "_error" in r:
                errors.append(r)
            else:
                rows.append(r)
            if done % 200 == 0 or done == n:
                print(f"  {done}/{n}")

    if errors:
        print(f"\n# {len(errors)} snippets errored (showing first 5):")
        for e in errors[:5]:
            print(f"  {e['name']}: {e['_error']}")

    # ----- Headline counts -------------------------------------------------
    n_snip = len(rows)
    total_frames = sum(r["n_frames"] for r in rows)
    total_dur = sum(r["duration_s"] for r in rows)
    fps_set = set(r["fps"] for r in rows)
    res_set = set((r["W"], r["H"]) for r in rows)
    cities = Counter(r["city"] for r in rows)
    log_ids = set(r["log_id"] for r in rows if r["log_id"])

    # ----- 3D box / track counts ------------------------------------------
    tracks_total = sum(r["track_lens_n"] for r in rows)
    track_lens_total = sum(r["track_lens_sum"] for r in rows)
    track_kinds = Counter()
    track_cats = Counter()
    boxes_total = 0
    boxes_by_kind = Counter()
    boxes_by_cat = Counter()
    for r in rows:
        for k, v in r["track_kinds"].items():
            track_kinds[k] += v
        for k, v in r["track_categories"].items():
            track_cats[k] += v
        for k, v in r["boxes_by_kind"].items():
            boxes_by_kind[k] += v
        for k, v in r["boxes_by_cat"].items():
            boxes_by_cat[k] += v
        boxes_total += r["boxes_total"]
    mean_track_len_frames = track_lens_total / tracks_total if tracks_total else 0.0
    mean_track_len_s = mean_track_len_frames / next(iter(fps_set)) if fps_set else 0.0

    # ----- Geographic coverage --------------------------------------------
    total_ego_km = sum(r["ego_len_m"] for r in rows) / 1000.0
    lats = [r["lat0"] for r in rows]
    lons = [r["lon0"] for r in rows]

    # ----- Map / scene context --------------------------------------------
    total_lane_km = sum(r["lane_len_m"] for r in rows) / 1000.0
    total_lanes = sum(r["n_lanes"] for r in rows)
    total_buildings = sum(r["n_buildings"] for r in rows)
    total_sfm_imgs = sum((r.get("sfm_n_images") or 0) for r in rows)
    total_sfm_pts = sum((r.get("sfm_n_points") or 0) for r in rows)

    # ----- Print ----------------------------------------------------------
    line = "=" * 72
    print()
    print(line)
    print("ROADWork4D — paper stats")
    print(f"source: {src}")
    print(line)

    print("\n[1] Headline counts")
    print(f"  snippets ............ {n_snip}")
    print(f"  frames (total) ...... {total_frames:,}  "
          f"({total_dur/3600:.2f} h at {sorted(fps_set)} Hz)")
    print(f"  duration ............ {total_dur/60:.1f} min  ({total_dur/3600:.2f} h)")
    print(f"  image resolution .... {sorted(res_set)}")
    print(f"  cities .............. {len(cities)}  "
          + ", ".join(f"{c}={n}" for c, n in cities.most_common()))
    print(f"  unique nuplan logs .. {len(log_ids)}")

    print("\n[2] 3D box / track counts")
    print(f"  tracks (instances) .. {tracks_total:,}")
    print(f"     dynamic .......... {track_kinds.get('dynamic',0):,}")
    print(f"     static ........... {track_kinds.get('static',0):,}")
    print(f"  total 3D boxes ...... {boxes_total:,}")
    print(f"     dynamic .......... {boxes_by_kind.get('dynamic',0):,}")
    print(f"     static ........... {boxes_by_kind.get('static',0):,}")
    print(f"  mean track length ... {mean_track_len_frames:.1f} frames "
          f"({mean_track_len_s:.2f} s)")
    print("  by category (track count / box count):")
    cats = sorted(track_cats, key=lambda c: -track_cats[c])
    for c in cats:
        print(f"     {c:<48} {track_cats[c]:>7,}  /  {boxes_by_cat.get(c,0):>9,}")

    print("\n[3] Geographic coverage")
    print(f"  unique nuplan logs .. {len(log_ids)}")
    print(f"  cities .............. {len(cities)}  "
          + ", ".join(f"{c}={n}" for c, n in cities.most_common()))
    print(f"  ego-path length ..... {total_ego_km:,.1f} km  (sum over snippets)")
    if lats:
        print(f"  lat range ........... [{min(lats):.4f}, {max(lats):.4f}]")
        print(f"  lon range ........... [{min(lons):.4f}, {max(lons):.4f}]")

    print("\n[4] Map / scene context")
    print(f"  lane centerlines .... {total_lanes:,} polylines, "
          f"{total_lane_km:,.1f} km total")
    print(f"  buildings (Overture)  {total_buildings:,}")
    if SFM_HEADERS:
        print(f"  SfM registered imgs   {total_sfm_imgs:,}")
        print(f"  SfM 3D points ....... {total_sfm_pts:,}")

    print(line)


if __name__ == "__main__":
    main()

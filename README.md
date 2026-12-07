[![ROADWork4D Dataset](assets/roadwork4d-banner.gif)](https://www.cs.cmu.edu/~dash2sim/)

---

<div align="center">

# ROADWork4D Dataset

[![Code License: MIT](https://img.shields.io/badge/Code-MIT-blue.svg)](LICENSE)
[![Data License: ODC-By 1.0](https://img.shields.io/badge/Data-ODC--By%201.0-green.svg)](https://opendatacommons.org/licenses/by/1-0/)
[![🤗 HuggingFace](https://img.shields.io/badge/%F0%9F%A4%97%20HuggingFace-Dataset-yellow)](https://huggingface.co/datasets/anuragxel/roadwork4d-dataset)
[![arXiv](https://img.shields.io/badge/arXiv-2606.07366-b31b1b.svg)](https://arxiv.org/abs/2606.07366)
[![Project page](https://img.shields.io/badge/Project-Page-green)](https://www.cs.cmu.edu/~dash2sim/)
![Visitors](https://visitor-badge.laobi.icu/badge?page_id=ROADWork4DDataset.visitors&left_color=green&right_color=red)

</div>

Dataset and Python tools for [**Dash2Sim: Driving Simulation from in-the-wild
Dashcam Videos in Work Zones**](https://arxiv.org/abs/2606.07366).

ROADWork4D is the 4D extension of the
[ROADWork dataset](https://github.com/anuragxel/roadwork-dataset) (Ghosh
et al., ICCV 2025). Dash2Sim uses street imagery to anchor monocular dashcam
reconstructions, recovering metric, geo-referenced 4D driving logs.
Where the 2D release ships scene images, instance/semantic segmentations, pathways,
and raw video, ROADWork4D adds the 3D reconstructions, per-frame metric depth,
ECEF camera poses, 3D object tracks, lane centerlines, and OSM/Overture map context
for end-to-end planning, privileged closed-loop planning, novel-view synthesis,
and camera-controlled generative synthesis. This repository provides the dataset
reader, scenario filters, and visualization utilities.

**Links:** [Paper](https://arxiv.org/abs/2606.07366) ·
[Project page](https://www.cs.cmu.edu/~dash2sim/) ·
[Dataset](https://huggingface.co/datasets/anuragxel/roadwork4d-dataset)

## At a glance

- **4,244 recovered scenes** across **17 US cities**, with **724.5 km** of
  recovered ego trajectory and 633,404 annotated frames.
- **5 Hz** scene rate (frames, depth, tracks); 10 Hz upsampled ego
  trajectory; 30 Hz raw video.
- 142,863 object tracks spanning 2,738,496 per-frame 3D boxes for
  **11 categories** containing both dynamic and long-tailed static objects.
- 276.3 million 3D SfM points for advancing 4D autonomous driving research.

## Contents

- [Layout](#layout)
- [Setup](#setup)
- [Reading a snippet](#reading-a-snippet)
- [Conventions: please read these](#conventions-please-read-these)
- [Visualizing a snippet](#visualizing-a-snippet)
- [Scenario subsets](#scenario-subsets)
- [Extras](#extras)
- [Citation](#citation)
- [License](#license)

## Layout

```
roadwork4d-dataset/
  conventions.py           single source of conventions
  reader.py                Snippet API — load any package lazily
  scripts/                 command-line utilities
    extract_images.py      ffmpeg -> per-frame JPEGs
    extract_images_undistorted.py  undistorted + valid-cropped PINHOLE frames
    dataset_stats.py        aggregate dataset statistics
    visualize_2d_tracks.py  masks + boxes on dashcam video
    visualize_3d_objects.py BEV / ego-view / side-by-side video
    visualize_4d_cloud.py   Rerun cockpit + 4D point cloud
    visualize_depth.py      depth re-projection + BEV video
    visualize_sfm.py        SfM cloud projected onto frames
    visualize_static_dynamic.py  static/dynamic object overlays
  environment.yml          conda environment
  requirements.txt         pip dependencies
  pyproject.toml           package metadata and optional dependencies
  snippets.txt             full release index
  viz/                     shared rendering helpers
  output/                  visualizer outputs land here (created on demand)
  scenario_filters/        snippet subsets used in the paper's experiments

  core/<snippet>/          manifest, frames, tracks, ego_trajectory,
                           lanes, buildings  (required)
  video/<snippet>.mp4      Raw 30 fps dashcam videos
  depth/<snippet>/depth.h5 metric depth + uncertainty + continuity mask
  sfm/<snippet>/*.bin      COLMAP-style cameras / images / points3D
  tracking_2d/<snippet>.json  COCO-style video_coco 2D tracks (boxes + RLE)
  gps_groundplane/<snippet>/  Estimated GPS + ground plane (raw source files;
                           the reader surfaces these via manifest.json and
                           ego_trajectory.json)
  osm/<snippet>.pkl        OSMnx road graph (MultiDiGraph, EPSG:4326)
  images/<snippet>/*.jpg   Per-frame JPEGs (optional, derived; populated
                           by `scripts/extract_images.py --all`)
```

Data is independently mountable. The reader will tell you which one
to fetch if a method needs a file that's missing.

## Setup

Run the following commands from a source checkout:

```bash
git clone https://github.com/anuragxel/roadwork4d-dataset.git
cd roadwork4d-dataset

# Choose one installation method:
python -m pip install -r requirements.txt

# Or conda (also installs ffmpeg):
conda env create -f environment.yml
conda activate roadwork4d
```

For the pip installation, install `ffmpeg` separately through your system
package manager (for example, `sudo apt install ffmpeg` on Ubuntu).
Image extraction and video rendering require it.

For a minimal reader installation, use `python -m pip install -e .` instead.
Optional dependencies can be selected with extras such as `.[depth]`,
`.[image]`, or `.[viz]`; `.[all]` installs all supported reader and rendering
dependencies. The commands below assume you remain in the checkout root.

Install the [Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/en/guides/cli)
and download data into this same directory:

```bash
python -m pip install --upgrade huggingface_hub

# All supported data packages; may require hundreds of GB.
hf download anuragxel/roadwork4d-dataset --repo-type dataset \
    --include "core/*" "video/*" "depth/*" "sfm/*" "tracking_2d/*" "gps_groundplane/*" "osm/*" \
    --local-dir .

# Or download only core and 2D annotations (for closed-loop simulation):
hf download anuragxel/roadwork4d-dataset --repo-type dataset \
    --include "core/*" "tracking_2d/*" --local-dir .
```

This places `core/`, `video/`, and other selected packages alongside
`reader.py`. The include filters download data without replacing the checkout's
code or README. `Snippet.load(".", ...)` uses this directory as the data root;
you can pass a different data directory to the reader if needed. The command-line
scripts expect data under the checkout root.

Pixel data is *not* shipped pre-extracted as `video/` already provides the
frames at full quality, and `scripts/extract_images.py` decodes them on demand:

```bash
# One snippet, to the system tmp:
python scripts/extract_images.py --snippet <snippet>

# Every snippet in snippets.txt, to <release_root>/images/<snippet>/
# (persistent; reader.image() will pick it up automatically):
python scripts/extract_images.py --all --skip_existing
```

## Reading a snippet

```python
from reader import Snippet

s = Snippet.load(".", "boston_042e1caf93114d3286c11ba14ddaa759_000000_07800_snippet")

s.fps                  # 5
s.K                    # (3, 3) PINHOLE intrinsics
s.image_size           # (1920, 1080)
s.projection_origin    # (lat0, lon0) for local ENU
s.ground_plane_ecef    # canonical and normalized

f = s.frame(10)
f.pose_ecef            # (4, 4) camera-in-ECEF, RDF
f.pose_enu_vehicle     # (4, 4) vehicle-in-ENU, ROS

s.city                 # 'Boston' (also s.video_id / s.segment / s.offset)

s.tracks(kind="static")          # per-instance metadata
s.boxes_at(10, kind="dynamic")   # per-frame 3D boxes
s.ego_trajectory()               # 10 Hz ENU planner trajectory
s.ego_state_at(t)                # ego state interpolated at scene-time t
s.future_xy(10, horizon_s=4.0)   # dense future ego path after frame 10;
                                 # frame="ego" for x-fwd/y-left model targets
s.past_xy(10, history_s=2.0)     # history mirror (t_rel < 0)
s.future_poses(10)               # (N, 3) [x, y, heading] waypoints
s.lanes()                        # list of (Ni, 2) ENU centerlines
s.buildings()                    # list of (footprint_enu, height)

# Heavy artifacts (optional packages)
s.depth(10)                      # (H, W) float32 metres
s.image(10)                      # BGR; reads images/<snippet>/ if present,
                                 # else the tmp dir from scripts/extract_images.py
s.tracking_2d()                  # video_coco style dict
s.sfm_points3D()                 # sparse SfM cloud: {"xyz" (N,3) ECEF, "rgb", ...}
s.sfm_images()                   # COLMAP views: qvec/tvec world->cam (ECEF)
s.sfm_cameras()                  # COLMAP camera models
s.osm()                          # OSMnx road graph, WGS84 (needs networkx)
```

## Conventions: please read these

`conventions.py` is the only place coordinate frames, axis order,
quaternion conventions, intrinsics, and ego-vehicle dimensions are
defined. The short version:

- Quaternions on disk are **Hamilton wxyz (scalar first)**. scipy and
  rerun expect xyzw — convert at the boundary via `quat_wxyz_to_xyzw`,
  never re-derive by hand.
- Box `size_lwh` = `[L, W, H]` with **L along the object's local +X
  (forward)**, W along +Y (left), H along +Z (up).
- Ground planes have already been sign-fixed and shifted so
  `n · t_cam + d` reads as height-above-road in metres
  (`EGO_CAMERA_HEIGHT_M = 1.5 m`).
- Vehicle orientation assumes the dashcam is aligned with the vehicle;
  camera-mount yaw, roll, and pitch offsets are not calibrated.
- Two intrinsics: PINHOLE for everything 3D (depth, SfM, poses, 3D
  detections), SIMPLE_RADIAL for the raw mp4 only.

## Visualizing a snippet

```bash
# 2D tracks, 3D boxes, and 4D point clouds:
python3 scripts/visualize_2d_tracks.py  --snippet <snippet> --output out.mp4
python3 scripts/visualize_3d_objects.py --snippet <snippet> --side_by_side --ego_view
python3 scripts/visualize_4d_cloud.py   --snippet <snippet> --save out.rrd

# Pseudo-LiDAR: back-project depth.h5 and render an image + BEV mp4
python3 scripts/visualize_depth.py      --snippet <snippet>      # -> output/<snippet>_pseudo_depth.mp4
python3 scripts/visualize_depth.py      --all                    # every snippet in snippets.txt

# SfM sanity check: project the sparse cloud onto undistorted frames
python3 scripts/visualize_sfm.py        --snippet <snippet> --frames 20,105
```

`.rrd` files open in [Rerun](https://rerun.io) — drag them onto
[app.rerun.io](https://app.rerun.io) or `rerun out.rrd` locally.

## Scenario subsets

`scenario_filters/` contains scenario filters for the snippet
subsets used in the paper's experiments. Their `scenario_tokens` lists
can be used to select data with the reader.

| Config (`.yaml`) | Scenes | Selects |
| --- | ---: | --- |
| `roadwork4d_all` | 4,244 | full ROADWork4D-E2E release |
| `roadwork4d_clean` | 2,201 | ROADWork4D-CL, including training and evaluation |
| `roadwork4d_clean_train` | 1,689 | ROADWork4D-CL training split |
| `roadwork4d_clean_500` | 512 | shared held-out evaluation set, despite the `_500` suffix |
| `roadwork4d_clean_50` | 50 | smaller subset of the evaluation set |
| `roadwork4d_train_{1,3,5,10,17}city` | 371 / 880 / 1,159 / 1,524 / 1,689 | CL training subsets for city-scaling experiments |
| `roadwork4d_train_debug10` | 10 | smoke test |

The 17-city training filter matches `roadwork4d_clean_train`. To obtain the
3,732-scene E2E training split, exclude the `roadwork4d_clean_500` evaluation
tokens from `roadwork4d_all`. The 2,043 scenes in `roadwork4d_all` but outside
`roadwork4d_clean` form the paper's **E2E-Only** training subset.

## Extras

Additional utilities for dataset inspection and paper-figure reproduction:

- `scripts/visualize_static_dynamic.py` — overlay videos with static workzone
  props in red and dynamic vehicles/pedestrians in blue
  (`output/<snippet>_static.mp4`, `output/<snippet>_dynamic.mp4`).
- `scripts/dataset_stats.py` — aggregate the paper statistics across the release.

## Citation

If you use ROADWork4D, please cite the ROADWork and Dash2Sim papers:

```bibtex
@inproceedings{ghosh2025roadwork,
  title={Roadwork: A dataset and benchmark for learning to recognize, observe, analyze and drive through work zones},
  author={Ghosh, Anurag and Zheng, Shen and Tamburo, Robert and Vuong, Khiem and Alvarez-Padilla, Juan and Zhu, Hailiang and Cardei, Michael and Dunn, Nicholas and Mertz, Christoph and Narasimhan, Srinivasa G},
  booktitle={ICCV},
  year={2025}
}
```

```bibtex
@article{ghosh2026dash2sim,
  title   = {{Dash2Sim}: Driving Simulation from in-the-wild Dashcam Videos in Work Zones},
  author  = {Ghosh, Anurag and Pittaluga, Francesco and Vuong, Khiem and Chen, Angela and Alvarez-Padilla, Juan and Chandraker, Manmohan and Narasimhan, Srinivasa},
  journal = {arXiv preprint arXiv:2606.07366},
  year    = {2026},
  doi     = {10.48550/arXiv.2606.07366},
  url     = {https://arxiv.org/abs/2606.07366}
}
```

## License

Code: MIT (see [LICENSE](LICENSE)). Dataset: [Open Data Commons Attribution License v1.0](https://opendatacommons.org/licenses/by/1-0/).

# smear_rendering

Renders photorealistic synthetic sequences from SMEAR FEM simulation output, so
the perception pipeline (`../smearPerception`) can be evaluated against known
ground truth. Colour, and optionally depth plus a ROS 2 bag laid out like the
real ZED recordings.

This is research code supporting a PhD project; it is published for
reproducibility and reference rather than as a general-purpose library.

## Requirements

Conda env `smear_blender` (Python 3.10):

```bash
conda activate smear_blender
pip install -r requirements.txt
```

The perception code runs in a different env, `smear_ros`; see
`../smearPerception/README.md`.

> **Note on the Blender environment:** `blenderproc run` is launched from this
> env, but the render script executes under Blender's *bundled* Python — a
> separate interpreter with its own packages, which BlenderProc installs and
> pins itself (including its own `opencv-contrib-python`). Two consequences:
> `pip install` here has no effect on the render, and
> `blenderproc pip install opencv-python` fails with a deliberate
> `RuntimeError` — BlenderProc refuses to let `opencv-python` and
> `opencv-contrib-python` coexist. Use `blenderproc pip install <pkg>` for
> anything genuinely missing there.

## Layout

| Path | What it holds |
| --- | --- |
| `src/create_obj.py` | Stage 1: simulation output → `.obj` meshes (ParaView's `pvpython`) |
| `src/transform_mesh.py` | Rotates/re-origins legacy `mesh3D_*.vtk` series before stage 1 |
| `src/render_data.py` | Stage 2: renders one dataset (run by `blenderproc run`) |
| `src/renderer.py` | Stage 3: batch rendering + post-processing, the usual entry point |
| `src/postprocess.py` | Videos and the synthetic ROS 2 bag from the rendered frames |
| `src/depth_range.py` | Valid depth range [mm], shared by the render and the depth videos |
| `src/sim_io.py` | Reads/writes `sim_params` (`.json` / `.jld2`) and `h.csv` |
| `blender_files/` | Scenes; **`v6/exp_setup/squeeze.blend`** is the one for the 4-camera poses (in v5 a wall blocks the −x camera). `v0/rviz.config.rviz` shows a synthetic bag in RViz |

Camera intrinsics, camera poses (`obj_pose_1..N`, mm, relative to the specimen)
and `num_cameras` come from each dataset's `sim_params.json`.

## Usage

Three stages, each usable on its own.

**1. Simulation output → meshes** (`create_obj.py`)

Converts ParaView simulation results (`.pvd` / `.vtk`) into the `.obj` meshes
Blender consumes. Requires a ParaView install — `paraview.simple` is not a pip
package, so run it with ParaView's own Python (`pvpython`):

```bash
pvpython src/create_obj.py --data_dir <root of simulation data>
```

Every `<root>/*/data` directory is converted in turn. Each is expected to hold a
`vtkFiles/` directory (spelled `vtkFIles` in some existing datasets; both are
accepted) containing either a `geometry.pvd` time series or a `mesh3D_*.vtk`
series — whichever is present decides how it is read. Meshes are written to a
`Blender_obj/` sub-directory alongside the input, which is what stage 2 consumes.

**2. Rendering a single directory** (`render_data.py`)

A BlenderProc script — it is not run with `python`, but through `blenderproc`,
which launches Blender's bundled interpreter:

```bash
blenderproc run src/render_data.py \
    --mesh_path  <dir>/data \
    --output_dir <dir>/data/img_data \
    --blend_path blender_files/v6/exp_setup/squeeze.blend \
    [--depth] [--max_time <seconds>]
```

Renders each frame from every configured camera into
`<output_dir>/view_<n>/rgb_input/cam_<idx>/` as BlenderProc HDF5 files
(`view_<n>` is the 1-based z-rotation, matching smearFEM.jl's contour layout).
`--depth` additionally renders depth maps (z-depth in mm, zero outside
`depth_range.py`). The renderer honours `CUDA_VISIBLE_DEVICES` if you need to
pin a GPU.

**3. Batch rendering + post-processing** (`renderer.py`)

The usual entry point. Walks every sub-directory of `--data_dir`, invokes
BlenderProc on each, then post-processes the results:

```bash
python src/renderer.py \
    --data_dir   <root of simulation data> \
    --blend_path blender_files/v6/exp_setup/squeeze.blend \
    [--render_script src/render_data.py] \
    [--depth | --no-depth] [--max_time <seconds>] [--config <file.json>]
```

Any argument left off the command line is taken from `render_config.json` at
the repo root (or the file given by `--config`), so with that file filled in
`python src/renderer.py` alone is enough. Keys are the argument names; relative
paths resolve against the config file's folder; the command line always wins:

```json
{"data_dir": "/path/to/sim_data/Carreau",
 "blend_path": "blender_files/v6/exp_setup/squeeze.blend",
 "depth": false, "max_time": null}
```

`--max_time` renders only the first that many seconds of each simulation
(`max_time / time_steps` frames); without it every frame is rendered.

Post-processing turns each `cam_*/` directory into an RGB video. Renders are
RGB-only unless you pass `--depth`, which is forwarded to `render_data.py` and
additionally produces the depth videos and one `render.bag` per view; the bag
needs depth, so it is skipped with a warning on an RGB-only run. Depth adds
little to the HDF5 frames (~2.2 → 2.3 MB at 2048×1536) but costs render time.
Each dataset also needs an `h.csv` (specimen height per frame) beside
`sim_params`.
Directories listed in `AVOIDANCE_LIST` (a constant in `renderer.py`) are skipped.

The bag is written with `rosbags` (pure Python, ROS 2 Kilted message
definitions), so no ROS install or sourced `setup.bash` is needed; it plays back
with `ros2 bag play`. It has the same layout as the real ZED recordings, with
render directory `cam_NNN` as camera `zed_NNN`:

| Topic | Content |
| --- | --- |
| `/zed_NNN/left/image_raw` | colour, `bgra8` |
| `/zed_NNN/depth/image_raw` | depth in metres, `32FC1`; 0 where there is none |
| `/zed_NNN/left/camera_info` | K of the render (colour and depth share it) |
| `/tf_static` | world → `zed_NNN_left_camera_frame`, metres (real bags lack this until calibrated) |

`postprocess.py` also runs on its own over one `cam_NNN` folder:
`python src/postprocess.py --mode h5|depth --src <cam_NNN dir>`.

## Indentor runs

A rigid indentor (a Ø 30 mm sphere, 3D-printed plastic) pressing a rigid dough,
for testing how perception handles the regions the indentor hides from the
cameras. The scene is `blender_files/v6/exp_setup/indentation.blend`:
`squeeze.blend` plus a sphere `Indentor`, hidden unless a run moves it. The same
sphere is `indentor.obj` beside it (mm, centred, triangles), the geometry for the
run generator and for perception. Make both again with

```bash
~/blender/blender-4.2.1-linux-x64/blender --background --python-exit-code 1 \
    --python src/make_indentation_blend.py -- [--radius 15]
```

A run is a dataset folder like any other plus `indentor_trajectory.csv` (one row
per frame: `frame,t_s,x_mm,y_mm,z_mm,phase`, the sphere centre relative to the
specimen origin) and `indentor.obj`. `make_indentor_run.py` writes one (env
`smear_ros`, which has Open3D); every frame is a copy of the same dough mesh:

```bash
python src/make_indentor_run.py --dough <dough.obj> --sim-params <sim_params.json> \
    --out <new run folder> [--presses top,+y,-y] [--depth 5] [--clearance 5] \
    [--side-height <mm>] [--press-step 1] [--move-step 5] [--hold 5]
```

Each press runs along a line through the dough's horizontal centre (`top`
downwards; `+y` from the +y side towards -y, likewise `-y`, `+x`, `-x`), starting
`--clearance` mm before the surface and going `--depth` mm past it; moves between
presses keep `--clearance` mm outside the dough's bounding cylinder. Any
trajectory file with the same columns works too, one row per OBJ frame.

The first run is `SMEAR-DataFiles/indentor_render/carreau5_rigid_top_py_my`:
the Carreau/5 step-0 cylinder with the default presses, 122 frames (12.1 s).
It is rendered (2026-11-28): HDF5, videos and `render.bag` are in its
`data/img_data/view_1/`. Render a run like any dataset, with the indentation
scene and `--depth`:

```bash
# env smear_blender, repo root
blenderproc run src/render_data.py --mesh_path <run>/data --output_dir <run>/data/img_data \
    --blend_path blender_files/v6/exp_setup/indentation.blend --depth
# env smear_ros (smear_blender may lack h5py): videos and render.bag
python -c "import sys; sys.path.insert(0, 'src'); from renderer import post_process; \
from rich.console import Console; post_process('<run>/data/img_data', '<run>/data', Console())"
```

or `python src/renderer.py --data_dir SMEAR-DataFiles/indentor_render --blend_path
blender_files/v6/exp_setup/indentation.blend --depth --max_time 12.2` where
`smear_blender` has h5py. Keep the `--max_time`: `render_config.json` sets 10 s,
which would cut the run at frame 100.
The first run took 1 h 49 min on a laptop RTX A2000 (4 cameras × 122 frames)
and gave 1.6 GB of HDF5 and a 12 GB bag; post-processing took a few minutes. The bag then also carries `/tf`: world → `indentor` at every frame's
timestamp (metres, no rotation), the frame smearPerception reads as the probe.
HDF5 files are numbered by Blender frame, which starts at 1: trajectory frame
`i` is `{i+1:04d}.hdf5`.

A run with a trajectory refuses to render with a scene that has no `Indentor`,
or when the trajectory and `Blender_obj/` have different frame counts. Runs
without `indentor_trajectory.csv` render exactly as before.

## License

MIT — see [LICENSE](LICENSE).

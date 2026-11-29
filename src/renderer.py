import argparse
import shutil
import subprocess
import traceback
import sys
import time

import numpy as np
from pathlib import Path
from scipy.spatial.transform import Rotation

# This folder, so the sibling modules import however the script is started.
sys.path.insert(0, str(Path(__file__).resolve().parent))

from rich.console import Console

from sim_io import TRAJECTORY_FILE, read_file_auto, read_json, read_trajectory
from postprocess import h5_to_vid, h5_to_depth, h5_to_rosbag

# Fallback values for any argument not given on the command line.
DEFAULT_CONFIG = Path(__file__).resolve().parent.parent / "render_config.json"
PATH_KEYS = ("data_dir", "blend_path", "render_script")


def _look_at_quat(cam_pos, target, up=np.array([0.0, 0.0, 1.0])):
    """Quaternion [x,y,z,w] for a ROS camera at cam_pos looking at target.

    Replicates BlenderProc's rotation_from_forward_vec(up_axis='Y'):
    to_track_quat('-Z','Y') turns the camera's Y axis towards world +Z (up_axis
    names the camera axis, not a world one), so world Z is projected onto the
    plane perpendicular to fwd. Then post-multiplies by 180° around X to convert
    from Blender camera convention (-Z forward, +Y up) to ROS convention
    (+Z forward, +Y down).
    """
    fwd = np.array(target, dtype=float) - np.array(cam_pos, dtype=float)
    fwd /= np.linalg.norm(fwd)
    cam_z = -fwd                                    # Blender: -Z is forward

    # Project up onto plane ⊥ to fwd (Blender's to_track_quat algorithm)
    cam_y_raw = up - np.dot(up, fwd) * fwd
    if np.linalg.norm(cam_y_raw) < 1e-6:           # true degeneracy: fwd exactly ‖ up
        up = np.array([1.0, 0.0, 0.0])
        cam_y_raw = up - np.dot(up, fwd) * fwd
    cam_y = cam_y_raw / np.linalg.norm(cam_y_raw)
    cam_x = np.cross(cam_y, cam_z)
    cam_x /= np.linalg.norm(cam_x)

    R_blender = np.column_stack([cam_x, cam_y, cam_z])
    q = (Rotation.from_matrix(R_blender) * Rotation.from_euler('x', np.pi)).as_quat()
    return q                                        # [x, y, z, w]


def post_process(output_dir, mesh_path, console):
    """Generate per-camera videos and a single multi-camera rosbag."""
    data         = read_file_auto(Path(mesh_path, "sim_params"))
    cam_matrix   = np.reshape(np.array(data["camera_matrix"]), (3, 3))
    fps          = 1.0 / data["time_steps"]
    num_cameras  = data.get("num_cameras", 1)  # default to 1 if not specified
    num_z_rotations = len(data.get("z_angle_list", [0.0]))
    cyl_T = np.array(data.get("cyl_T", [0.0, 0.0, 0.0]))
    h0    = float(data.get("h0", 0.0))
    poi   = cyl_T + np.array([0.0, 0.0, h0 / 2.0])   # point camera looks at (mm)

    # World-frame positions: obj_pose is relative to cyl_T origin
    camera_poses = [(np.array(data.get(f"obj_pose_{i+1}", data["obj_pose"])).flatten() + cyl_T) for i in range(num_cameras)]

    cam_rotations = data.get("cam_rotations")
    if cam_rotations is not None:
        # Exact rotation matrices saved by BlenderProc during rendering.
        _Rx_pi = Rotation.from_euler('x', np.pi)
        camera_quats = [
            (Rotation.from_matrix(np.array(R)) * _Rx_pi).as_quat()
            for R in cam_rotations
        ]
    else:
        # Fallback for older datasets that predate cam_rotations.
        camera_quats = [_look_at_quat(pose, poi) for pose in camera_poses]

    # An indentor run (make_indentor_run.py): positions relative to the specimen origin.
    trajectory = Path(mesh_path, TRAJECTORY_FILE)
    indentor_positions = read_trajectory(trajectory) + cyl_T if trajectory.is_file() else None

    # view_<n>/rgb_input/, 1-based, matching smearFEM.jl's write_2d_data layout.
    # Sorted numerically so view_10 lands after view_9, not between view_1 and 2.
    view_dirs = sorted(
        (d for d in Path(output_dir).glob("view_*") if Path(d, "rgb_input").is_dir()),
        key=lambda p: int(''.join(filter(str.isdigit, p.name)) or 0),
    )
    if not view_dirs:
        console.print("[yellow]post_process: no view_*/rgb_input dirs found, skipping.[/]")
        return

    # cam_matrix is stored as K.T in sim_params; transpose to get proper K
    K = cam_matrix.T
    # camera_poses / camera_quats hold one entry per camera, in cam_* order. The
    # rig is fixed, so a z-rotation changes the specimen orientation, not these
    # -- every view reuses them.

    for view_dir in view_dirs:
        rgb_dir = Path(view_dir, "rgb_input")
        cam_dirs = sorted(rgb_dir.glob("cam_*"))
        if not cam_dirs:
            console.print(f"[yellow]  {view_dir.name}: no cam_* dirs, skipping.[/]")
            continue

        depth_ok = True
        for cam_dir in cam_dirs:
            console.print(f"[cyan]  Generating videos: {view_dir.name}/{cam_dir.name}[/]")
            h5_to_vid(cam_dir, cam_dir)
            depth_ok = h5_to_depth(cam_dir, cam_dir) and depth_ok

        # The bag carries depth images, which need the depth dataset that an
        # RGB-only render never wrote.
        if not depth_ok:
            console.print(f"[yellow]  {view_dir.name}: rosbag skipped, frames hold no depth "
                          f"(re-render with --depth).[/]")
            continue

        # h5_to_rosbag globs cam_* under its output_dir and emits /zed_NNN/*
        # topics, so one bag per view covers all that view's cameras.
        bag_path = Path(view_dir, "render.bag")
        if bag_path.exists():
            shutil.rmtree(bag_path)

        # BlenderProc records no wall-clock timestamps, so the first file's mtime
        # is the best available anchor for the rosbag headers.
        first_files = sorted(cam_dirs[0].glob("*.hdf5"))
        t0_ns = int(first_files[0].stat().st_mtime * 1e9) if first_files else None

        console.print(f"[cyan]  Writing rosbag → {bag_path}[/]")
        try:
            h5_to_rosbag(rgb_dir, bag_path, K, fps=fps, t0_ns=t0_ns,
                         camera_poses=camera_poses, camera_quats=camera_quats,
                         indentor_positions=indentor_positions)
        except Exception as e:
            # One view's failed bag should not stop the remaining views.
            traceback.print_exc()
            console.print(f"[yellow]  {view_dir.name}: rosbag generation failed: {e}[/]")


def _dataset_problem(dataset_dir):
    """Return why dataset_dir cannot be rendered, or None if it looks usable.

    Checked before launching BlenderProc, so an unusable folder costs a warning
    rather than a Blender startup and an opaque non-zero exit code.
    """
    data_dir = Path(dataset_dir, "data")
    if not data_dir.is_dir():
        return "no data/ sub-directory"

    obj_dir = Path(data_dir, "Blender_obj")
    if not obj_dir.is_dir():
        return "no data/Blender_obj/ (run create_obj.py first)"
    if not any(obj_dir.glob("*.obj")):
        return "data/Blender_obj/ holds no .obj files"

    # read_file_auto accepts sim_params, sim_params.json or sim_params.jld2
    if not any(Path(data_dir, name).exists()
               for name in ("sim_params", "sim_params.json", "sim_params.jld2")):
        return "no sim_params[.json|.jld2] in data/"

    if not Path(data_dir, "h.csv").is_file():
        return "no h.csv in data/"

    return None


def parse_args():
    """Command-line arguments, falling back to the JSON config for any not given.

    Precedence: command line > config file > built-in defaults. Config keys are
    the argument names (data_dir, blend_path, ...); relative paths in it resolve
    against the config file's folder.
    """
    parser = argparse.ArgumentParser(description="Batch BlenderProc renderer")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG),
                        help=f"JSON file of fallback arguments (default: {DEFAULT_CONFIG})")
    parser.add_argument("--data_dir",      help="Root directory of simulation data")
    parser.add_argument("--blend_path",    help="Path to the .blend scene file")
    parser.add_argument("--render_script", default=str(Path(__file__).parent / "render_data.py"), help="Path to render_data.py")
    parser.add_argument("--depth", action=argparse.BooleanOptionalAction, default=False,
                        help="Also render depth (depth videos + rosbag); off by default")
    parser.add_argument("--max_time", type=float, default=None,
                        help="Render only the first max_time seconds of each simulation (default: all)")

    # Find --config first, so its values can become the defaults of the real parse.
    config_path = Path(parser.parse_known_args()[0].config)
    if config_path.is_file():
        config = read_json(config_path)
        unknown = set(config) - {a.dest for a in parser._actions} - {"config"}
        if unknown:
            parser.error(f"unknown keys in {config_path}: {sorted(unknown)}")
        for key in PATH_KEYS:
            if config.get(key) is not None:
                config[key] = str(config_path.parent / Path(config[key]).expanduser())
        parser.set_defaults(**config)
    elif config_path != DEFAULT_CONFIG:
        parser.error(f"--config does not exist: {config_path}")

    args = parser.parse_args()
    for key in ("data_dir", "blend_path"):
        if getattr(args, key) is None:
            parser.error(f"--{key} is required (on the command line or in {config_path})")
    return args


def main():
    """Render every sub-directory of --data_dir, then post-process each.

        python renderer.py [--config render_config.json] [--data_dir ...] [--blend_path ...]

    Names in AVOIDANCE_LIST are skipped. The rosbag step (with --depth) is pure
    Python (`rosbags`) and needs no ROS install.
    """
    args = parse_args()

    filename    = Path(args.data_dir)
    blend_path  = Path(args.blend_path)
    script_path = Path(args.render_script)

    console = Console()

    # Checked once up front: each of these would otherwise fail identically for
    # every dataset, one Blender launch at a time.
    if not filename.is_dir():
        console.print(f"[red]--data_dir is not a directory: {filename}[/]")
        sys.exit(1)
    if not blend_path.is_file():
        console.print(f"[red]--blend_path does not exist: {blend_path}[/]")
        sys.exit(1)
    if not script_path.is_file():
        console.print(f"[red]--render_script does not exist: {script_path}[/]")
        sys.exit(1)

    processed = 0
    start_time = time.time()
    elapsed = 0.0
    failed_count = 0
    skipped_count = 0
    AVOIDANCE_LIST = ["1","2","3","4","6"]  # Directories to skip

    # Sorted so the folder counters are reproducible across runs, and screened
    # before rendering so --total_folders counts only renderable datasets.
    candidates = sorted(d for d in filename.glob("*")
                        if d.is_dir() and d.name not in AVOIDANCE_LIST)

    datasets = []
    for dir in candidates:
        problem = _dataset_problem(dir)
        if problem is None:
            datasets.append(dir)
        else:
            skipped_count += 1
            console.print(f"[yellow]⚠ Skipping {dir.name}: {problem}[/]")

    total_dirs = len(datasets)
    if total_dirs == 0:
        plural = "y" if len(candidates) == 1 else "ies"
        console.print(f"[yellow]Nothing to render in {filename} "
                      f"({len(candidates)} sub-director{plural}, {skipped_count} skipped).[/]")
        return

    for dir_counter, dir in enumerate(datasets, start=1):
        processed += 1
        elapsed = time.time() - start_time

        console.print(f"[bold cyan]Processed: {processed:3d} | Failed: {failed_count:3d} | Elapsed: {elapsed:.0f}s[/]")
        console.print(f"[bold green]Current: {dir.name}[/]")

        # render_data.py appends view_<n>/rgb_input/ under this, matching the
        # img_data/view_<n>/contour_data layout smearFEM.jl writes.
        output_dir = Path(dir, "data", "img_data")
        mesh_path = Path(dir, "data")

        cmd = [
            "blenderproc", "run",
            str(script_path), "--mesh_path",
            str(mesh_path), "--output_dir",
            str(output_dir),
            "--blend_path", str(blend_path),
            "--current_folder", str(dir_counter),
            "--total_folders", str(total_dirs)
        ]
        if args.depth:
            cmd.append("--depth")
        if args.max_time is not None:
            cmd += ["--max_time", str(args.max_time)]

        try:
            returncode = subprocess.call(cmd)
        except FileNotFoundError:
            console.print(f"[red]✗ Command not found: {cmd[0]}[/]")
            sys.exit(1)

        if returncode != 0:
            failed_count += 1
            console.print(f"[red]✗ [{dir.name}] Render failed (exit code {returncode})[/]")
        else:
            try:
                post_process(output_dir, mesh_path, console)
            except Exception as e:
                # One dataset's failed post-processing should not stop the batch.
                failed_count += 1
                traceback.print_exc()
                console.print(f"[red]✗ [{dir.name}] Post-processing failed: {e}[/]")

        console.print()

    elapsed = time.time() - start_time
    console.print(f"\n[bold blue]Summary[/]: {processed} processed | {failed_count} failed | "
                  f"{skipped_count} skipped | {elapsed:.0f}s total")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        # Print the traceback, not just the message: the bare message loses the
        # file and line, which is the only thing that localises a failure raised
        # deep inside post-processing.
        print(f"An error occurred: {e}")
        traceback.print_exc()
        sys.exit(1)

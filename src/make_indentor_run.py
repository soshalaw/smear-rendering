"""Write an indentor run: a rigid dough, an indentor and the indentor's trajectory.

    python src/make_indentor_run.py --dough <dough.obj> --sim-params <sim_params.json> \
        --out <run dir> [--indentor blender_files/v6/exp_setup/indentor.obj] \
        [--presses top,+y,-y] [--depth 5] [--clearance 5] [--side-height <mm>] \
        [--press-step 1] [--move-step 5] [--hold 5]

<run dir>/data has the layout render_data.py and renderer.py read (Blender_obj/,
h.csv, sim_params.json) plus indentor_trajectory.csv and indentor.obj. The dough
is rigid, so every frame is a copy of the same OBJ. Positions are the indentor
centre in mm, in the dough mesh's frame, which the render puts at the specimen
origin (SpecimenAxes).

Each press runs along a line through the dough's horizontal centre: "top" straight
down, "+y" from the +y side towards -y (likewise -y, +x, -x) at --side-height.
The indentor's leading point starts --clearance before the surface and goes
--depth past it. Moves between presses stay --clearance outside the dough's
bounding cylinder. Any shape works, as long as each press line itself is clear.
"""
import argparse
import csv
import math
import shutil
from pathlib import Path

import numpy as np
import open3d as o3d

from sim_io import TRAJECTORY_FILE, read_json, write_json

# Direction of motion of each press.
PRESS_DIRECTIONS = {"top": (0, 0, -1), "+x": (-1, 0, 0), "-x": (1, 0, 0),
                    "+y": (0, -1, 0), "-y": (0, 1, 0)}
# Lengths within this fraction of a step of a whole number of steps are rounded
# down: mesh coordinates are off by float noise (ParaView OBJ ~1e-6 mm), and a
# sub-micron move must not cost a frame.
STEP_NOISE = 1e-3
INDENTOR_FILE = "indentor.obj"
DEFAULT_INDENTOR = Path(__file__).resolve().parent.parent / "blender_files/v6/exp_setup/indentor.obj"


def build_trajectory(dough, indentor, presses, depth=5.0, clearance=5.0, side_height=None,
                     press_step=1.0, move_step=5.0, hold=5):
    """Indentor centre per frame, (N, 3) in mm, and a phase label per frame.

    dough, indentor: o3d.geometry.TriangleMesh; the indentor in its own frame
    (origin = the point the trajectory moves).
    """
    unknown = [p for p in presses if p not in PRESS_DIRECTIONS]
    if unknown or not presses:
        problem = f"unknown press {unknown}" if unknown else "no presses given"
        raise ValueError(f"{problem}; use {', '.join(PRESS_DIRECTIONS)}")

    dough_v = np.asarray(dough.vertices)
    triangles = np.asarray(dough.triangles)
    tool_v = np.asarray(indentor.vertices)
    lo, hi = dough_v.min(axis=0), dough_v.max(axis=0)
    centre = (lo[:2] + hi[:2]) / 2
    if side_height is None:
        side_height = (lo[2] + hi[2]) / 2
    tool_radius = np.linalg.norm(tool_v, axis=1).max()
    # Outside this height or radius the indentor cannot touch the dough.
    safe_z = hi[2] + tool_radius + clearance
    safe_r = np.linalg.norm(dough_v[:, :2] - centre, axis=1).max() + tool_radius + clearance

    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(dough))
    far = 2 * (np.linalg.norm(hi - lo) + tool_radius + clearance)

    def press_points(name):
        """Approach and bottom positions of the indentor centre for one press."""
        d = np.array(PRESS_DIRECTIONS[name], dtype=float)
        on_line = np.array([*centre, (lo[2] + hi[2]) / 2 if name == "top" else side_height])
        origin = on_line - far * d
        ray = o3d.core.Tensor([[*origin, *d]], dtype=o3d.core.Dtype.Float32)
        result = scene.cast_rays(ray)
        if not np.isfinite(result["t_hit"].numpy()[0]):
            raise ValueError(f"press '{name}' line misses the dough")
        # Ray casting is float32 (~1e-5 mm off, enough to add frames); redo the
        # hit in float64 on the triangle it found.
        tri = dough_v[triangles[result["primitive_ids"].numpy()[0]]]
        normal = np.cross(tri[1] - tri[0], tri[2] - tri[0])
        hit = origin + (normal @ (tri[0] - origin)) / (normal @ d) * d
        lead = (tool_v @ d).max()  # how far the indentor reaches ahead of its centre
        return hit - d * (lead + clearance), hit + d * (depth - lead)

    positions, phases = [], []

    def go(target, step, phase):
        start = positions[-1]
        n = math.ceil(np.linalg.norm(target - start) / step - STEP_NOISE)  # 0 for no move
        for k in range(1, n + 1):
            positions.append(start + (target - start) * k / n)
            phases.append(phase)

    def radius_of(p):
        return np.linalg.norm(p[:2] - centre)

    def at(azimuth, radius, z):
        return np.array([centre[0] + radius * math.cos(azimuth),
                         centre[1] + radius * math.sin(azimuth), z])

    def azimuth_of(p):
        return math.atan2(p[1] - centre[1], p[0] - centre[0])

    def arc_to(azimuth, step, phase):
        start = positions[-1]
        a0, radius = azimuth_of(start), radius_of(start)
        # Shorter way round; opposite sides go clockwise seen from above.
        turn = (azimuth - a0 + math.pi) % (2 * math.pi) - math.pi
        n = math.ceil(radius * abs(turn) / step - STEP_NOISE)
        for k in range(1, n + 1):
            positions.append(at(a0 + turn * k / n, radius, start[2]))
            phases.append(phase)

    def route(from_name, to_name, target):
        """Move from the current approach point to target through free space."""
        here = positions[-1]
        if from_name == "top" and to_name == "top":
            go(target, move_step, "move")
            return
        if from_name == "top":
            go(np.array([*here[:2], safe_z]), move_step, "move")
        else:
            go(at(azimuth_of(here), safe_r, here[2]), move_step, "move")
        if to_name == "top":
            go(np.array([*positions[-1][:2], safe_z]), move_step, "move")
            go(np.array([*target[:2], safe_z]), move_step, "move")
            go(target, move_step, "move")
            return
        target_azimuth = azimuth_of(target)
        if from_name == "top":
            go(at(target_azimuth, safe_r, safe_z), move_step, "move")
        else:
            arc_to(target_azimuth, move_step, "move")
        go(np.array([*positions[-1][:2], target[2]]), move_step, "move")
        go(target, move_step, "move")

    previous = None
    for name in presses:
        approach, bottom = press_points(name)
        if previous is None:
            positions.append(approach)
            phases.append("start")
        else:
            route(previous, name, approach)
        go(bottom, press_step, f"press {name}")
        positions.extend(bottom.copy() for _ in range(hold))
        phases.extend(f"hold {name}" for _ in range(hold))
        go(approach, press_step, f"retract {name}")
        previous = name

    return np.array(positions), phases


def _mtllib(obj_path):
    """Name of the .mtl file an OBJ refers to, or None."""
    with open(obj_path) as f:
        for line in f:
            if line.startswith("mtllib "):
                return line.split(maxsplit=1)[1].strip()
    return None


def write_run(out, dough_obj, indentor_obj, sim_params, positions, phases, params):
    """Write the run folder <out>/data; refuses to touch an existing <out>."""
    out, dough_obj, indentor_obj = Path(out), Path(dough_obj), Path(indentor_obj)
    if out.exists():
        raise FileExistsError(f"{out} exists; give each run its own folder")
    # Read the inputs before writing anything, so a bad one leaves no half-made folder.
    sim = read_json(sim_params)
    dt = sim["time_steps"]
    dough_z = np.asarray(_read_mesh(dough_obj).vertices)[:, 2]
    data = out / "data"
    obj_dir = data / "Blender_obj"
    obj_dir.mkdir(parents=True)

    n = len(positions)
    for i in range(n):
        shutil.copyfile(dough_obj, obj_dir / f"play_dough_{i:03d}.obj")
    mtl = _mtllib(dough_obj)
    if mtl and (dough_obj.parent / mtl).is_file():
        # Every copy names the same .mtl, so one copy of it serves all frames.
        shutil.copyfile(dough_obj.parent / mtl, obj_dir / mtl)

    (data / "h.csv").write_text(f"{dough_z.max() - dough_z.min()}\n" * n)

    sim["simulation_time"] = (n - 1) * dt
    sim["indentor"] = {**params, "trajectory": TRAJECTORY_FILE, "mesh": INDENTOR_FILE,
                       "dough_source": str(dough_obj), "indentor_source": str(indentor_obj)}
    write_json(sim, data / "sim_params.json")
    shutil.copyfile(indentor_obj, data / INDENTOR_FILE)

    with open(data / TRAJECTORY_FILE, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["frame", "t_s", "x_mm", "y_mm", "z_mm", "phase"])
        for i, (p, phase) in enumerate(zip(positions, phases)):
            # round(...) + 0.0 writes 0 rather than -0 for tiny negatives.
            writer.writerow([i, f"{i * dt:.6f}", *(f"{round(v, 6) + 0.0:.6f}" for v in p), phase])


def _read_mesh(path):
    """Read an OBJ with Open3D, refusing a partial read.

    Open3D silently skips non-triangle faces and the vertices only they use.
    """
    with open(path) as f:
        in_file = sum(1 for line in f if line.startswith("v "))
    mesh = o3d.io.read_triangle_mesh(str(path))
    if len(mesh.vertices) != in_file:
        raise ValueError(f"Open3D read {len(mesh.vertices)} of {in_file} vertices from {path}; "
                         f"triangulate the OBJ")
    return mesh


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dough", type=Path, required=True, help="dough OBJ in mm (specimen frame)")
    parser.add_argument("--indentor", type=Path, default=DEFAULT_INDENTOR,
                        help="indentor OBJ in mm, centred on the point the trajectory moves")
    parser.add_argument("--sim-params", type=Path, required=True,
                        help="sim_params.json with the camera rig and time_steps (copied)")
    parser.add_argument("--out", type=Path, required=True, help="new run folder")
    parser.add_argument("--presses", default="top,+y,-y",
                        help=f"comma-separated, in order; from {', '.join(PRESS_DIRECTIONS)}")
    parser.add_argument("--depth", type=float, default=5.0, help="mm past the surface")
    parser.add_argument("--clearance", type=float, default=5.0, help="mm of free space when not pressing")
    parser.add_argument("--side-height", type=float, default=None,
                        help="height of side presses in mm (default: the dough's mid-height)")
    parser.add_argument("--press-step", type=float, default=1.0, help="mm per frame while pressing")
    parser.add_argument("--move-step", type=float, default=5.0, help="mm per frame while moving")
    parser.add_argument("--hold", type=int, default=5, help="frames held at full depth")
    args = parser.parse_args()

    presses = args.presses.split(",")
    positions, phases = build_trajectory(
        _read_mesh(args.dough), _read_mesh(args.indentor), presses, depth=args.depth,
        clearance=args.clearance, side_height=args.side_height, press_step=args.press_step,
        move_step=args.move_step, hold=args.hold)
    params = {"presses": presses, "depth_mm": args.depth, "clearance_mm": args.clearance,
              "side_height_mm": args.side_height, "press_step_mm": args.press_step,
              "move_step_mm": args.move_step, "hold_frames": args.hold}
    write_run(args.out, args.dough, args.indentor, args.sim_params, positions, phases, params)
    print(f"{args.out}: {len(positions)} frames")


if __name__ == "__main__":
    main()

"""The indentor run generator on an analytic cylinder (the Carreau/5 dough: r 25, h 40 mm)."""
import json
from pathlib import Path

import numpy as np
import open3d as o3d
import pytest

from make_indentor_run import build_trajectory, write_run
from sim_io import read_trajectory

R, H, RS = 25.0, 40.0, 15.0
PRESSES = ["top", "+y", "-y"]


@pytest.fixture
def cylinder():
    # 128 sides put vertices exactly at +-x and +-y, so the side wall there is at r = 25.
    mesh = o3d.geometry.TriangleMesh.create_cylinder(radius=R, height=H, resolution=128)
    return mesh.translate((0.0, 0.0, H / 2))


@pytest.fixture
def sphere():
    # resolution 20 puts vertices at the poles and at +-x, +-y on the equator.
    return o3d.geometry.TriangleMesh.create_sphere(radius=RS, resolution=20)


def cylinder_sdf(p):
    """Exact signed distance to the cylinder 0 <= z <= H, r <= R."""
    qx = np.hypot(p[0], p[1]) - R
    qz = abs(p[2] - H / 2) - H / 2
    return np.hypot(max(qx, 0.0), max(qz, 0.0)) + min(max(qx, qz), 0.0)


def test_default_trajectory_has_122_frames(cylinder, sphere):
    positions, phases = build_trajectory(cylinder, sphere, PRESSES)
    assert positions.shape == (122, 3)
    assert len(phases) == 122


def test_press_bottoms(cylinder, sphere):
    positions, phases = build_trajectory(cylinder, sphere, PRESSES)
    bottoms = [positions[max(i for i, p in enumerate(phases) if p == f"press {name}")]
               for name in PRESSES]
    np.testing.assert_allclose(bottoms, [[0, 0, 50], [0, 35, 20], [0, -35, 20]], atol=0.01)


def test_start_and_end(cylinder, sphere):
    positions, _ = build_trajectory(cylinder, sphere, PRESSES)
    np.testing.assert_allclose(positions[0], [0, 0, 60], atol=0.01)
    np.testing.assert_allclose(positions[-1], [0, -45, 20], atol=0.01)


def test_depth_and_clearance(cylinder, sphere):
    positions, phases = build_trajectory(cylinder, sphere, PRESSES)
    sdf = np.array([cylinder_sdf(p) for p in positions])
    assert (RS - sdf).max() <= 5.0 + 1e-6
    free = [i for i, p in enumerate(phases) if p in ("start", "move")]
    assert free, "the route has no move frames"
    assert (sdf[free] - RS).min() >= 5.0 - 1e-6


def test_line_missing_dough_raises(cylinder, sphere):
    with pytest.raises(ValueError, match="misses"):
        build_trajectory(cylinder, sphere, ["+y"], side_height=50.0)


def test_unknown_press_raises(cylinder, sphere):
    with pytest.raises(ValueError, match="side"):
        build_trajectory(cylinder, sphere, ["side"])


def _write_inputs(tmp_path, cylinder, sphere):
    dough_obj, indentor_obj = tmp_path / "dough.obj", tmp_path / "indentor.obj"
    o3d.io.write_triangle_mesh(str(dough_obj), cylinder)
    o3d.io.write_triangle_mesh(str(indentor_obj), sphere)
    sim_params = tmp_path / "sim_params.json"
    sim_params.write_text(json.dumps({"time_steps": 0.1, "simulation_time": 53.5, "num_cameras": 4}))
    return dough_obj, indentor_obj, sim_params


def test_write_run_layout(tmp_path, cylinder, sphere):
    dough_obj, indentor_obj, sim_params = _write_inputs(tmp_path, cylinder, sphere)
    positions, phases = build_trajectory(cylinder, sphere, PRESSES)
    write_run(tmp_path / "run", dough_obj, indentor_obj, sim_params, positions, phases,
              {"presses": PRESSES})

    data = tmp_path / "run" / "data"
    assert len(list((data / "Blender_obj").glob("*.obj"))) == 122
    heights = (data / "h.csv").read_text().split()
    assert len(heights) == 122 and all(float(h) == 40.0 for h in heights)
    params = json.loads((data / "sim_params.json").read_text())
    assert abs(params["simulation_time"] - 12.1) < 1e-9
    assert params["indentor"]["trajectory"] == "indentor_trajectory.csv"
    assert (data / "indentor.obj").is_file()
    np.testing.assert_allclose(read_trajectory(data / "indentor_trajectory.csv"), positions, atol=1e-6)


def test_write_run_refuses_existing(tmp_path, cylinder, sphere):
    dough_obj, indentor_obj, sim_params = _write_inputs(tmp_path, cylinder, sphere)
    positions, phases = build_trajectory(cylinder, sphere, PRESSES)
    write_run(tmp_path / "run", dough_obj, indentor_obj, sim_params, positions, phases, {})
    with pytest.raises(FileExistsError):
        write_run(tmp_path / "run", dough_obj, indentor_obj, sim_params, positions, phases, {})


def test_read_trajectory_rejects_frame_gaps(tmp_path):
    csv_path = tmp_path / "indentor_trajectory.csv"
    csv_path.write_text("frame,t_s,x_mm,y_mm,z_mm,phase\n0,0.0,0,0,60,start\n2,0.2,0,0,59,press top\n")
    with pytest.raises(ValueError, match="frame"):
        read_trajectory(csv_path)


# --- Review round 1 (Task 2) ---

from make_indentor_run import DEFAULT_INDENTOR, PRESS_DIRECTIONS, _read_mesh


def test_default_indentor_reads_whole_sphere():
    # Open3D skips quad faces and their vertices; the shipped OBJ must survive it.
    vertices = np.asarray(_read_mesh(DEFAULT_INDENTOR).vertices)
    for direction in PRESS_DIRECTIONS.values():
        assert abs((vertices @ np.array(direction, dtype=float)).max() - RS) < 0.01


def test_read_mesh_rejects_dropped_faces(tmp_path):
    quad = tmp_path / "quad.obj"
    quad.write_text("v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nv 0 0 1\n"
                    "f 1 2 3 4\nf 1 2 5\n")
    with pytest.raises(ValueError, match="vertices"):
        _read_mesh(quad)


def test_off_centre_dough_and_off_centre_indentor(cylinder, sphere):
    shift = np.array([30.0, -20.0, 7.0])
    dough = o3d.geometry.TriangleMesh(cylinder).translate(shift)
    # Trajectory point 5 mm below the sphere centre: lead differs per direction.
    tool = o3d.geometry.TriangleMesh(sphere).translate((0.0, 0.0, 5.0))
    presses = ["top", "+x", "-y", "-x", "+y", "top"]
    positions, phases = build_trajectory(dough, tool, presses)

    sdf = np.array([cylinder_sdf(p + (0.0, 0.0, 5.0) - shift) for p in positions])
    assert (RS - sdf).max() <= 5.0 + 1e-6
    free = [i for i, p in enumerate(phases) if p in ("start", "move")]
    assert (sdf[free] - RS).min() >= 5.0 - 1e-6
    plus_x_bottom = positions[max(i for i, p in enumerate(phases) if p == "press +x")]
    np.testing.assert_allclose(plus_x_bottom, [30.0 + 35.0, -20.0, 7.0 + 20.0], atol=0.01)
    top_bottom = positions[max(i for i, p in enumerate(phases) if p == "press top")]
    np.testing.assert_allclose(top_bottom, [30.0, -20.0, 7.0 + 45.0], atol=0.01)


def test_opposite_sides_go_round_past_plus_x(cylinder, sphere):
    positions, phases = build_trajectory(cylinder, sphere, PRESSES)
    first = max(i for i, p in enumerate(phases) if p == "retract +y") + 1
    last = min(i for i, p in enumerate(phases) if p == "press -y")
    x = positions[first:last, 0]
    # Clockwise from +y to -y stays on the +x side (the arc is sampled, so x peaks just under 45).
    assert x.min() >= -1e-9
    assert x.max() > 40.0


def test_write_run_copies_mtl(tmp_path, cylinder, sphere):
    dough_obj, indentor_obj, sim_params = _write_inputs(tmp_path, cylinder, sphere)
    (tmp_path / "x.mtl").write_text("newmtl x\n")
    dough_obj.write_text("mtllib x.mtl\n" + dough_obj.read_text())
    positions, phases = build_trajectory(cylinder, sphere, ["top"])
    write_run(tmp_path / "run", dough_obj, indentor_obj, sim_params, positions, phases, {})
    assert (tmp_path / "run" / "data" / "Blender_obj" / "x.mtl").is_file()


def test_write_run_bad_sim_params_leaves_no_folder(tmp_path, cylinder, sphere):
    dough_obj, indentor_obj, _ = _write_inputs(tmp_path, cylinder, sphere)
    positions, phases = build_trajectory(cylinder, sphere, ["top"])
    with pytest.raises(FileNotFoundError):
        write_run(tmp_path / "run", dough_obj, indentor_obj, tmp_path / "missing.json",
                  positions, phases, {})
    assert not (tmp_path / "run").exists()


def test_float_noise_adds_no_frames(cylinder, sphere):
    # Real meshes (ParaView OBJ) sit a few um off the nominal radius; sub-um
    # moves must not cost frames.
    vertices = np.asarray(cylinder.vertices).copy()
    vertices[:, :2] *= 1 + 1e-6
    noisy = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(vertices), cylinder.triangles)
    positions, _ = build_trajectory(noisy, sphere, PRESSES)
    assert len(positions) == 122


CARREAU5_DOUGH = Path.home() / ("SMEAR-PhD/SMEAR-DataFiles/_keep_carreau5/ground_truth/sim_data/"
                                "Carreau/5/data/Blender_obj/play_dough_000.obj")


@pytest.mark.skipif(not CARREAU5_DOUGH.is_file(), reason="Carreau/5 data (SSD) not mounted")
def test_carreau5_dough_with_shipped_indentor():
    positions, phases = build_trajectory(_read_mesh(CARREAU5_DOUGH), _read_mesh(DEFAULT_INDENTOR), PRESSES)
    assert len(positions) == 122
    bottoms = [positions[max(i for i, p in enumerate(phases) if p == f"press {name}")]
               for name in PRESSES]
    np.testing.assert_allclose(bottoms, [[0, 0, 50], [0, 35, 20], [0, -35, 20]], atol=0.01)

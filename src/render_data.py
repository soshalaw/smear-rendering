import blenderproc as bproc
import sys
import bpy
import math
import os
import numpy as np
from pathlib import Path
import argparse
import shutil
import traceback

def _script_dir():
    """This script's folder, under both `blenderproc run` and `blenderproc debug`.

    debug runs the script as a Blender text block, where __file__ is just
    '/render_data.py'; the text block itself keeps the real path.
    """
    text = bpy.data.texts.get(Path(__file__).name)
    if text is not None and text.filepath:
        return Path(bpy.path.abspath(text.filepath)).resolve().parent
    return Path(__file__).resolve().parent


# Neither mode puts the script's folder on the path. Must stay above the
# sibling imports below.
sys.path.insert(0, str(_script_dir()))

from sim_io import read_file_auto, write_json, read_csv, read_trajectory, TRAJECTORY_FILE
from depth_range import DEPTH_MIN_MM, DEPTH_MAX_MM


"""Render synthetic RGB (and optionally depth) sequences from FEM mesh output.

A BlenderProc script: run it through `blenderproc run`, which executes it under
Blender's bundled Python, not with `python` directly.

    blenderproc run render_data.py \
        --mesh_path <dir>/data --output_dir <dir>/data/img_data \
        --blend_path scene.blend [--depth]

Frames are written as BlenderProc HDF5 files to

    <output_dir>/view_<n>/rgb_input/cam_<idx>/

view_<n> is the 1-based z-rotation, matching smearFEM.jl's write_2d_data, so
the FEM contours in view_<n>/contour_data describe the same orientation.
cam_<idx> is the camera, the layout h5_to_rosbag expects (it becomes zed_<idx>
in the bag, named like the real cameras). Intrinsics and poses
come from the sim_params file in --mesh_path.
"""


# ── Principled BSDF input indices ─────────────────────────────────────────────
_BSDF_BASE_COLOR  = 0
_BSDF_SUBSURFACE  = 1
_BSDF_SUBS_RADIUS = 2
_BSDF_IOR         = 3
_BSDF_SUBS_SCALE  = 7
_BSDF_SUBS_COLOR  = 8
_BSDF_THICKNESS   = 9

def read_mesh(file_path):
    files = sorted(
        Path(file_path).glob('*.obj'),
        key=lambda p: int(''.join(filter(str.isdigit, p.name))),
    )
    return [str(f) for f in files]

def get_heights(file_path):
    h = [float(row[0]) for row in read_csv(Path(file_path, 'h.csv'))]
    if not h:
        raise ValueError(f"{Path(file_path, 'h.csv')} is empty")
    return h


def import_mesh_object(filepath, name):
    """Import one .obj frame as an object of its own.

    Every frame owns its mesh datablock, so a vertex-count change between
    frames is a non-event: no index correspondence across frames is needed.
    ParaView's SurfaceNormals splitting duplicates vertices along creases
    sharper than its feature angle, so the count genuinely does drift as the
    specimen deforms even when the FEM topology is fixed.

    Returns the imported object, or None if the import produced nothing.
    """
    before = set(bpy.context.scene.objects)
    bpy.ops.wm.obj_import(filepath=filepath)
    imported = [o for o in bpy.context.scene.objects if o not in before]

    if not imported:
        return None

    obj = imported[0]
    if len(imported) > 1:
        # A multi-group .obj arrives as several objects; join them so that one
        # frame is always exactly one object.
        with bpy.context.temp_override(active_object=obj,
                                       selected_editable_objects=imported):
            bpy.ops.object.join()

    obj.name = name
    return obj


def _key_visibility(obj, frame, hidden):
    """Keyframe render and viewport visibility for obj at frame."""
    obj.hide_render = hidden
    obj.hide_viewport = hidden
    obj.keyframe_insert(data_path="hide_render", frame=frame)
    obj.keyframe_insert(data_path="hide_viewport", frame=frame)


def render_scene(path, ref_pose, ref_rot, fps, t_offset=0, max_frames=None):
    
    END_FRAME_CHANGE = False
    mesh_files = read_mesh(Path(path,"Blender_obj"))
    if max_frames is not None:
        # --max_time: render only the start of the simulation.
        mesh_files = mesh_files[:max_frames]
    obj_name = "Cylinder"
    len_path = len(mesh_files)

    if len_path == 0:
        raise FileNotFoundError(f"No .obj files in {Path(path, 'Blender_obj')}")

    material = None
    sequence = []  # (object, frame) pairs, in frame order

    # Every bpy.ops call pushes an undo step when Blender has a UI -- which is
    # the case under `blenderproc debug` -- and each step snapshots the whole
    # scene. Hundreds of imports into a growing scene exhausts RAM and takes
    # Blender down. Background mode disables undo already, so this is a no-op
    # for `blenderproc run`.
    undo_was_enabled = bpy.context.preferences.edit.use_global_undo
    bpy.context.preferences.edit.use_global_undo = False
    try:
        material, sequence, END_FRAME_CHANGE = _import_sequence(
            mesh_files, obj_name, ref_pose, ref_rot, fps, t_offset)
    finally:
        bpy.context.preferences.edit.use_global_undo = undo_was_enabled

    if not sequence:
        raise RuntimeError(f"No .obj frame could be imported from "
                           f"{Path(path, 'Blender_obj')}")

    # With a t_offset the first frame lands past 1; starting the range there
    # avoids rendering a run of empty frames before the sequence begins.
    bpy.context.scene.frame_start = sequence[0][1]

    # Exactly one frame object is visible at a time. Three keyframes per object
    # (hidden, visible, hidden) keeps this O(frames) instead of the O(frames^2)
    # of keying every object on every frame; CONSTANT interpolation stops
    # Blender blending the boolean between keys.
    for idx, (play_dough, frame) in enumerate(sequence):
        next_frame = sequence[idx + 1][1] if idx + 1 < len(sequence) else frame + 1
        if frame > bpy.context.scene.frame_start:
            _key_visibility(play_dough, frame - 1, True)
        _key_visibility(play_dough, frame, False)
        # Held until the next frame's object takes over, so a strided sequence
        # holds the last pose rather than going blank in the gaps.
        _key_visibility(play_dough, next_frame, True)
        for fcurve in play_dough.animation_data.action.fcurves:
            for keyframe in fcurve.keyframe_points:
                keyframe.interpolation = 'CONSTANT'

    last_frame = sequence[-1][1]
    bpy.context.scene.frame_end = last_frame

    bsdf = material.node_tree.nodes["Principled BSDF"].inputs
    bsdf[_BSDF_BASE_COLOR].default_value  = (0.800111, 0.189804, 0.0107814, 1)
    bsdf[_BSDF_SUBSURFACE].default_value  = 0
    bsdf[_BSDF_SUBS_RADIUS].default_value = 0.3
    bsdf[_BSDF_IOR].default_value         = 1.450
    bsdf[_BSDF_SUBS_SCALE].default_value     = 1
    bsdf[_BSDF_SUBS_COLOR].default_value[0]  = 1
    bsdf[_BSDF_SUBS_COLOR].default_value[1]  = 1
    bsdf[_BSDF_SUBS_COLOR].default_value[2]  = 1
    bsdf[_BSDF_THICKNESS].default_value      = 0.05

    # last_frame + 1 keeps the caller's "one past the last rendered frame"
    # convention, which main() turns into simulation_time.
    return sequence[0][0], last_frame + 1, END_FRAME_CHANGE


def _import_sequence(mesh_files, obj_name, ref_pose, ref_rot, fps, t_offset):
    """Import every frame, returning (material, [(object, frame)], truncated)."""
    END_FRAME_CHANGE = False
    material = None
    sequence = []

    for i_frame in range(0, len(mesh_files)):

        # Computed from i_frame rather than accumulated, so the strided
        # (t_offset) case actually lands frame i on t_offset + 1 + fps*i.
        if t_offset == 0:
            frame = i_frame + 1
        else:
            frame = t_offset + 1 + fps*i_frame

        play_dough = import_mesh_object(mesh_files[i_frame],
                                        f"{obj_name}_{i_frame:04d}")

        if play_dough is None:
            print(f"\033[93mImport produced no object for "
                  f"{Path(mesh_files[i_frame]).name}; truncating sequence\033[0m")
            END_FRAME_CHANGE = True
            break

        if material is None:
            # The .mtl ParaView writes beside frame 0 supplies the material;
            # every later frame reuses it, so the BSDF below is tuned once.
            material = (play_dough.data.materials[0] if play_dough.data.materials
                        else bpy.data.materials["play_dough_000"])
        else:
            # Each import brings its own copy of the same material; drop it and
            # point the frame at the shared one to stop bpy.data growing.
            duplicate = (play_dough.data.materials[0]
                         if play_dough.data.materials else None)
            play_dough.data.materials.clear()
            play_dough.data.materials.append(material)
            if duplicate is not None and duplicate is not material and duplicate.users == 0:
                bpy.data.materials.remove(duplicate)

        # set the location of the cylinder to the specimen position in the exp setup
        play_dough.location = (ref_pose[0], ref_pose[1], ref_pose[2])
        play_dough.rotation_euler = ref_rot

        sequence.append((play_dough, frame))

    return material, sequence, END_FRAME_CHANGE


def move_obj(obj, ref, off_set, fps, t_offset=0):
    
    frame = 1  # Blender frames start at 1 by default
    len_ref = len(ref)

    for i_frame in range(0,len_ref):
        z = ref[i_frame]
        bpy.context.scene.frame_set(frame)

        obj.location = (obj.location.x, obj.location.y, z+off_set)

        obj.keyframe_insert(data_path="location", index=2)  # index 2 = Z

        if t_offset == 0: 
            frame = frame + 1 # increment frame by 1 for each mesh file
        else:
            frame = t_offset + 1 + fps*i_frame
        
def apply_trajectory(origin, positions):
    """Show the indentor and key it at origin + positions[i] (mm) on frame i + 1."""
    indentor = bpy.data.objects.get("Indentor")
    if indentor is None:
        raise RuntimeError("the scene has no 'Indentor' object; render indentor runs with "
                           "blender_files/v6/exp_setup/indentation.blend")
    for i, p in enumerate(positions):
        indentor.location = (origin.x + p[0], origin.y + p[1], origin.z + p[2])
        indentor.keyframe_insert(data_path="location", frame=i + 1)
    # One key per frame; CONSTANT stops Blender easing between them.
    for fcurve in indentor.animation_data.action.fcurves:
        for keyframe in fcurve.keyframe_points:
            keyframe.interpolation = 'CONSTANT'
    indentor.hide_render = False


def load_objs(blend_path):

    with bpy.data.libraries.load(str(blend_path), link=False) as (data_from, data_to):
        data_to.objects = data_from.objects

    for obj in data_to.objects:
        if obj is not None:
            bpy.context.collection.objects.link(obj)

def filter_depth(depth, min_depth=DEPTH_MIN_MM, max_depth=DEPTH_MAX_MM):
    # Limits and their reasons: depth_range.py.
    bg_mask_max_depth = (depth > max_depth)
    bg_mask_min_depth = (depth < min_depth)
    bg_mask = np.logical_or(bg_mask_max_depth, bg_mask_min_depth)
    depth[bg_mask] = 0

    return depth

def render_frames(mesh_path, output_dir, blend_path, camMatrix, obj_cam_T_list, fps, t_offset=0, cam_r=[np.pi/2,0,-np.pi/6], current_folder=1, total_folders=1, ref_rotation=[0.0,0.0,0.0], view_index=1, max_frames=None):

    bpy.context.scene.render.fps = fps

    load_objs(blend_path)

    h = get_heights(str(Path(mesh_path)))

    for object in bpy.context.scene.objects:     
        if object.name == "SpecimenAxes":
            ref_location = object.location
        if object.name == "Mass":
            target_obj = object
            
    target_obj_pose = target_obj.matrix_world.to_translation()
    spec_pose = target_obj.matrix_world.to_translation() 

    play_dough_sequence, end_frame, END_FRAME_CHANGE = render_scene(mesh_path, ref_location, ref_rotation, fps, t_offset, max_frames)

    # An indentor run (make_indentor_run.py): one trajectory row per dough frame.
    trajectory = Path(mesh_path, TRAJECTORY_FILE)
    if trajectory.is_file():
        positions = read_trajectory(trajectory)
        n_frames = len(read_mesh(Path(mesh_path, "Blender_obj")))
        if len(positions) != n_frames:
            raise RuntimeError(f"{trajectory} has {len(positions)} frames but Blender_obj has "
                               f"{n_frames}; make the run again with make_indentor_run.py")
        apply_trajectory(ref_location, positions[:max_frames])

    move_obj(target_obj, h, (ref_location.z-target_obj_pose.z), fps, t_offset)
    cyl_T = play_dough_sequence.matrix_basis.to_translation()

    threshold = 0.1 # Adjust this value based on the desired level of detail and performance requirements
    bproc.renderer.set_noise_threshold(threshold)
    bproc.renderer.toggle_light_tree(True)
    bproc.renderer.set_light_bounces(diffuse_bounces=4, glossy_bounces=4, ao_bounces_render=None, max_bounces=12, transmission_bounces=12, transparent_max_bounces=8, volume_bounces=None)

    print(f"\033[92mRendering folder : {Path(mesh_path)}\033[0m")
    print(f"\033[92mProgress: {current_folder}/{total_folders}\033[0m")
    
    # Enable outputs once; distance (antialiasing=False) internally enables depth,
    # so calling enable_depth_output separately would error.

    # Snapshot the animation frame range set by render_scene/move_obj.
    anim_frame_start = bpy.context.scene.frame_start
    anim_frame_end = bpy.context.scene.frame_end

    # view_<n> is the 1-based z-rotation, matching smearFEM.jl's write_2d_data,
    # so the FEM contours in view_<n>/contour_data describe the same specimen
    # orientation. Cameras are the second axis, cam_<idx>, which is the layout
    # h5_to_rosbag expects (topics /zed_NNN/...).
    rgb_dir = Path(output_dir, f"view_{view_index}", "rgb_input")
    # Wipe the whole previous render: post-processing globs every cam_*, so a
    # stale camera dir (old cam_00 naming, or a run with more cameras) would be
    # mixed into the videos and the bag.
    if rgb_dir.exists():
        shutil.rmtree(rgb_dir)

    cam_rotations = []
    for idx, obj_cam_t_ in enumerate(obj_cam_T_list):
        print(f"\033[94mRendering camera {idx+1}/{len(obj_cam_T_list)}\033[0m")
        cam_dir = Path(rgb_dir, f"cam_{idx:03d}")
        # Clear only camera keyframes so the mesh animation is untouched.
        cam_ob = bpy.context.scene.camera
        if cam_ob.animation_data:
            cam_ob.animation_data_clear()

        # Restore animation frame range before add_camera_pose, which increments frame_end.
        bpy.context.scene.frame_start = anim_frame_start
        bpy.context.scene.frame_end = anim_frame_end

        # A single camera keyframe → Blender holds it constant across all animation frames.
        rot_mat = set_camera(camMatrix, np.array(obj_cam_t_), np.array(cyl_T), h[0])
        cam_rotations.append(rot_mat.tolist())

        # Each call re-registers the same "colors" key and temp path, so BlenderProc
        # prints "Detected output entries with duplicate keys and paths" from the
        # second camera on. Harmless: the identical entry is just kept.
        data = bproc.renderer.render()
        if "distance" in data:
            # Raw distance is unused downstream and ~90% of each frame's size.
            data["depth"] = [filter_depth(d) for d in bproc.postprocessing.dist2depth(data.pop("distance"))]
        bproc.writer.write_hdf5(cam_dir, data)
        for f in sorted(cam_dir.glob("*.hdf5")):
            if f.stem.isdigit():
                f.rename(f.with_name(f"{int(f.stem):04d}.hdf5"))

    bproc.clean_up()

    return END_FRAME_CHANGE, end_frame, np.array(cyl_T), h[0], cam_rotations

def set_camera(camMatrix, camPosition, doughPosition, doughHeight):

    
    poi = doughPosition + np.array([0,0,doughHeight/2])
    print(f"\033[94mSetting camera at {camPosition} looking at {poi}\033[0m")
    cam_position = camPosition + doughPosition

    rotation_matrix = bproc.camera.rotation_from_forward_vec((poi - cam_position).flatten())

    camPose = bproc.math.build_transformation_mat(np.reshape(cam_position, (3, )), rotation_matrix)
    bproc.camera.set_intrinsics_from_K_matrix(K=camMatrix,image_width=2048,image_height=1536)
    bproc.camera.add_camera_pose(camPose)
    return rotation_matrix  # 3×3 Blender cam-to-world rotation (used for TF in rosbag)

def main():

    # Defaults to the first NVIDIA GPU; setdefault means an externally set
    # CUDA_VISIBLE_DEVICES still wins, e.g. CUDA_VISIBLE_DEVICES=1 blenderproc run ...
    os.environ.setdefault('CUDA_VISIBLE_DEVICES', '0')
    parser = argparse.ArgumentParser()
    parser.add_argument('--mesh_path', type=str, required=True, help='Path to the mesh files')
    parser.add_argument('--output_dir', type=str, required=True, help='Output directory for rendered data')
    parser.add_argument('--blend_path', type=str, required=True, help='Path to the Blender file')
    parser.add_argument('--current_folder', type=int, default=1, help='Current folder index for rendering')
    parser.add_argument('--total_folders', type=int, default=1, help='Total number of folders to render')
    parser.add_argument('--depth', action='store_true', default=False, help='Whether to render depth images')
    parser.add_argument('--max_time', type=float, default=None,
                        help='Render only the first max_time seconds of the simulation (default: all)')
    args = parser.parse_args()

 
    bproc.init()
    if args.depth:
        bproc.renderer.enable_distance_output(activate_antialiasing=False)

    data = read_file_auto(Path(args.mesh_path,'sim_params'))
    camera_pose_list = []

    t_offset = 0

    camMatrix = data['camera_matrix']
    num_cameras = data.get("num_cameras", 1)
    z_rotations = data.get("z_angle_list", [0.0])
    if Path(args.mesh_path, TRAJECTORY_FILE).is_file() and list(z_rotations) != [0.0]:
        # The trajectory is not rotated with the specimen.
        raise ValueError(f"an indentor run needs z_angle_list [0.0], not {z_rotations}")

    for i in range(num_cameras):
        key = f'obj_pose_{i+1}'
        if key in data:
            pose = np.array(data[key])
        else:
            pose = np.array(data["obj_pose"])
        cam_t = np.reshape(pose, (1, 3))
        camera_pose_list.append(cam_t)

    fps = data['time_steps']
    # One .obj per FE step of time_steps seconds, so max_time / time_steps frames.
    max_frames = None if args.max_time is None else int(round(args.max_time / fps))
    if max_frames is not None:
        print(f"\033[93m--max_time {args.max_time} s: rendering the first {max_frames} frames\033[0m")
    cam_matrix = np.reshape(np.array(camMatrix), (3,3))

    # cam_matrix.T: the Julia simulation exports K in column-major  (Fortran) order,
    # so the stored 3×3 is K transposed; we transpose again to recover the proper K.

    # view_<n> is the 1-based z-rotation; cameras are the inner cam_<idx> axis.
    for iz_rot, z_rot in enumerate(z_rotations):
        ref_rotation = np.array([0.0, 0.0, math.radians(z_rot)])
        END_FRAME_CHANGE, end_frame, cyl_T, h0, cam_rotations = render_frames(args.mesh_path, args.output_dir, args.blend_path, cam_matrix.T, camera_pose_list, int(1), t_offset, current_folder=args.current_folder, total_folders=args.total_folders, ref_rotation=ref_rotation, view_index=iz_rot+1, max_frames=max_frames)

        if END_FRAME_CHANGE:
            data["simulation_time"] = (end_frame-1)*fps
        data["cyl_T"]          = cyl_T.tolist()
        data["h0"]             = float(h0)
        # One 3x3 Blender cam-to-world rotation per camera, in cam_* order. The
        # rig does not move between z-rotations, so these are shared by all views.
        data["cam_rotations"]  = cam_rotations
        write_json(data, Path(args.mesh_path,'sim_params.json'))

if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        # Print the exception message, file and line number, and full traceback to help debugging
        tb = sys.exc_info()[2]
        if tb is not None:
            last = traceback.extract_tb(tb)[-1]
            print(f"An error occurred: {e} (File \"{last.filename}\", line {last.lineno})")
        else:
            print(f"An error occurred: {e}")
        # Re-raise so `blenderproc run` exits non-zero and renderer.py counts the
        # failure; under `blenderproc debug` the UI stays open.
        raise
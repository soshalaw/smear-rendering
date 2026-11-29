"""Post-processing of rendered frames: videos and the synthetic ROS 2 bag.

renderer.py calls these after each BlenderProc render. Also usable on its own:

    python postprocess.py --mode h5    --src <cam_NNN dir>   # rgb_input.mp4
    python postprocess.py --mode depth --src <cam_NNN dir>   # depth.mp4, depth_color.mp4
"""
import argparse
import sys
from pathlib import Path
from typing import Union

import cv2 as cv
import h5py
import numpy as np

# This folder, so the sibling module imports however the script is started.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from depth_range import DEPTH_MIN_MM, DEPTH_MAX_MM

# The probe's TF frame that smearPerception reads (bag_topics.json, objects.probe).
INDENTOR_FRAME = "indentor"


def _make_writer(path: Path, size, fps: int = 10, is_color: bool = True) -> cv.VideoWriter:
    return cv.VideoWriter(str(path), cv.VideoWriter_fourcc(*'mp4v'), fps, size, isColor=is_color)



def _colorize_depth(depth: np.ndarray, min_d: float, max_d: float):
    """Normalise depth and return (grayscale uint8, BGR colormap uint8)."""
    bg_mask = np.logical_or(np.logical_or(depth > max_d, depth < min_d), ~np.isfinite(depth))
    depth_safe = np.where(np.isfinite(depth), depth, max_d)
    norm = ((np.clip(depth_safe, min_d, max_d).astype(np.float32) - min_d) / (max_d - min_d) * 255).astype(np.uint8)
    norm[bg_mask] = 255
    gray = 255 - norm
    color = cv.applyColorMap(gray, cv.COLORMAP_JET)
    return gray, color


def h5_to_vid(src: Union[str, Path], dst: Union[str, Path]):
    img_path = sorted(Path(src).glob("*.hdf5"))
    if not img_path:
        print(f"h5_to_vid: no .hdf5 frames in {src}, skipping.")
        return

    # Written frame by frame: holding a whole sequence in RAM does not fit for
    # long runs (~9 MB per frame).
    out = None
    for path in img_path:
        print(path)
        with h5py.File(path, 'r') as file:
            colors = np.array(file["colors"])
        if out is None:
            height, width, _ = colors.shape
            out = _make_writer(Path(dst, "rgb_input.mp4"), (width, height))
        out.write(cv.cvtColor(colors, cv.COLOR_RGB2BGR))
    out.release()


def h5_to_depth(src, dst):
    """Write depth.mp4 / depth_color.mp4 from the frames in src.

    Returns False, having written nothing, when the frames carry no "depth"
    dataset -- what render_data.py produces when it runs without --depth.
    """
    img_path = sorted(Path(src).glob("*.hdf5"))
    if not img_path:
        print(f"h5_to_depth: no .hdf5 frames in {src}, skipping.")
        return False
    # Every frame of a run comes from the same render call, so the first one
    # settles whether depth was enabled for the whole directory.
    with h5py.File(img_path[0], 'r') as file:
        if "depth" not in file:
            print(f"h5_to_depth: {img_path[0].name} holds no 'depth' dataset "
                  f"(rendered without --depth); skipping depth videos.")
            return False

    out = out_color = None
    for path in img_path:
        print(path)
        with h5py.File(path, 'r') as file:
            # The first frame having depth does not guarantee the rest do: a
            # re-render leaves stale frames from an earlier, differently
            # configured run in the same directory.
            if "depth" not in file:
                print(f"h5_to_depth: {path.name} holds no 'depth' dataset while "
                      f"{img_path[0].name} does -- {src} mixes frames from "
                      f"different runs. Clear it and re-render; skipping depth videos.")
                if out is not None:
                    out.release()
                    out_color.release()
                return False
            depth = np.array(file["depth"])
        print(np.min(depth), np.max(depth))
        # color is already BGR, which is what the writer expects.
        gray, color = _colorize_depth(depth, DEPTH_MIN_MM, DEPTH_MAX_MM)
        if out is None:
            height, width = gray.shape
            out = _make_writer(Path(dst) / "depth.mp4", (width, height), is_color=False)
            out_color = _make_writer(Path(dst) / "depth_color.mp4", (width, height))
        out.write(gray)
        out_color.write(color)
    out.release()
    out_color.release()
    return True


def h5_to_rosbag(output_dir, dst, camera_matrix, fps=10, t0_ns=None, camera_poses=None, camera_quats=None,
                 indentor_positions=None):
    """Write all cam_* subdirectories into a single ROS 2 bag, in the real ZED layout.

    Written with `rosbags` (pure Python), so no ROS install or sourced setup.bash
    is needed; messages use the ROS 2 Kilted definitions, the distro installed
    for playback.

    All cameras share the same per-frame timestamp (synchronized multi-camera rig):
      timestamp(frame i) = t0_ns + i * (1e9 / fps)

    Same topics, encodings and frame ids as the real capture node
    (zed_multi_capture), with the camera directory cam_NNN as camera zed_NNN:
      /zed_NNN/left/image_raw    bgra8
      /zed_NNN/depth/image_raw   32FC1 [m], 0 where filter_depth removed it
      /zed_NNN/left/camera_info  K of the render (same for colour and depth)
      frame_id                   zed_NNN_left_camera_frame
    Plus /tf_static (world -> zed_NNN_left_camera_frame, one per camera), which
    real bags lack until the cameras are calibrated. With indentor_positions,
    also /tf: world -> indentor at every frame's timestamp, as real bags carry the
    probe from OptiTrack.

    Args:
        output_dir: root directory containing cam_000/, cam_001/, ... subdirs
        dst: output bag path (directory created by the writer; must not exist)
        camera_matrix: 3x3 intrinsic matrix (same for all cameras)
        fps: frame rate used to space timestamps
        t0_ns: base timestamp in nanoseconds; defaults to current wall-clock time
        camera_poses: list of (3,) arrays — position of each camera relative to
                      the object origin (cam_t from sim_params), same order as
                      cam_000, cam_001, ... Written as /tf_static transforms.
        camera_quats: list of [x, y, z, w] quaternions, same order as camera_poses.
        indentor_positions: (N, 3) indentor centre in the world, mm, one row per
                      frame from frame 0; extra rows (a --max_time render) are
                      ignored, too few raise.
    """
    import time
    from rosbags.interfaces import (Qos, QosDurability, QosHistory, QosLiveliness,
                                    QosReliability, QosTime)
    from rosbags.rosbag2 import Writer
    from rosbags.typesys import Stores, get_typestore

    cam_dirs = sorted(Path(output_dir).glob("cam_*"))
    if not cam_dirs:
        raise ValueError(f"No cam_* directories found in {output_dir}")

    # The bag carries depth images, so every frame needs a "depth" dataset. Check before opening the writer: renderer.py gates this
    # call on h5_to_depth, but a direct caller would otherwise only find out
    # mid-write, as an opaque h5py KeyError, with a half-written bag on disk.
    for cam_dir in cam_dirs:
        for f in sorted(cam_dir.glob("*.hdf5")):
            with h5py.File(f, "r") as fh:
                if "depth" not in fh:
                    raise ValueError(
                        f"{f} holds no 'depth' dataset, so no rosbag can be written. "
                        f"Re-render that directory with --depth (renderer.py defaults "
                        f"to RGB-only), and clear it first if it mixes runs."
                    )

    cam_files  = {d: sorted(d.glob("*.hdf5")) for d in cam_dirs}
    num_frames = max(len(v) for v in cam_files.values())
    if indentor_positions is not None:
        indentor_positions = np.asarray(indentor_positions, dtype=np.float64)
        if len(indentor_positions) < num_frames:
            raise ValueError(f"{len(indentor_positions)} indentor positions for {num_frames} frames")

    K = np.array(camera_matrix, dtype=np.float64)
    fx, fy = K[0, 0], K[1, 1]
    cx, cy = K[0, 2], K[1, 2]
    dt_ns  = int(1e9 / fps)

    if t0_ns is None:
        t0_ns = time.time_ns()

    ts = get_typestore(Stores.ROS2_KILTED)
    T = ts.types
    Header, Time = T["std_msgs/msg/Header"], T["builtin_interfaces/msg/Time"]
    Image, CameraInfo = T["sensor_msgs/msg/Image"], T["sensor_msgs/msg/CameraInfo"]
    RegionOfInterest = T["sensor_msgs/msg/RegionOfInterest"]
    TransformStamped, Transform = T["geometry_msgs/msg/TransformStamped"], T["geometry_msgs/msg/Transform"]
    Vector3, Quaternion = T["geometry_msgs/msg/Vector3"], T["geometry_msgs/msg/Quaternion"]
    TFMessage = T["tf2_msgs/msg/TFMessage"]

    def stamp(t_ns):
        return Time(sec=t_ns // int(1e9), nanosec=t_ns % int(1e9))

    # /tf_static requires TRANSIENT_LOCAL so late subscribers still receive it;
    # deadline/lifespan/lease at their maximum mean "infinite".
    infinite = QosTime(sec=9223372036, nsec=854775807)
    tf_static_qos = Qos(history=QosHistory.KEEP_LAST, depth=1,
                        reliability=QosReliability.RELIABLE,
                        durability=QosDurability.TRANSIENT_LOCAL,
                        deadline=infinite, lifespan=infinite,
                        liveliness=QosLiveliness.AUTOMATIC,
                        liveliness_lease_duration=infinite,
                        avoid_ros_namespace_conventions=False)

    # cam_NNN directory -> zed_NNN camera, named like the real zed_<serial>.
    names = {d: "zed_" + d.name.removeprefix("cam_") for d in cam_dirs}
    frame_ids = {d: f"{names[d]}_left_camera_frame" for d in cam_dirs}

    with Writer(dst, version=9) as writer:
        tf_conn = writer.add_connection("/tf_static", TFMessage.__msgtype__, typestore=ts,
                                        offered_qos_profiles=[tf_static_qos])
        tf_dynamic_conn = (writer.add_connection("/tf", TFMessage.__msgtype__, typestore=ts)
                           if indentor_positions is not None else None)
        conns = {}
        for cam_dir in cam_dirs:
            conns[cam_dir] = {
                key: writer.add_connection(f"/{names[cam_dir]}/{key}", msg.__msgtype__, typestore=ts)
                for key, msg in (("left/image_raw", Image), ("depth/image_raw", Image),
                                 ("left/camera_info", CameraInfo))
            }

        # /tf_static: one transform per camera at t0 (parent=world, child=camera frame)
        if camera_poses is not None:
            tf_header  = Header(stamp=stamp(t0_ns), frame_id="world")
            transforms = []
            quats = camera_quats if camera_quats is not None else [None] * len(cam_dirs)
            for cam_dir, pose, quat in zip(cam_dirs, camera_poses, quats):
                t = np.array(pose, dtype=np.float64).flatten() * 1e-3  # mm → m
                # [x, y, z, w]; identity when no rotation is known
                q = np.array(quat, dtype=np.float64).flatten() if quat is not None else [0.0, 0.0, 0.0, 1.0]
                transforms.append(TransformStamped(
                    header=tf_header, child_frame_id=frame_ids[cam_dir],
                    transform=Transform(
                        translation=Vector3(x=float(t[0]), y=float(t[1]), z=float(t[2])),
                        rotation=Quaternion(x=float(q[0]), y=float(q[1]), z=float(q[2]), w=float(q[3])))))
            writer.write(tf_conn, t0_ns,
                         ts.serialize_cdr(TFMessage(transforms=transforms), TFMessage.__msgtype__))

        for frame_idx in range(num_frames):
            ts_ns = t0_ns + frame_idx * dt_ns

            if tf_dynamic_conn is not None:
                t = indentor_positions[frame_idx] * 1e-3  # mm → m
                indentor_tf = TransformStamped(
                    header=Header(stamp=stamp(ts_ns), frame_id="world"),
                    child_frame_id=INDENTOR_FRAME,
                    transform=Transform(
                        translation=Vector3(x=float(t[0]), y=float(t[1]), z=float(t[2])),
                        rotation=Quaternion(x=0.0, y=0.0, z=0.0, w=1.0)))
                writer.write(tf_dynamic_conn, ts_ns,
                             ts.serialize_cdr(TFMessage(transforms=[indentor_tf]), TFMessage.__msgtype__))

            for cam_dir in cam_dirs:
                files = cam_files[cam_dir]
                if frame_idx >= len(files):
                    continue

                with h5py.File(files[frame_idx], "r") as f:
                    colors = np.array(f["colors"])  # (H, W, 3) uint8
                    depth  = np.array(f["depth"])   # (H, W) float32

                H, W = depth.shape
                header = Header(stamp=stamp(ts_ns), frame_id=frame_ids[cam_dir])

                # BlenderProc stores RGB; the ZED node publishes BGRA.
                bgra = cv.cvtColor(colors, cv.COLOR_RGB2BGRA)
                color_msg = Image(header=header, height=H, width=W, encoding="bgra8",
                                  is_bigendian=0, step=W * 4, data=bgra.reshape(-1))

                depth_f = depth.astype(np.float32) * 1e-3  # mm → metres
                invalid = depth_f <= 0  # filter_depth already zeroed out-of-range pixels
                depth_f[invalid] = 0.0
                depth_msg = Image(header=header, height=H, width=W, encoding="32FC1",
                                  is_bigendian=0, step=W * 4, data=depth_f.view(np.uint8).reshape(-1))

                ci = CameraInfo(
                    header=header, height=H, width=W, distortion_model="plumb_bob",
                    d=np.zeros(5),
                    k=K.flatten(),
                    r=np.eye(3).flatten(),
                    p=np.array([fx, 0.0, cx, 0.0, 0.0, fy, cy, 0.0, 0.0, 0.0, 1.0, 0.0]),
                    binning_x=0, binning_y=0,
                    roi=RegionOfInterest(x_offset=0, y_offset=0, height=0, width=0, do_rectify=False))

                c = conns[cam_dir]
                for key, msg in (("left/image_raw", color_msg), ("depth/image_raw", depth_msg),
                                 ("left/camera_info", ci)):
                    writer.write(c[key], ts_ns, ts.serialize_cdr(msg, msg.__msgtype__))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["h5", "depth"], default="h5", help="Conversion mode")
    parser.add_argument("--src", type=str, required=True, help="Folder of BlenderProc .hdf5 frames")
    parser.add_argument("--dst", type=str, default=None, help="Output folder (defaults to src)")
    args = parser.parse_args()

    src = Path(args.src)
    dst = Path(args.dst) if args.dst else src
    if args.mode == "h5":
        h5_to_vid(src, dst)
    else:
        h5_to_depth(src, dst)


if __name__ == "__main__":
    main()

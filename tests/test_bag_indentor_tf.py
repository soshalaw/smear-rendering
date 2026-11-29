"""The indentor pose on /tf in bags written by h5_to_rosbag."""
import h5py
import numpy as np
import pytest
from rosbags.rosbag2 import Reader
from rosbags.typesys import Stores, get_typestore

from postprocess import h5_to_rosbag

T0_NS = 10**9
FPS = 10
FRAMES = 3
K = np.array([[100.0, 0.0, 2.0], [0.0, 100.0, 2.0], [0.0, 0.0, 1.0]])


@pytest.fixture
def rgb_dir(tmp_path):
    """Two cameras, three tiny frames each, in BlenderProc's layout."""
    rgb = tmp_path / "rgb_input"
    for cam in ("cam_000", "cam_001"):
        (rgb / cam).mkdir(parents=True)
        for i in range(FRAMES):
            with h5py.File(rgb / cam / f"{i:04d}.hdf5", "w") as f:
                f["colors"] = np.full((4, 4, 3), 100, dtype=np.uint8)
                f["depth"] = np.full((4, 4), 400.0, dtype=np.float32)
    return rgb


def write_bag(rgb_dir, dst, positions):
    h5_to_rosbag(rgb_dir, dst, K, fps=FPS, t0_ns=T0_NS,
                 camera_poses=[[300.0, 0.0, 100.0], [0.0, 300.0, 10.0]],
                 indentor_positions=positions)


def read_topic(bag, topic):
    """(bag timestamp, message) pairs of one topic."""
    typestore = get_typestore(Stores.ROS2_KILTED)
    with Reader(bag) as reader:
        conns = [c for c in reader.connections if c.topic == topic]
        return [(t, typestore.deserialize_cdr(raw, c.msgtype))
                for c, t, raw in reader.messages(connections=conns)]


def bag_topics(bag):
    with Reader(bag) as reader:
        return {c.topic for c in reader.connections}


def test_tf_per_frame(rgb_dir, tmp_path):
    positions = np.array([[90.0, 0.0, 64.7], [90.0, 0.0, 63.7], [90.0, 0.0, 62.7]])
    write_bag(rgb_dir, tmp_path / "bag", positions)

    tf = read_topic(tmp_path / "bag", "/tf")
    image_stamps = [t for t, _ in read_topic(tmp_path / "bag", "/zed_000/left/image_raw")]
    assert len(tf) == FRAMES
    assert [t for t, _ in tf] == image_stamps == [T0_NS + i * 10**8 for i in range(FRAMES)]
    for (t, msg), p in zip(tf, positions):
        (tr,) = msg.transforms
        assert tr.header.frame_id == "world"
        assert tr.child_frame_id == "indentor"
        assert tr.header.stamp.sec * 10**9 + tr.header.stamp.nanosec == t
        v, q = tr.transform.translation, tr.transform.rotation
        np.testing.assert_allclose([v.x, v.y, v.z], p / 1000.0, atol=1e-12)
        assert (q.x, q.y, q.z, q.w) == (0.0, 0.0, 0.0, 1.0)


def test_no_tf_without_positions(rgb_dir, tmp_path):
    write_bag(rgb_dir, tmp_path / "bag", None)
    assert "/tf" not in bag_topics(tmp_path / "bag")
    assert "/tf_static" in bag_topics(tmp_path / "bag")


def test_too_few_positions_raises(rgb_dir, tmp_path):
    with pytest.raises(ValueError, match="indentor"):
        write_bag(rgb_dir, tmp_path / "bag", np.zeros((FRAMES - 1, 3)))
    assert not (tmp_path / "bag").exists()


def test_more_positions_than_frames_uses_first(rgb_dir, tmp_path):
    positions = np.arange(15, dtype=float).reshape(5, 3)
    write_bag(rgb_dir, tmp_path / "bag", positions)
    tf = read_topic(tmp_path / "bag", "/tf")
    got = [[m.transforms[0].transform.translation.x * 1000.0] for _, m in tf]
    np.testing.assert_allclose(got, positions[:FRAMES, :1], atol=1e-9)

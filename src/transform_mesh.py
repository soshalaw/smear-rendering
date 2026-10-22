"""Rotate and re-origin the legacy mesh3D_*.vtk series of a simulation dataset.

Applies (x, y, z) -> (z, y, XMAX - x): a +90 degree rotation about +y, followed
by a translation putting the origin on the mesh's bottom surface. Afterwards the
stretch axis runs along +z, the mesh sits on the z = 0 plane, and the free end
descends towards it over the series.

Pure numpy, so unlike create_obj.py this runs in the smear_blender env, not pvpython.

    python transform_mesh.py --data_dir <root of simulation data>

Each <root>/*/data directory is transformed in turn, rewriting its mesh files in
place. Files are edited in place with no backup, so pass --dry_run first to see
what would be touched. flow/ files are left alone: they hold a 2D axisymmetric
slice plus vector fields, which this transform is not written to handle.
"""

import argparse
from pathlib import Path
import os

import numpy as np

# Input mesh series, e.g. mesh3D_0000.vtk. Matches create_obj.py.
VTK_PATTERN = 'mesh3D_*.vtk'

# Legacy binary VTK is always big-endian; these files store points as float32.
POINT_DTYPE = '>f4'

# Corner-node decomposition of a hexahedron into 5 tetrahedra, used to check
# that the transform left every element right-handed.
HEX_TETS = ((0, 1, 3, 4), (1, 2, 3, 6), (1, 4, 5, 6), (3, 4, 6, 7), (1, 3, 4, 6))

# Largest coordinate error tolerated from the float32 round-off of the shift.
# One ULP at this magnitude is ~3.8e-6; anything beyond that means a real bug.
MAX_ROUNDOFF = 1e-5


def find_vtk_dir(data_dir):
    """Locate the VTK input directory inside a dataset's data/ directory.

    Matched case-insensitively: the name is spelled both 'vtkFiles' and
    'vtkFIles' across existing datasets, and Linux tells those apart.

    Args:
        data_dir: A dataset's data/ directory.

    Returns:
        Path to the VTK directory.

    Raises:
        FileNotFoundError: If no such directory exists.
    """
    base = Path(data_dir)
    for child in sorted(base.iterdir()) if base.is_dir() else []:
        if child.is_dir() and child.name.lower() == 'vtkfiles':
            return child
    raise FileNotFoundError(f"No vtkFiles/ directory under {base}")


def find_vtk_series(data_dir, pattern=VTK_PATTERN):
    """Return the VTK mesh series under data_dir, in frame order.

    Args:
        data_dir: A dataset's data/ directory.
        pattern: Glob for the mesh series.

    Returns:
        List of Paths, sorted by the numeric part of each filename.

    Raises:
        FileNotFoundError: If the pattern matches nothing.
    """
    vtk_dir = find_vtk_dir(data_dir)
    files = sorted(
        vtk_dir.glob(pattern),
        key=lambda p: int(''.join(filter(str.isdigit, p.stem)) or 0),
    )
    if not files:
        raise FileNotFoundError(f"No files matching {pattern} in {vtk_dir}")
    return files


def locate_points(raw):
    """Find the POINTS block in a legacy binary VTK file.

    Args:
        raw: Full file contents as bytes.

    Returns:
        Tuple of (point count, byte offset of the block, block length in bytes).

    Raises:
        ValueError: If the points are not stored as float.
    """
    start = raw.index(b'\nPOINTS ') + 1
    end = raw.index(b'\n', start)
    tokens = raw[start:end].split()
    if tokens[2] != b'float':
        raise ValueError(f"Expected float POINTS, found {tokens[2]!r}")
    count = int(tokens[1])
    return count, end + 1, count * 3 * 4


def read_points(raw):
    """Return the POINTS block of a legacy binary VTK file as an (n, 3) array."""
    count, offset, _ = locate_points(raw)
    return np.frombuffer(raw, dtype=POINT_DTYPE, count=count * 3,
                         offset=offset).reshape(count, 3)


def read_hex_corners(raw):
    """Return the 8 corner node indices of every cell, as an (n_cells, 8) array.

    The meshes are 27-node triquadratic hexahedra (VTK cell type 29); the first
    8 entries of each cell are its corners, which is all the volume check needs.
    """
    start = raw.index(b'\nCELLS ') + 1
    end = raw.index(b'\n', start)
    n_cells, size = (int(t) for t in raw[start:end].split()[1:3])
    cells = np.frombuffer(raw, dtype='>i4', count=size,
                          offset=end + 1).reshape(n_cells, size // n_cells)
    return cells[:, 1:9]


def signed_volumes(points, corners):
    """Return the signed volume of every hexahedral cell.

    A negative value means the element has been turned inside out, which is what
    separates a rotation from a reflection. Reflections are silent in the bounds
    but break FEM use and surface normals downstream.

    Args:
        points: (n_points, 3) node coordinates.
        corners: (n_cells, 8) corner indices from read_hex_corners.

    Returns:
        (n_cells,) array of signed volumes.
    """
    hexes = points[corners]
    volumes = np.zeros(len(corners))
    for a, b, c, d in HEX_TETS:
        volumes += np.einsum(
            'ij,ij->i',
            np.cross(hexes[:, b] - hexes[:, a], hexes[:, c] - hexes[:, a]),
            hexes[:, d] - hexes[:, a],
        ) / 6.0
    return volumes


def find_stationary_face(files):
    """Return the x coordinate of the fixed face the mesh is anchored to.

    The mesh is stretched along x with one end clamped, so that end holds the
    same x in every frame while the free end travels inward. That constant is
    the shift needed to bring the origin onto the bottom surface.

    Deriving it per dataset rather than hardcoding keeps a series with different
    geometry from being silently mis-shifted; the caller gets an error instead.

    Args:
        files: The mesh series, in frame order.

    Returns:
        Tuple of (fixed x coordinate, min free-end x, max free-end x).

    Raises:
        ValueError: If no single x is constant across the series, or the series
            is not in the untransformed frame this transform expects.
    """
    highs, lows = [], []
    for path in files:
        points = read_points(path.read_bytes())
        highs.append(float(points[:, 0].max()))
        lows.append(float(points[:, 0].min()))

    fixed = np.unique(np.round(highs, 6))
    if len(fixed) != 1:
        raise ValueError(
            f"x_max varies across the series ({fixed[:5]}...); cannot identify "
            f"a stationary face to put the origin on"
        )
    if min(lows) < -1e-6:
        raise ValueError(
            f"x reaches {min(lows):.4f}; series does not look like the "
            f"untransformed frame this transform expects (was it already run?)"
        )
    # The exact value, not the rounded one: x_fixed - x must be exactly 0 on the
    # face, and a 6-decimal rounding of a float32 generally misses it.
    return highs[0], min(lows), max(lows)


def transform_points(raw, x_fixed):
    """Apply the transform to the POINTS block, leaving all other bytes intact.

    Args:
        raw: Full file contents as bytes.
        x_fixed: The stationary face's x coordinate, from find_stationary_face.

    Returns:
        Tuple of (new file contents, points before, points after).
    """
    _, offset, length = locate_points(raw)
    before = read_points(raw)

    after = np.empty_like(before)
    after[:, 0] = before[:, 2]
    after[:, 1] = before[:, 1]
    # float64 for the subtraction so the only rounding is the final cast back.
    after[:, 2] = (x_fixed - before[:, 0].astype(np.float64)).astype(POINT_DTYPE)

    return raw[:offset] + after.tobytes() + raw[offset + length:], before, after


def transform_file(path, x_fixed):
    """Transform one mesh file in place, verifying the result before it lands.

    Written to a temp file and renamed, so an interrupted run cannot leave a
    half-written mesh behind.

    Args:
        path: The mesh file to rewrite.
        x_fixed: The stationary face's x coordinate.

    Returns:
        The largest coordinate round-off introduced, for reporting.

    Raises:
        AssertionError: If the rewrite disturbed anything outside the POINTS
            block, the rotation was inexact, or the bottom face missed z = 0.
    """
    raw = path.read_bytes()
    _, offset, length = locate_points(raw)
    new, before, after = transform_points(raw, x_fixed)

    assert len(new) == len(raw), f"{path}: file length changed"
    assert new[:offset] == raw[:offset], f"{path}: header changed"
    assert new[offset + length:] == raw[offset + length:], f"{path}: topology changed"

    # The rotation is a permutation with a sign flip, so it must be bit-exact;
    # only the translated axis is allowed to round.
    assert np.array_equal(after[:, 0], before[:, 2]), f"{path}: x not exact"
    assert np.array_equal(after[:, 1], before[:, 1]), f"{path}: y not exact"

    roundoff = np.abs(
        after[:, 2].astype(np.float64)
        - (x_fixed - before[:, 0].astype(np.float64))
    ).max()
    assert roundoff < MAX_ROUNDOFF, f"{path}: shift off by {roundoff}"

    on_face = np.isclose(before[:, 0], x_fixed, atol=1e-4)
    assert np.all(after[:, 2][on_face] == 0.0), f"{path}: bottom face missed z=0"

    tmp = path.with_suffix(path.suffix + '.tmp')
    with open(tmp, 'wb') as handle:
        handle.write(new)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)
    return float(roundoff)


def verify_series(files):
    """Re-read a transformed series and report whether it came out sound.

    Args:
        files: The mesh series, in frame order.

    Returns:
        Tuple of (unique z minima, min z max, max z max, negative-volume count).
    """
    corners = None
    negative = 0
    z_min, z_max = [], []
    for path in files:
        raw = path.read_bytes()
        points = read_points(raw).astype(np.float64)
        if corners is None:
            corners = read_hex_corners(raw)
        negative += int((signed_volumes(points, corners) < 0).sum())
        z_min.append(points[:, 2].min())
        z_max.append(points[:, 2].max())
    return np.unique(z_min), min(z_max), max(z_max), negative


def transform_dataset(data_dir, dry_run=False):
    """Transform the mesh series of one dataset in place.

    Args:
        data_dir: A dataset's data/ directory.
        dry_run: If True, report what would be done and change nothing.
    """
    files = find_vtk_series(data_dir)
    x_fixed, free_min, free_max = find_stationary_face(files)
    print(f'  {len(files)} mesh files, fixed face x={x_fixed}, '
          f'free end x={free_min:.4f}..{free_max:.4f}')
    if dry_run:
        print('  Dry run: nothing written')
        return

    worst = 0.0
    for done, path in enumerate(files, start=1):
        worst = max(worst, transform_file(path, x_fixed))
        if done % 200 == 0:
            print(f'    ...{done}/{len(files)}', flush=True)

    z_min, z_max_lo, z_max_hi, negative = verify_series(files)
    print(f'  Done: z_min={z_min}, z_max={z_max_lo:.4f}..{z_max_hi:.4f}, '
          f'inverted cells={negative}, worst round-off={worst:.3e}')
    if len(z_min) != 1 or z_min[0] != 0.0:
        print(f'  WARNING: bottom surface is not flat on z=0 ({z_min})')
    if negative:
        print(f'  WARNING: {negative} cells came out inverted')


def main():
    """Transform every <data_dir>/*/data dataset in place."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--data_dir', required=True,
                        help='Root directory of simulation data')
    parser.add_argument('--dry_run', action='store_true', default=False,
                        help='Report what would change without writing')
    args = parser.parse_args()

    for path in sorted(Path(args.data_dir).glob('*')):
        if not path.is_dir():
            continue
        data_dir = Path(path, 'data')
        if not data_dir.is_dir():
            print(f'Skipping (no data/): {path}')
            continue

        print(f'Processing directory: {data_dir}')
        try:
            transform_dataset(data_dir, args.dry_run)
        except (FileNotFoundError, ValueError) as e:
            print(f'  Skipping: {e}')


if __name__ == '__main__':
    try:
        main()
    except Exception as e:
        print(e)

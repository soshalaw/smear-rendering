"""Extract surfaces from ParaView simulation output and save them as .obj meshes.

Requires a ParaView install: paraview.simple is not a pip package, so run this
with ParaView's own interpreter (pvpython), not the project env.

    pvpython create_obj.py --data_dir <root of simulation data>

Each <root>/*/data directory is converted in turn, writing meshes to a
Blender_obj/ sub-directory alongside its VTK input.
"""

import argparse
import traceback
from pathlib import Path

from paraview.simple import *

# Input mesh series for the legacy .vtk path, e.g. mesh3D_0000.vtk.
VTK_PATTERN = 'mesh3D_*.vtk'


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
        List of path strings, sorted by the numeric part of each filename.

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
    return [str(f) for f in files]


def make_save_dir(data_dir):
    """Create and return the Blender_obj/ output directory for a dataset."""
    save_path = Path(data_dir, 'Blender_obj')
    save_path.mkdir(parents=True, exist_ok=True)
    return save_path


def create_obj_pvd(Filename):
    """Convert a geometry.pvd time series under Filename into .obj meshes.

    Args:
        Filename: A dataset's data/ directory, holding a VTK directory with
            geometry.pvd in it. Meshes are written to Blender_obj/.
    """
    paraview.simple._DisableFirstRenderCameraReset()

    pvd_path = Path(find_vtk_dir(Filename), 'geometry.pvd')
    if not pvd_path.is_file():
        raise FileNotFoundError(f"No geometry.pvd in {pvd_path.parent}")

    displacementpvd = PVDReader(registrationName='geometry.pvd', FileName=str(pvd_path))
    displacementpvd.CellArrays = []
    displacementpvd.PointArrays = ['u']
    displacementpvd.ColumnArrays = []

    UpdatePipeline(time=0.0, proxy=displacementpvd)

    warpByVector1 = WarpByVector(registrationName='WarpByVector1', Input=displacementpvd)
    warpByVector1.Vectors = ['POINTS', 'u']
    warpByVector1.ScaleFactor = 1.0

    UpdatePipeline(time=0.0, proxy=warpByVector1)

    extractSurface1 = ExtractSurface(registrationName='ExtractSurface1', Input=displacementpvd)
    extractSurface1.PieceInvariant = 1
    extractSurface1.NonlinearSubdivisionLevel = 0
    extractSurface1.FastMode = 0
    extractSurface1.RemoveGhostInterfaces = 1

    UpdatePipeline(time=0.0, proxy=extractSurface1)

    triangulate1 = Triangulate(registrationName='Triangulate1', Input=extractSurface1)

    UpdatePipeline(time=0.0, proxy=triangulate1)

    surfaceNormals1 = SurfaceNormals(registrationName='SurfaceNormals1', Input=triangulate1)
    surfaceNormals1.Consistency = 1
    surfaceNormals1.NonManifoldTraversal = 1
    surfaceNormals1.Splitting = 1
    surfaceNormals1.FeatureAngle = 30.0
    surfaceNormals1.FlipNormals = 0
    surfaceNormals1.ComputeCellNormals = 0
    surfaceNormals1.PieceInvariant = 1

    UpdatePipeline(time=0.0, proxy=surfaceNormals1)

    save_path = make_save_dir(Filename)

    SaveData(str(Path(save_path,'play_dough.obj')), proxy=surfaceNormals1, ChooseArraysToWrite=0,
        PointDataArrays=['Normals', 'u'],
        CellDataArrays=[],
        FieldDataArrays=[],
        VertexDataArrays=[],
        EdgeDataArrays=[],
        RowDataArrays=[],
        WriteTimeSteps=1,
        Filenamesuffix='_{:03d}',
        NumberOfIORanks=1,
        RankAssignmentMode='Contiguous',
        TextureFileName='')

def create_obj_vtk(Filename):
    """Convert a legacy mesh3D_*.vtk series under Filename into .obj meshes.

    Args:
        Filename: A dataset's data/ directory, holding a VTK directory with
            the mesh series in it. Meshes are written to Blender_obj/.
    """
    vtk_files = find_vtk_series(Filename)

    mesh3D_0000vtk = LegacyVTKReader(registrationName='mesh3D', FileNames=vtk_files)

    UpdatePipeline(time=0.0, proxy=mesh3D_0000vtk)

    extractSurface1 = ExtractSurface(registrationName='ExtractSurface1', Input=mesh3D_0000vtk)

    UpdatePipeline(time=0.0, proxy=extractSurface1)

    triangulate1 = Triangulate(registrationName='Triangulate1', Input=extractSurface1)

    UpdatePipeline(time=0.0, proxy=triangulate1)

    surfaceNormals1 = SurfaceNormals(registrationName='SurfaceNormals1', Input=triangulate1)

    UpdatePipeline(time=0.0, proxy=surfaceNormals1)

    SaveData(str(Path(make_save_dir(Filename), 'play_dough.obj')), proxy=surfaceNormals1,
        WriteTimeSteps=1,
        Filenamesuffix='_{:03d}',
        TextureFileName='')
    
def main():
    """Convert every <data_dir>/*/data dataset to .obj meshes."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--data_dir', required=True,
                        help='Root directory of simulation data')
    args = parser.parse_args()

    for path in sorted(Path(args.data_dir).glob('*')):
        if not path.is_dir():
            continue
        data_dir = Path(path, 'data')
        if not data_dir.is_dir():
            print(f'Skipping (no data/): {path}')
            continue

        # Dispatch on what the dataset actually holds: a .pvd time series or a
        # plain .vtk mesh series. Only one of the two is ever present.
        try:
            vtk_dir = find_vtk_dir(data_dir)
            print(f'Found VTK directory: {vtk_dir}')
        except FileNotFoundError as e:
            print(f'Skipping: {e}')
            continue

        print(f'Processing directory: {data_dir}')
        # One bad dataset should not stop the rest.
        try:
            if Path(vtk_dir, 'geometry.pvd').is_file():
                create_obj_pvd(data_dir)
            else:
                create_obj_vtk(data_dir)
        except Exception:
            traceback.print_exc()
            print(f'Failed: {data_dir}')

if __name__ == '__main__':
    main()

        
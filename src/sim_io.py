"""Reading and writing the simulation files the renderer uses (sim_params, h.csv).

Copied from smearPerception/src/smear_io.py (2026-10-16) so this package stands
on its own; plain json/csv/h5py, importable from Blender's bundled Python too.
"""
import csv
import json
from pathlib import Path

import h5py
import numpy as np


def read_csv(filename):
    """Read a CSV file and return a list of rows (each row is a list of strings).

    Args:
        filename: Input path string or Path.
    """
    with open(filename, mode='r') as f:
        return list(csv.reader(f))


# An indentor run's trajectory, beside sim_params.json (make_indentor_run.py).
TRAJECTORY_FILE = 'indentor_trajectory.csv'


def read_trajectory(path):
    """Indentor centre per frame from indentor_trajectory.csv, as an (N, 3) array in mm.

    Positions are relative to the specimen origin (SpecimenAxes, cyl_T); written by
    make_indentor_run.py, one row per rendered frame.
    """
    with open(path, newline='') as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError(f"{path} has no frames")
    if [int(row['frame']) for row in rows] != list(range(len(rows))):
        raise ValueError(f"{path}: the frame column must run 0..{len(rows) - 1} without gaps")
    return np.array([[float(row['x_mm']), float(row['y_mm']), float(row['z_mm'])] for row in rows])


def read_json(path):
    """Read a JSON file and return the parsed data."""
    import re
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")
    with open(path, 'r', encoding='utf-8') as f:
        text = f.read()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        # Julia writes non-standard float literals; replace them with null and retry
        # No \b before '-': there is no word boundary between ' ' and '-'.
        text = re.sub(r'-?\bInf\b', 'null', text)
        text = re.sub(r'\bNaN\b',  'null', text)
        return json.loads(text)


class _NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, bytes):
            return obj.decode('utf-8', errors='replace')
        return super().default(obj)


def write_json(data, path):
    """Write data to a JSON file (pretty-printed, UTF-8)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=4, cls=_NumpyEncoder)
    print(f"Data written to {path}")


def read_hdf5_generic(path, load_data=True, include_dataset_callback=None, flatten=False):
    """Recursively read an HDF5 file into a nested Python dict.

    Args:
        path: Path to the .hdf5 file.
        load_data: Load dataset values into memory if True; return metadata only otherwise.
        include_dataset_callback: Optional callable (h5py.Dataset) -> bool to filter datasets.
        flatten: Return a flat dict keyed by full HDF5 path instead of nested dicts.

    Returns:
        Nested dict (or flat dict when flatten=True).

    Notes:
        Julia stores arrays in column-major (Fortran) order; transpose 2-D arrays
        if downstream code assumes row-major layout.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"HDF5 file not found: {path}")

    def _decode(val):
        return val.decode('utf-8') if isinstance(val, bytes) else val

    def _meta(dset):
        return {
            'path':  dset.name,
            'shape': dset.shape,
            'dtype': str(dset.dtype),
            'attrs': {k: _decode(v) for k, v in dset.attrs.items()},
        }

    def _recurse(h5obj, out):
        out['__attrs__'] = {k: _decode(v) for k, v in h5obj.attrs.items()}
        for key, item in h5obj.items():
            if isinstance(item, h5py.Dataset):
                if include_dataset_callback and not include_dataset_callback(item):
                    continue
                if load_data:
                    try:
                        out[key] = item[()]
                    except Exception as exc:
                        out[key] = {'error': str(exc), **_meta(item)}
                else:
                    out[key] = _meta(item)
            elif isinstance(item, h5py.Group):
                out[key] = {}
                _recurse(item, out[key])

    nested = {}
    with h5py.File(path, 'r') as f:
        _recurse(f, nested)

    if not flatten:
        return nested

    flat = {}

    def _flatten(prefix, node):
        attrs = node.get('__attrs__')
        if attrs is not None:
            flat.setdefault(prefix or '/', {})['__attrs__'] = attrs
        for k, v in node.items():
            if k == '__attrs__':
                continue
            new_key = (prefix.rstrip('/') + '/' + k) if prefix else '/' + k
            if isinstance(v, dict) and not {'shape', 'dtype', 'path'}.issubset(v):
                _flatten(new_key, v)
            else:
                flat[new_key] = v

    _flatten('', nested)
    return flat


def read_jld2(path, load_data=True, include_dataset_callback=None):
    """Read a JLD2 file (HDF5-based Julia data format) into a flat Python dict.

    Args:
        path: Path to the .jld2 file.
        load_data: Load dataset values into memory if True.
        include_dataset_callback: Optional filter callable.

    Returns:
        Flat dict with top-level Julia variable names as keys.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"JLD2 file not found: {path}")

    def _deref(f, item, depth=0):
        if depth > 100:
            return item
        if isinstance(item, h5py.h5r.Reference):
            try:
                return _deref(f, f[item], depth + 1)
            except Exception:
                return item
        if isinstance(item, h5py.Dataset):
            try:
                return _deref(f, item[()], depth + 1)
            except Exception:
                return item
        if isinstance(item, np.void):
            try:
                tup = tuple(item)
                if len(tup) == 1:
                    return _deref(f, tup[0], depth + 1)
                if len(tup) == 2:
                    k, v = tup
                    if isinstance(k, bytes):
                        k = k.decode('utf-8')
                    return (k, _deref(f, v, depth + 1))
            except Exception:
                pass
            return item
        if isinstance(item, h5py.Group):
            result = {}
            for k in item.keys():
                try:
                    result[k] = _deref(f, item[k], depth + 1)
                except Exception:
                    pass
            return result or item
        if isinstance(item, np.ndarray) and item.dtype == object:
            try:
                result = {}
                for elem in item:
                    d = _deref(f, elem, depth + 1)
                    if isinstance(d, tuple) and len(d) == 2:
                        result[d[0]] = d[1]
                return result or item
            except Exception:
                return item
        return item

    with h5py.File(path, 'r') as f:
        if 'data' in f:
            result = _deref(f, f['data'][()])
            return result if isinstance(result, dict) else {'data': result}

        nested = read_hdf5_generic(
            path,
            load_data=load_data,
            include_dataset_callback=include_dataset_callback,
            flatten=True,
        )
        cleaned = {}
        for key, value in nested.items():
            if key in ('/', ) or key.startswith('/_types'):
                continue
            clean_key = key.lstrip('/').split('/')[0]
            if clean_key not in cleaned:
                cleaned[clean_key] = value
        return cleaned


def _detect_file_format(path):
    """Detect whether path is 'json' or 'jld2' by extension then content."""
    path   = Path(path)
    suffix = path.suffix.lower()
    if suffix == '.json':
        return 'json'
    if suffix == '.jld2':
        return 'jld2'
    try:
        with open(path, 'r', encoding='utf-8') as f:
            json.load(f)
        return 'json'
    except (json.JSONDecodeError, UnicodeDecodeError):
        pass
    except Exception:
        pass
    try:
        with open(path, 'rb') as f:
            # The first 8 bytes of every valid HDF5 file are this fixed signature.
            if f.read(8).startswith(b'\x89HDF\r\n\x1a\n'):
                return 'jld2'
    except Exception:
        pass
    raise ValueError(
        f"Cannot determine format for {path}. "
        "File is neither valid JSON nor has an HDF5 signature."
    )


def read_file_auto(path):
    """Auto-detect and read a .json or .jld2 file by extension or content.

    If the exact path does not exist, searches for <name>.json then <name>.jld2.

    Returns:
        dict with top-level keys from the file.
    """
    path = Path(path)
    if path.exists():
        fmt = _detect_file_format(path)
        return read_json(path) if fmt == 'json' else read_jld2(path)

    json_path = path.parent / (path.name + '.json')
    jld2_path = path.parent / (path.name + '.jld2')
    if json_path.exists():
        try:
            return read_json(json_path)
        except json.JSONDecodeError:
            pass  # truncated/corrupt .json — fall through to .jld2
    if jld2_path.exists():
        return read_jld2(jld2_path)

    raise FileNotFoundError(
        f"{path} not found. Also checked {json_path} and {jld2_path}."
    )

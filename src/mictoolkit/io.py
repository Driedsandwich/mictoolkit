"""Read microscopy arrays without converting recorded units."""

from pathlib import Path
from typing import NamedTuple, TypedDict

import h5py
import numpy as np

NPY_WARNING = "NPY provides no physical coordinates, quantity or unit; returning indices"
HDF_SUFFIXES = {".h5", ".hdf5", ".hdf"}
LENGTH_UNITS = {"m", "cm", "mm", "um", "µm", "nm", "pm", "å", "angstrom",
                "pixel", "pixels", "px"}


class Axis(TypedDict):
    name: str
    unit: str | None
    values: np.ndarray


class Loaded(NamedTuple):
    data: np.ndarray
    axes: list[Axis]
    quantity: str | None
    unit: str | None
    meta: dict


def _text(value):
    if isinstance(value, (bytes, np.bytes_)):
        return value.split(b"\0", 1)[0].decode("utf-8", errors="replace")
    return str(value) if value is not None else None


def _json_value(value):
    if isinstance(value, np.ndarray):
        return _json_value(value.tolist())
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.generic):
        scalar = value.item()
        return str(value) if isinstance(scalar, np.generic) else _json_value(scalar)
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    if isinstance(value, bytes):
        return _text(value)
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def _attrs(obj):
    internal = {"DIMENSION_LIST", "REFERENCE_LIST", "DIMENSION_LABELS", "CLASS", "NAME"}
    return {key: _json_value(value) for key, value in obj.attrs.items() if key not in internal}


def _index_axis(index, size, name=None):
    return Axis(name=name or f"dim_{index}", unit=None, values=np.arange(size))


def _nsid_channels(handle):
    channels = []

    def collect(_, obj):
        if (isinstance(obj, h5py.Dataset)
                and obj.attrs.get("CLASS") != b"DIMENSION_SCALE"
                and "data_type" in obj.attrs
                and {"quantity", "units", "pyNSID_version"} & obj.attrs.keys()):
            channels.append(obj)

    handle.visititems(collect)
    if not channels:
        raise ValueError("No NSID main datasets found")
    return sorted(channels, key=lambda dataset: dataset.name)


def _choose_channel(channels, channel):
    if channel is None:
        return channels[0]
    matches = [item for item in channels
               if channel == item.name or channel == _text(item.attrs.get("quantity"))]
    if len(matches) != 1:
        raise ValueError(f"Channel {channel!r} has {len(matches)} matches; use a path from describe()")
    return matches[0]


def _local_storage(dataset):
    if dataset.is_virtual or dataset.external:
        raise ValueError(f"External storage and virtual datasets are unsupported: {dataset.name}")


def _spatial_warning(name, unit, warnings):
    if unit is None or unit.strip().lower().replace("μ", "µ") not in LENGTH_UNITS:
        warnings.append(f"Spatial axis {name!r} records {unit!r}; expected a length or pixel unit")


def _signal_warnings(dataset):
    quantity = _text(dataset.attrs.get("quantity"))
    unit = _text(dataset.attrs.get("units"))
    warnings = []
    if not quantity:
        warnings.append("No recorded signal quantity")
    if not unit:
        warnings.append("No recorded signal unit")
    elif any(unit.count(left) != unit.count(right) for left, right in (("(", ")"), ("[", "]"))):
        warnings.append(f"Signal unit {unit!r} contains unpaired brackets or parentheses")
    if quantity and "phase" in quantity.lower():
        angular = {"deg", "degree", "degrees", "°", "rad", "radian", "radians", "mrad", "µrad"}
        if (unit or "").strip().lower().replace("μ", "µ") not in angular:
            warnings.append(f"Phase signal {quantity!r} records {unit!r}; expected an angular unit")
    return warnings


def _nsid_axes(dataset, warnings, *, read_values=True):
    axes, axis_attributes = [], []
    for index, size in enumerate(dataset.shape):
        dimension = dataset.dims[index]
        scales = dimension.values()
        if not scales:
            axes.append(Axis(name=dimension.label or f"dim_{index}", unit=None,
                             values=np.arange(size) if read_values else np.empty(0)))
            axis_attributes.append({})
            warnings.append(f"Axis {index} has no dimension scale; returning indices")
            continue
        if len(scales) > 1:
            warnings.append(f"Axis {index} has {len(scales)} scales; using {scales[0].name}")
        scale = scales[0]
        _local_storage(scale)
        name = _text(scale.attrs.get("name")) or dimension.label or scale.name.rsplit("/", 1)[-1]
        unit = _text(scale.attrs.get("units"))
        if scale.shape != (size,):
            raise ValueError(f"Invalid axis length for {scale.name}: {scale.shape}, expected {(size,)}")
        values = scale[()] if read_values else np.empty(0)
        axis_type = _text(scale.attrs.get("dimension_type"))
        if (axis_type or "").lower() == "spatial" or name.lower() in {"x", "y", "row", "col"}:
            _spatial_warning(name, unit, warnings)
        axes.append(Axis(name=name, unit=unit, values=values))
        axis_attributes.append(_attrs(scale))
    return axes, axis_attributes


def _channel_summary(dataset):
    warnings = _signal_warnings(dataset)
    _local_storage(dataset)
    axes, axis_attributes = _nsid_axes(dataset, warnings, read_values=False)
    return {
        "channel": dataset.name,
        "shape": list(dataset.shape),
        "dtype": str(dataset.dtype),
        "quantity": _text(dataset.attrs.get("quantity")),
        "unit": _text(dataset.attrs.get("units")),
        "axes": [{"name": axis["name"], "unit": axis["unit"],
                  "dimension_type": attrs.get("dimension_type")}
                 for axis, attrs in zip(axes, axis_attributes, strict=True)],
        "warnings": warnings,
    }


def _char_unit(value):
    if isinstance(value, np.ndarray):
        value = value.tobytes()
    return _text(value) or None


def _ibw(path):
    from igor2 import binarywave

    record = binarywave.load(str(path))
    wave = record["wave"]
    header = wave["wave_header"]
    data = wave["wData"]
    labels = wave.get("labels", [])
    steps = header.get("sfA", [header.get("hsA", 1)])
    offsets = header.get("sfB", [header.get("hsB", 0)])
    short_units = header.get("dimUnits", [header.get("xUnits")])
    extended = wave.get("dimension_units", b"")
    extended_sizes = wave["bin_header"].get("dimEUnitsSize", [0] * data.ndim)
    boundaries = np.concatenate(([0], np.cumsum(extended_sizes)))
    axes, label_meta, warnings = [], [], []
    for index, size in enumerate(data.shape):
        dimension_labels = [_text(item) for item in labels[index]] if index < len(labels) else []
        dimension_name = dimension_labels[0] if dimension_labels else None
        axis = _index_axis(index, size, dimension_name)
        axis["values"] = offsets[index] + steps[index] * axis["values"]
        unit = _char_unit(extended[boundaries[index]:boundaries[index + 1]])
        axis["unit"] = unit or _char_unit(short_units[index])
        if dimension_name and dimension_name.lower() in {"x", "y", "row", "col"}:
            _spatial_warning(dimension_name, axis["unit"], warnings)
        axes.append(axis)
        label_meta.append(dimension_labels[1:])
    if any(axis_labels for axis_labels in label_meta):
        warnings.append("IBW has element labels; the header unit applies to the wave as recorded, "
                        "and individual channel units may differ")
    unit = _char_unit(wave.get("data_units")) or _char_unit(header.get("dataUnits"))
    meta = {"format": "ibw", "warnings": warnings, "axis_element_labels": label_meta,
            "note": _text(wave.get("note")), "version": record["version"]}
    return Loaded(data, axes, _text(header.get("bname")), unit, meta)


def load(path, *, channel=None) -> Loaded:
    """Return (data, axes, quantity, unit, meta). NSID channel is a path or unique quantity."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix in HDF_SUFFIXES:
        with h5py.File(path, "r") as handle:
            channels = _nsid_channels(handle)
            dataset = _choose_channel(channels, channel)
            _local_storage(dataset)
            warnings = _signal_warnings(dataset)
            axes, axis_attrs = _nsid_axes(dataset, warnings)
            meta = {"format": "nsid", "channel": dataset.name,
                    "channels": [item.name for item in channels], "warnings": warnings,
                    "attributes": _attrs(dataset), "axis_attributes": axis_attrs}
            return Loaded(np.asarray(dataset[()]), axes, _text(dataset.attrs.get("quantity")),
                          _text(dataset.attrs.get("units")), meta)
    if channel is not None:
        raise ValueError("channel selection is available for NSID files")
    if suffix == ".ibw":
        return _ibw(path)
    if suffix == ".npy":
        data = np.load(path, allow_pickle=False)
        if not isinstance(data, np.ndarray):
            data.close()
            raise ValueError("Expected a single .npy array")
        axes = [_index_axis(index, size) for index, size in enumerate(data.shape)]
        return Loaded(data, axes, None, None, {"format": "npy", "warnings": [NPY_WARNING]})
    raise ValueError(f"Unsupported file extension: {suffix}")


def describe(path) -> dict:
    """List channels, shapes, recorded units and warnings without returning array payloads."""
    path = Path(path)
    if path.suffix.lower() in HDF_SUFFIXES:
        with h5py.File(path, "r") as handle:
            return {"path": str(path), "format": "nsid",
                    "channels": [_channel_summary(ds) for ds in _nsid_channels(handle)]}
    if path.suffix.lower() == ".npy":
        array = np.load(path, mmap_mode="r", allow_pickle=False)
        if not isinstance(array, np.ndarray):
            array.close()
            raise ValueError("Expected a single .npy array")
        return {"path": str(path), "format": "npy", "channels": [{
            "channel": None, "shape": list(array.shape), "dtype": str(array.dtype),
            "quantity": None, "unit": None, "warnings": [NPY_WARNING],
            "axes": [{"name": f"dim_{index}", "unit": None} for index in range(array.ndim)],
        }]}
    loaded = load(path)
    return {"path": str(path), "format": loaded.meta["format"], "channels": [{
        "channel": None, "shape": list(loaded.data.shape), "dtype": str(loaded.data.dtype),
        "quantity": loaded.quantity, "unit": loaded.unit, "warnings": loaded.meta["warnings"],
        "axes": [{"name": axis["name"], "unit": axis["unit"]} for axis in loaded.axes],
    }]}


def summary(loaded: Loaded) -> dict:
    """Report counts and numeric range without emitting an entire dataset."""
    data = loaded.data
    result = {"shape": list(data.shape), "dtype": str(data.dtype), "quantity": loaded.quantity,
              "unit": loaded.unit, "channel": loaded.meta.get("channel"),
              "warnings": loaded.meta["warnings"]}
    if data.dtype.kind in "buifc":
        valid = data[np.isfinite(data)]
        result["finite_count"] = int(valid.size)
        if valid.size and data.dtype.kind != "c":
            result["min"] = float(valid.min())
            result["max"] = float(valid.max())
            result["mean"] = float(np.mean(valid, dtype=np.longdouble))
    return result

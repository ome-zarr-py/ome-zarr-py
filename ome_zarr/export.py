import logging
import os
import re
from dataclasses import replace
from enum import StrEnum
from pathlib import Path
from typing import Any

import dask.array as da
from dask.delayed import Delayed, delayed

from ome_zarr import OMEZarrImage
from ome_zarr.axes import LENGTH_UNITS_IN_UM, TIME_UNITS_IN_S
from ome_zarr.classes.image import OMEZarrMultiscaleBase

LOGGER = logging.getLogger(__name__)


class ExportFormat(StrEnum):
    TIFF_STACK = "tiff-stack"  # TIFF stack, uses ImageJ-style metadata
    # Could also add: BigTIFF, single-file TIFF, ...


# Axis order of the exported planes; OME-Zarr (>=0.4) mandates t, c, z, y, x
# See: https://ngff.openmicroscopy.org/0.5/#multiscale-md
TIFF_AXES_ORDER = "tczyx"

# Dtypes that can be stored with ImageJ metadata
IMAGEJ_DTYPES = {"uint8", "uint16", "int16", "float32"}

# TIFF files are limited to 4 GiB (ImageJ metadata can't be used with BigTIFF);
# like tifffile, reserve 32 MiB of that for metadata
MAX_TIFF_PLANE_BYTES = 2**32 - 2**25


def _effective_scale(image: OMEZarrMultiscaleBase, level: int) -> dict[str, float]:
    """
    Scale of a pyramid level, including the scale that OME-Zarr 0.4 and 0.5 can
    additionally store for the multiscale as a whole (e.g. the time interval).
    """
    scale = dict(image.images[level].scale or {})
    for transform in image.metadata.coordinateTransformations or ():
        # On loading, the 0.4/0.5 multiscale-wide transform becomes a transform to
        # a coordinate system named "output". Any other transform relates the image
        # to another space (e.g. an atlas), so it doesn't affect the pixel size.
        if transform.output is None or transform.output.name != "output":
            continue
        steps = getattr(transform, "transformations", (transform,))
        for step in steps:
            if step.type == "scale":
                scale = {ax: s * f for (ax, s), f in zip(scale.items(), step.scale)}
    return scale


def _imagej_tiff_kwargs(image: OMEZarrImage) -> dict[str, Any]:
    """
    Keyword arguments for ``tifffile.imwrite`` to store the pixel size, z-spacing and
    time interval as ImageJ metadata.

    Lengths are converted to micrometers and times to seconds. Values with a missing or
    unknown unit are left out. The exception is an image without any length units: its
    pixel size and z-spacing are stored without a unit.

    Raises a ValueError for dtypes ImageJ metadata cannot store.
    """
    dtype = image.data.dtype.name  # the same for either byte order
    if dtype not in IMAGEJ_DTYPES:
        raise ValueError(
            f"ImageJ TIFF cannot store dtype {dtype} "
            f"(supported: {sorted(IMAGEJ_DTYPES)})"
        )

    scale = image.scale or {}
    units = {ax: u for ax, u in (image.axes_units or {}).items() if u and ax in scale}
    has_length_unit = any(ax in units for ax in "zyx")

    def length(ax: str) -> float | None:
        if not has_length_unit:
            return scale.get(ax)
        if units.get(ax) in LENGTH_UNITS_IN_UM:
            return scale[ax] * LENGTH_UNITS_IN_UM[units[ax]]
        return None

    # ImageJ reads lengths in `unit`, but Bio-Formats ALWAYS reads `spacing` in
    # micrometers and `finterval` in seconds
    imagej: dict[str, Any] = {"axes": "YX"}
    resolution = (1.0, 1.0)  # no pixel size
    left_out = []
    x, y, z = length("x"), length("y"), length("z")
    if x is not None and y is not None:
        resolution = (1 / x, 1 / y)
        if has_length_unit:
            imagej["unit"] = "um"
    else:
        left_out += ["x", "y"]
    if z is not None:
        imagej["spacing"] = z
    elif "z" in scale:
        left_out.append("z")
    if units.get("t") in TIME_UNITS_IN_S:
        imagej["finterval"] = scale["t"] * TIME_UNITS_IN_S[units["t"]]
        imagej["tunit"] = "sec"
    elif "t" in units:
        left_out.append("t")
    if left_out:
        LOGGER.warning(
            "The scale of axes %s is not written to the TIFF, as units are missing or "
            "not supported (units: %s)",
            left_out,
            units,
        )
    return {
        "resolution": resolution,
        # Like ImageJ, only give the unit in the metadata: TIFF has no micrometers, and
        # napari-tiff misreads the pixel size if it is given per cm
        "resolutionunit": "NONE",
        "imagej": True,
        "metadata": imagej,
    }


def _write_tiff_stack(
    image: OMEZarrImage,
    output_dir: Path,
    *,
    overwrite: bool,
) -> list[Delayed]:
    """
    Build the dask tasks writing a single-resolution image as a folder of 2D
    TIFF files with ImageJ metadata, one task per plane.

    Files are named ``<name>_t<i>_c<i>_z<i>.tif``, with one index per non-YX axis
    present in the image.
    Each index is zero-padded to the number of digits of that axis' largest index
    (e.g. ``z000`` to ``z511`` for 512 planes), so that files sort in t, c, z order.

    With ``overwrite``, all files in ``output_dir`` are removed first. As it could also be
    an unrelated folder, this fails if it has any files not named like planes of ``<name>``.
    """
    import numpy as np
    import tifffile

    axes = list(image.axes)
    if unknown := set(axes) - set(TIFF_AXES_ORDER):
        raise ValueError(
            f"Cannot export axes {unknown} to TIFF. "
            f"Supported axes are: {list(TIFF_AXES_ORDER)}"
        )
    if not {"y", "x"} <= set(axes):
        raise ValueError(f"TIFF export requires 'y' and 'x' axes, got {axes}")

    # reorder to canonical TCZYX order (already the case for spec-compliant OME-Zarr)
    ordered_axes = [ax for ax in TIFF_AXES_ORDER if ax in axes]
    data = da.transpose(image.data, [axes.index(ax) for ax in ordered_axes])

    # one chunk per YX plane, so every dask block maps to exactly one file
    plane_axes = ordered_axes[:-2]
    data = data.rechunk((1,) * len(plane_axes) + data.shape[-2:])

    height, width = data.shape[-2:]
    plane_bytes = height * width * data.dtype.itemsize
    if plane_bytes > MAX_TIFF_PLANE_BYTES:
        raise ValueError(
            f"Planes of {height} x {width} pixels ({plane_bytes / 2**30:.1f} GiB) are "
            "too large for TIFF, which is limited to 4 GiB per file. "
            "Try a lower-resolution pyramid level."
        )

    # multiscale names may be zarr paths (e.g. "/"), so make them filename-safe
    stem = re.sub(r'[\\/:*?"<>|]+', "_", image.name).strip("_. ") or "image"
    tiff_kwargs = _imagej_tiff_kwargs(image)
    # calculate axis widths for zero-padding the plane indices in the filenames
    widths = [len(str(n - 1)) for _, n in zip(plane_axes, data.shape)]

    if output_dir.exists() and not output_dir.is_dir():
        raise NotADirectoryError(f"TIFF stack output must be a directory: {output_dir}")

    existing = list(output_dir.iterdir()) if output_dir.exists() else []
    if existing and not overwrite:
        raise FileExistsError(f"Output directory is not empty: {output_dir}")
    plane_name = re.compile(re.escape(stem) + r"(_[tcz]\d+)*\.tif")
    for path in existing:
        if not plane_name.fullmatch(path.name):
            raise FileExistsError(
                f"Cannot overwrite {output_dir}: it contains files that are not part "
                f"of a TIFF stack named '{stem}' (e.g. {path.name})"
            )
    for path in existing:
        path.unlink()
    output_dir.mkdir(parents=True, exist_ok=True)

    def write_plane(plane: np.ndarray, path: Path) -> None:
        tifffile.imwrite(
            path,
            plane.reshape(plane.shape[-2:]),
            photometric="minisblack",
            **tiff_kwargs,
        )

    blocks = data.to_delayed()
    tasks = []
    for index in np.ndindex(blocks.shape[:-2]):
        suffix = "".join(
            f"_{ax}{i:0{w}d}" for ax, i, w in zip(plane_axes, index, widths)
        )
        path = output_dir / f"{stem}{suffix}.tif"
        tasks.append(delayed(write_plane)(blocks[index + (0, 0)], path))
    return tasks


def export(
    image: OMEZarrMultiscaleBase,
    export_location: str | os.PathLike,
    export_format: ExportFormat | str,
    *,
    overwrite: bool = False,
    level: int = 0,
    name: str | None = None,
) -> list[Delayed]:
    """
    Build the dask tasks exporting a multiscale image to another file format.

    The output location is prepared immediately (including removing an
    existing export with ``overwrite``), but the data is only written when the
    returned tasks are computed, e.g. with ``dask.compute(*export(...))``.
    This lets the caller choose the scheduler and show progress (e.g. with
    :class:`dask.diagnostics.ProgressBar`).

    Parameters
    ----------
    image : OMEZarrMultiscaleBase
        The multiscale image (or labels) to export, e.g. as loaded with
        :meth:`OMEZarrMultiscale.from_ome_zarr`.
    export_location : str or os.PathLike
        Where to write the export. For TIFF stacks this is the directory for the files,
        one per YX plane. It is created if needed.
    export_format : ExportFormat or str
        The output format:

        - ``"tiff-stack"``: 2D TIFF files with ImageJ metadata, read by
          ImageJ/Fiji and Bio-Formats. Only supports the dtypes ImageJ can
          store (uint8, uint16, int16 and float32). Planes are limited to
          about 4 GiB.

        An unsupported dtype or plane size raises :class:`ValueError`.
    overwrite : bool
        Replace an existing export at ``export_location``. If False, a TIFF stack can
        only be exported to a new or empty directory, and :class:`FileExistsError` is
        raised otherwise. It is also raised if the directory contains anything other
        than planes of a stack with the same ``name``.
    level : int
        Pyramid level to export. 0 is the full-resolution level; negative
        values count from the lowest resolution, i.e. -1 is the smallest level.
    name : str, optional
        Name of the export, used for the file names. Defaults to the name of the image,
        which is ``"image"`` for unnamed images.

    Returns
    -------
    list of dask.delayed.Delayed
        The write tasks; for TIFF stacks, one per plane.
    """
    output_path = Path(export_location)

    n_levels = len(image.images)
    if not -n_levels <= level < n_levels:
        raise IndexError(
            f"Pyramid level {level} out of range for image with {n_levels} levels"
        )

    level_image = replace(
        image.images[level],
        scale=_effective_scale(image, level),
        name=name or image.name,
    )

    match ExportFormat(export_format):
        case ExportFormat.TIFF_STACK:
            return _write_tiff_stack(level_image, output_path, overwrite=overwrite)
        case _:
            raise ValueError(f"Unsupported output format: {export_format}")

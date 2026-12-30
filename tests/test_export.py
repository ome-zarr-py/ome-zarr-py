import dask
import dask.array as da
import numpy as np
import pytest
import tifffile
import zarr
from ome_zarr_models.v06.coordinate_transforms import (
    Axis,
    CoordinateSystem,
    CoordinateSystemIdentifier,
    Scale,
)

from ome_zarr import OMEZarrImage, OMEZarrMultiscale
from ome_zarr.export import export
from ome_zarr.writer import write_image


def make_image(path, dtype="uint16", space_unit="micrometer", time_unit="minute"):
    """Write a small tzyx OME-Zarr image with scale [1.5, 2, 0.5, 0.25]."""
    axes = [{"name": "t", "type": "time"}] + [
        {"name": ax, "type": "space"} for ax in "zyx"
    ]
    if time_unit:
        axes[0]["unit"] = time_unit
    if space_unit:
        for ax in axes[1:]:
            ax["unit"] = space_unit
    group = zarr.open_group(str(path), mode="w")
    data = np.zeros((2, 3, 8, 8), dtype=dtype)
    write_image(data, group, axes=axes, scale_factors=[])
    ome = group.attrs["ome"]
    multiscale = ome["multiscales"][0]
    multiscale["axes"] = axes
    multiscale["datasets"][0]["coordinateTransformations"][0]["scale"] = [
        1.5,
        2.0,
        0.5,
        0.25,
    ]
    group.attrs["ome"] = ome
    return OMEZarrMultiscale.from_ome_zarr(str(path))


def run_export(*args, **kwargs):
    dask.compute(*export(*args, **kwargs))


def read_first_plane(output_dir):
    files = sorted(output_dir.glob("*.tif"))
    assert len(files) == 6
    return tifffile.TiffFile(files[0])


@pytest.mark.parametrize(
    "space_unit, factor", [("micrometer", 1.0), ("nanometer", 1e-3), ("meter", 1e6)]
)
def test_imagej_calibration(tmp_path, space_unit, factor):
    image = make_image(tmp_path / "in.ome.zarr", space_unit=space_unit)
    run_export(image, tmp_path / "out", "tiff-stack")

    with read_first_plane(tmp_path / "out") as tif:
        page = tif.pages[0]
        # pixels per um; the unit is only given in the ImageJ metadata
        assert page.tags["ResolutionUnit"].value == tifffile.RESUNIT.NONE
        assert page.get_resolution() == pytest.approx(
            (1 / (0.25 * factor), 1 / (0.5 * factor))
        )
        # ImageJ and Bio-Formats read spacing in um and finterval in seconds
        meta = tif.imagej_metadata
        assert meta["unit"] == "um"
        assert meta["spacing"] == pytest.approx(2.0 * factor)
        assert meta["finterval"] == pytest.approx(90.0)
        assert meta["tunit"] == "sec"


def test_planes_of_level_with_other_axis_order(tmp_path):
    image = OMEZarrMultiscale(
        OMEZarrImage(
            np.arange(2 * 16 * 12 * 3, dtype="uint16").reshape(2, 16, 12, 3),
            axes="cxyz",
            scale={"c": 1.0, "x": 0.25, "y": 0.5, "z": 2.0},
            axes_units=dict.fromkeys("xyz", "micrometer"),
        ),
        scale_factors=[2],
    )
    run_export(image, tmp_path, "tiff-stack", level=1)

    data = image.images[1].data.compute()
    assert data.shape == (2, 8, 6, 3)
    assert len(list(tmp_path.iterdir())) == 6
    for c, z in np.ndindex(2, 3):
        with tifffile.TiffFile(tmp_path / f"image_c{c}_z{z}.tif") as tif:
            np.testing.assert_array_equal(tif.asarray(), data[c, :, :, z].T)
            assert tif.pages[0].get_resolution() == pytest.approx((1 / 0.5, 1 / 1.0))
            assert tif.imagej_metadata["spacing"] == 2.0


def test_filenames_padded_to_axis_length(tmp_path):
    image = make_image(tmp_path / "in.ome.zarr")
    image.images[0].data = image.images[0].data.repeat(4, axis=1)  # 12 z-planes
    run_export(image, tmp_path / "out", "tiff-stack")

    names = sorted(p.name for p in (tmp_path / "out").iterdir())
    assert len(names) == 24
    assert names[:3] == ["image_t0_z00.tif", "image_t0_z01.tif", "image_t0_z02.tif"]
    assert names[-1] == "image_t1_z11.tif"


def test_export_is_lazy(tmp_path):
    image = make_image(tmp_path / "in.ome.zarr")
    stack = tmp_path / "out"
    tasks = export(image, tmp_path / "out", "tiff-stack")
    assert len(tasks) == 6
    assert list(stack.iterdir()) == []

    dask.compute(*tasks)
    assert len(list(stack.iterdir())) == 6


def test_export_to_empty_directory(tmp_path):
    run_export(make_planes("zyx"), tmp_path, "tiff-stack")
    assert len(list(tmp_path.iterdir())) == 3


@pytest.mark.parametrize("name", ["image_mask.tif", "other_z0.tif"])
def test_overwrite_refuses_other_files(tmp_path, name):
    image = make_planes("zyx")
    run_export(image, tmp_path, "tiff-stack")
    (tmp_path / name).touch()
    with pytest.raises(FileExistsError, match=name):
        export(image, tmp_path, "tiff-stack", overwrite=True)
    assert len(list(tmp_path.iterdir())) == 4


def test_output_is_file(tmp_path):
    out = tmp_path / "out"
    out.touch()
    with pytest.raises(NotADirectoryError):
        export(make_planes("zyx"), out, "tiff-stack", overwrite=True)


def make_planes(axes, value=0):
    shape = {"c": 2, "z": 3, "y": 8, "x": 8}
    data = np.full([shape[ax] for ax in axes], value, "uint16")
    return OMEZarrMultiscale(OMEZarrImage(data, axes=axes), scale_factors=[])


def test_overwrite_stack_with_other_axes(tmp_path):
    run_export(make_planes("czyx"), tmp_path, "tiff-stack")
    with pytest.raises(FileExistsError):
        export(make_planes("zyx"), tmp_path, "tiff-stack")
    run_export(make_planes("zyx", value=1), tmp_path, "tiff-stack", overwrite=True)
    planes = {p.name: tifffile.imread(p).max() for p in tmp_path.iterdir()}
    assert planes == {"image_z0.tif": 1, "image_z1.tif": 1, "image_z2.tif": 1}


def test_name(tmp_path):
    image = make_image(tmp_path / "in.ome.zarr")
    run_export(image, tmp_path / "out", "tiff-stack", name="a/b")
    names = sorted(p.name for p in (tmp_path / "out").iterdir())
    assert names[0] == "a_b_t0_z0.tif"


def test_uncalibrated(tmp_path):
    image = make_image(tmp_path / "in.ome.zarr", space_unit=None, time_unit=None)
    run_export(image, tmp_path / "out", "tiff-stack")

    with read_first_plane(tmp_path / "out") as tif:
        page = tif.pages[0]
        assert page.tags["ResolutionUnit"].value == tifffile.RESUNIT.NONE
        assert page.get_resolution() == pytest.approx((4.0, 2.0))
        assert "unit" not in tif.imagej_metadata
        # relative to the x and y resolution, which has no unit either
        assert tif.imagej_metadata["spacing"] == 2.0
        # would be read as seconds
        assert "finterval" not in tif.imagej_metadata


def test_unknown_units_are_left_out(tmp_path, caplog):
    image = make_image(tmp_path / "in.ome.zarr")
    image.images[0].axes_units.update(z="lightyear", t="century")
    run_export(image, tmp_path / "out", "tiff-stack")

    assert "'lightyear'" in caplog.text
    assert "'century'" in caplog.text
    with read_first_plane(tmp_path / "out") as tif:
        assert tif.imagej_metadata["unit"] == "um"
        assert "spacing" not in tif.imagej_metadata
        assert "finterval" not in tif.imagej_metadata


def test_incomplete_length_units(tmp_path, caplog):
    # without a unit for y, the pixel size would have a wrong aspect ratio
    image = make_image(tmp_path / "in.ome.zarr")
    image.images[0].axes_units.update(y=None)
    run_export(image, tmp_path / "out", "tiff-stack")

    assert "['x', 'y']" in caplog.text
    with read_first_plane(tmp_path / "out") as tif:
        assert tif.pages[0].get_resolution() == (1, 1)
        assert "unit" not in tif.imagej_metadata
        assert tif.imagej_metadata["spacing"] == 2.0


def test_none_units_are_no_units(tmp_path, caplog):
    image = make_image(tmp_path / "in.ome.zarr")
    image.images[0].axes_units = dict.fromkeys("tzyx")
    run_export(image, tmp_path / "out", "tiff-stack")

    assert not caplog.records
    with read_first_plane(tmp_path / "out") as tif:
        assert tif.pages[0].get_resolution() == pytest.approx((4.0, 2.0))


@pytest.mark.parametrize("version, translation", [("0.4", False), ("0.5", True)])
def test_multiscale_level_scale(tmp_path, version, translation):
    path = str(tmp_path / "in.ome.zarr")
    source = make_image(tmp_path / "source.ome.zarr")
    source.to_ome_zarr(path, version=version)
    group = zarr.open_group(path, mode="r+")
    attrs = group.attrs.asdict()
    multiscale = (attrs if version == "0.4" else attrs["ome"])["multiscales"][0]
    transforms = [{"type": "scale", "scale": [10.0, 3.0, 1.0, 1.0]}]
    if translation:
        transforms.append({"type": "translation", "translation": [1.0, 0, 0, 0]})
    multiscale["coordinateTransformations"] = transforms
    group.attrs.update(attrs)

    image = OMEZarrMultiscale.from_ome_zarr(path)
    run_export(image, tmp_path / "out", "tiff-stack")
    with read_first_plane(tmp_path / "out") as tif:
        assert tif.imagej_metadata["finterval"] == pytest.approx(900.0)
        assert tif.imagej_metadata["spacing"] == pytest.approx(6.0)
        assert tif.pages[0].get_resolution() == pytest.approx((4.0, 2.0))


def test_transform_to_other_space_is_ignored(tmp_path):
    source = make_image(tmp_path / "in.ome.zarr").images[0]
    axes = (Axis(name="t", type="time"),) + tuple(
        Axis(name=ax, type="space") for ax in "zyx"
    )
    image = OMEZarrMultiscale(
        source,
        scale_factors=[],
        coordinate_systems=[CoordinateSystem(name="atlas", axes=axes)],
        coordinate_transformations=(
            Scale(
                scale=(10.0, 10.0, 10.0, 10.0),
                input=CoordinateSystemIdentifier(name="physical"),
                output=CoordinateSystemIdentifier(name="atlas"),
            ),
        ),
    )
    run_export(image, tmp_path / "out", "tiff-stack")
    with read_first_plane(tmp_path / "out") as tif:
        assert tif.imagej_metadata["spacing"] == pytest.approx(2.0)


def test_big_endian(tmp_path):
    image = make_image(tmp_path / "in.ome.zarr")
    data = np.arange(2 * 3 * 8 * 8, dtype=">u2").reshape(2, 3, 8, 8)
    image.images[0].data = da.from_array(data)
    run_export(image, tmp_path / "out", "tiff-stack")
    with read_first_plane(tmp_path / "out") as tif:
        np.testing.assert_array_equal(tif.asarray(), data[0, 0])


def test_unsupported_dtype(tmp_path):
    out = tmp_path / "out"
    image = make_image(tmp_path / "supported.ome.zarr", dtype="uint16")
    run_export(image, out, "tiff-stack")

    # raised before an existing stack is removed, even with overwrite
    image = make_image(tmp_path / "unsupported.ome.zarr", dtype="float64")
    with pytest.raises(ValueError, match="float64"):
        export(image, out, "tiff-stack", overwrite=True)
    with read_first_plane(out) as tif:
        assert tif.pages[0].dtype == "uint16"


def test_too_large_plane(tmp_path):
    out = tmp_path / "out"
    image = make_image(tmp_path / "in.ome.zarr")
    run_export(image, out, "tiff-stack")

    # raised before an existing stack is removed, even with overwrite
    image.images[0].data = da.zeros((2, 3, 50_000, 50_000), dtype="uint16")
    with pytest.raises(ValueError, match="too large for TIFF"):
        export(image, out, "tiff-stack", overwrite=True)
    assert len(list(out.iterdir())) == 6

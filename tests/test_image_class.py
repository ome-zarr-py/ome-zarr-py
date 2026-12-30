import dask.array as da
import numpy as np
import pytest
import zarr
from zarr.errors import ContainsGroupError
from zarr.storage import LocalStore, MemoryStore, StorePath

from ome_zarr import OMEZarrImage, OMEZarrLabels, OMEZarrMultiscale
from ome_zarr.writer import _retuple

# (shape, axes, scale) for image data ranging from 2D to 5D
IMAGE_DIMS = [
    ((128, 128), "yx", {"y": 0.5, "x": 0.5}),
    ((2, 128, 128), "cyx", {"y": 0.5, "x": 0.5}),
    ((2, 10, 128, 128), "czyx", {"z": 1.0, "y": 0.5, "x": 0.5}),
    ((3, 2, 10, 128, 128), "tczyx", {"z": 1.0, "y": 0.5, "x": 0.5}),
]


@pytest.fixture(params=IMAGE_DIMS, ids=["2D", "3D", "4D", "5D"])
def image_dims(request):
    """(shape, axes, scale) for a range of dimensionalities, from 2D to 5D."""
    return request.param


def create_data(shape, dtype=np.uint8, mean_val=10):
    rng = np.random.default_rng(0)
    return rng.poisson(mean_val, size=shape).astype(dtype)


def test_additional_transforms(tmp_path, image_dims):
    """
    Test passing additional coordinate transformations to instances
    of OMEZarrMultiscale. This requires both the coordinate system
    and the coordinate transformation to be passed.
    """
    from ome_zarr_models.v06.coordinate_transforms import (
        CoordinateSystem,
        CoordinateSystemIdentifier,
        Sequence,
    )

    shape, axes, scale = image_dims
    data = create_data(shape)

    image = OMEZarrImage(data=data, axes=axes, scale=scale)

    # create an additional coordinate system with the same dimensionality
    # non-spatial axes (channel, time) aren't rescaled/translated in "world"
    axis_meta = {"c": ("channel", "none"), "t": ("time", "second")}
    world_scale = [1.0 if ax in axis_meta else 0.5 for ax in axes]
    world_translation = [0.0 if ax in axis_meta else 10.0 for ax in axes]

    additional_transforms = Sequence.model_validate(
        {
            "type": "sequence",
            "input": {"name": "physical"},
            "output": {"name": "world"},
            "transformations": [
                {"type": "scale", "scale": world_scale},
                {"type": "translation", "translation": world_translation},
            ],
        }
    )

    additional_cs = [
        CoordinateSystem.model_validate(
            {
                "name": "world",
                "axes": [
                    {
                        "name": ax,
                        "type": axis_meta.get(ax, ("space", "micrometer"))[0],
                        "unit": axis_meta.get(ax, ("space", "micrometer"))[1],
                    }
                    for ax in axes
                ],
            }
        )
    ]

    # this call lacks the coordinate system "world"
    # needed as output for the additional transforms
    with pytest.raises(ValueError):
        OMEZarrMultiscale(
            image=image,
            scale_factors=None,
            method=None,
            coordinate_transformations=(additional_transforms,),
        )

    ms = OMEZarrMultiscale(
        image=image,
        scale_factors=None,
        method=None,
        coordinate_transformations=(additional_transforms,),
        coordinate_systems=additional_cs,
        default_coordinate_system_name="physical",
    )
    ms.to_ome_zarr(
        zarr.open(tmp_path / "test_transforms.zarr", mode="w"),
        version="0.6",
        overwrite=True,
    )

    # make transform go bad
    additional_transforms = additional_transforms.model_copy(
        update={"output": CoordinateSystemIdentifier(name="nonexistent")}
    )
    with pytest.raises(ValueError):
        OMEZarrMultiscale(
            image=image,
            scale_factors=None,
            method=None,
            coordinate_transformations=(additional_transforms,),
            coordinate_systems=additional_cs,
            default_coordinate_system_name="physical",
        )


@pytest.mark.parametrize("version", ("0.4", "0.5", "0.6"), ids=["V04", "V05", "V06"])
def test_image_class_versions(tmp_path, image_dims, version):
    """
    Check that the class-based interface correctly handles different OME-Zarr versions
    on read and write.
    """
    from ome_zarr_models.v06.multiscales import Multiscale as Multiscale_V06

    shape, axes, scale = image_dims
    data = create_data(shape)
    image = OMEZarrImage(data=data, axes=axes, scale=scale)
    ms = OMEZarrMultiscale(
        image=image,
    )
    zarr_format = 2 if version == "0.4" else 3
    grp = zarr.open(
        tmp_path / f"test_versions_{version}.zarr",
        mode="w",
        zarr_format=zarr_format,
    )
    ms.to_ome_zarr(grp, overwrite=True, version=version)

    # open the written zarr and check the version
    out = zarr.open_group(tmp_path / f"test_versions_{version}.zarr")
    if version == "0.4":
        metadata = out.attrs["multiscales"][0]
    else:
        metadata = out.attrs.get("ome", {})

    assert metadata["version"] == version

    # The reader defaults to interpreting the read data in the latest
    # version, which is 0.6
    ms_read = OMEZarrMultiscale.from_ome_zarr(grp)
    assert isinstance(ms_read.metadata, Multiscale_V06)


def test_image_class_bad_args(tmp_path):
    """
    Check that the class-based interface raises appropriate errors
    when given bad arguments.
    """
    data = create_data((2, 128, 128))

    with pytest.raises(ValueError):
        OMEZarrImage(data=data, axes="czyx")  # more axes than data dims

    with pytest.raises(ValueError):
        # more scale values than data dims
        OMEZarrImage(
            data=data,
            axes="zyx",
            scale={"c": 1.0, "z": 0.5, "y": 0.5, "x": 0.5},
        )

    # unset axes must default to 1.0
    image = OMEZarrImage(data=data, axes="cyx", scale={"y": 0.5, "x": 0.5})
    assert image.scale["c"] == 1.0

    # less channels then dims in channel axis
    with pytest.raises(TypeError):
        OMEZarrMultiscale(
            image=image,
            channel_names=["Channel 0"],
        )

    # less channel_names than channel_colors
    with pytest.raises(TypeError):
        OMEZarrMultiscale(
            image=image,
            channel_names=["Channel 0", "Channel 1"],
            channel_colors=["#ff0000"],
        )

    # less channel_names than contrast limits
    with pytest.raises(TypeError):
        OMEZarrMultiscale(
            image=image,
            channel_names=["Channel 0", "Channel 1"],
            contrast_limits=[(0, 255)],
        )

    multiscales = OMEZarrMultiscale(
        image=image,
        scale_factors=None,
        method=None,
        channel_names=["Channel 0", "Channel 1"],
        channel_colors=[[255, 0, 0], [0, 255, 0]],
        contrast_limits=[(0, 255), (0, 255)],
    )
    assert len(multiscales.images) == 5

    multiscales.to_ome_zarr(str(tmp_path / "test_bad_args.zarr"), version="0.5")


def test_image_class_writer_default_scale():
    """Axes with no scale given default to 1.0."""
    image = OMEZarrImage(data=create_data((32, 256, 256)), axes="zyx")
    assert all(image.scale[d] == 1.0 for d in "zyx")


@pytest.mark.parametrize(
    "array_constructor", [np.array, da.from_array], ids=["numpy", "dask"]
)
def test_image_class_writer_array_constructor(tmp_path, array_constructor):
    """
    Check whether the writer accepts different array types.
    """
    shape = (2, 3, 4)
    axes = "cyx"
    scale = {"c": 1.0, "y": 0.5, "x": 0.5}
    data = array_constructor(create_data(shape))
    image = OMEZarrImage(data=data, axes=axes, scale=scale)
    ms = OMEZarrMultiscale(image=image, scale_factors=None, method=None)

    grp_path = tmp_path / "test"
    ms.to_ome_zarr(group=str(grp_path), overwrite=True)

    out = zarr.open_group(grp_path)
    node_metadata = out.attrs.get("ome", out.attrs)
    path0 = node_metadata["multiscales"][0]["datasets"][0]["path"]
    written = da.from_zarr(grp_path / path0)

    # Written pixel data should match the input,
    # whether given as numpy or dask.
    assert np.allclose(data, written[...].compute())


def _small_multiscale():
    image = OMEZarrImage(data=create_data((16, 16)), axes="yx")
    return OMEZarrMultiscale(image=image, scale_factors=None, method=None)


def test_image_class_writer_on_a_store():
    """The writer puts data in the given store, not at a path made from it."""
    store = MemoryStore()
    ms = _small_multiscale()
    ms.to_ome_zarr(store)

    out = zarr.open_group(store, mode="r")
    assert "ome" in out.attrs
    assert np.array_equal(out["s0"][...], np.asarray(ms.images[0].data))


def test_image_class_writer_on_a_store_path():
    """The writer puts data under the prefix of a StorePath."""
    store = MemoryStore()
    ms = _small_multiscale()
    ms.to_ome_zarr(StorePath(store, "nested/image"))

    out = zarr.open_group(store, path="nested/image", mode="r")
    assert np.array_equal(out["s0"][...], np.asarray(ms.images[0].data))


def test_image_class_writer_on_a_store_overwrite():
    """An existing group in a store needs overwrite=True."""
    store = MemoryStore()
    zarr.open_group(store, mode="w")
    ms = _small_multiscale()

    with pytest.raises(OSError):
        ms.to_ome_zarr(store)

    ms.to_ome_zarr(store, overwrite=True)
    out = zarr.open_group(store, mode="r")
    assert np.array_equal(out["s0"][...], np.asarray(ms.images[0].data))


@pytest.mark.parametrize("storage_options_list", [True, False])
def test_image_class_writer_storage_options(tmp_path, image_dims, storage_options_list):
    """
    Chunk shapes on disk follow storage_options, whether given as a dict or a list.
    """
    shape, axes, scale = image_dims
    data = create_data(shape)
    image = OMEZarrImage(data=data, axes=axes, scale=scale)
    scale_factors = [{d: 2 if d in ("x", "y") else 1 for d in axes}]
    ms = OMEZarrMultiscale(image=image, scale_factors=scale_factors)

    chunks = [tuple(min(32, s) for s in shape), tuple(min(16, s) for s in shape)]
    storage_options = (
        [{"chunks": c} for c in chunks]
        if storage_options_list
        else {"chunks": chunks[0]}
    )
    grp_path = tmp_path / "test"
    ms.to_ome_zarr(group=str(grp_path), storage_options=storage_options, overwrite=True)

    out = zarr.open_group(grp_path)
    node_metadata = out.attrs.get("ome", out.attrs)
    paths = [d["path"] for d in node_metadata["multiscales"][0]["datasets"]]
    node_data = [da.from_zarr(grp_path / p) for p in paths]

    for level, nd_array in enumerate(node_data):
        expected = chunks[level] if storage_options_list else chunks[0]
        first_chunk = tuple(c[0] for c in nd_array.chunks)
        assert first_chunk == _retuple(expected, nd_array.shape)


def test_image_class_writer_dask_chunk_grid(tmp_path):
    """
    A dask chunk grid in storage_options is stored as zarr's flat chunk shape.
    """
    data = da.from_array(create_data((2, 128, 128)), chunks=(2, 48, 64))
    image = OMEZarrImage(data=data, axes="cyx", scale={"y": 0.5, "x": 0.5})
    ms = OMEZarrMultiscale(image=image, scale_factors=[{"c": 1, "y": 2, "x": 2}])

    grp_path = tmp_path / "test"
    ms.to_ome_zarr(
        group=str(grp_path), storage_options={"chunks": data.chunks}, overwrite=True
    )

    out = zarr.open_group(grp_path)
    assert out["s0"].chunks == (2, 48, 64)
    assert np.array_equal(out["s0"][...], data.compute())


@pytest.mark.parametrize("version", ["0.4", "0.5", "0.6"], ids=["V04", "V05", "V06"])
def test_image_class_writer_labels(tmp_path, image_dims, version):
    """
    Labels written alongside an image can be read back.
    """
    shape, axes, scale = image_dims
    data = create_data(shape)
    data_labels = (data > data.mean()).astype(np.uint8)

    labels_name = "test_labels"
    image = OMEZarrImage(data=data, axes=axes, scale=scale)
    labels = OMEZarrImage(data=data_labels, axes=axes, scale=scale, name=labels_name)
    labels_multiscales = OMEZarrLabels(image=labels, scale_factors=None)
    ms = OMEZarrMultiscale(
        image=image, scale_factors=None, method=None, labels=labels_multiscales
    )

    grp_path = (
        tmp_path / "v3" / "test"
        if version.startswith(("0.5", "0.6"))
        else tmp_path / "test"
    )
    ms.to_ome_zarr(group=str(grp_path), version=version, overwrite=True)

    # Check if the labels group exists and contains the expected label name.
    label_group_attrs = zarr.open(f"{grp_path}/labels", mode="r").attrs
    if version == "0.5" or version.startswith("0.6"):
        label_group_attrs = label_group_attrs["ome"]
    assert "labels" in label_group_attrs
    assert labels_name in label_group_attrs["labels"]

    # Read back the multiscale and check if the labels are correctly associated.
    ms_read = OMEZarrMultiscale.from_ome_zarr(str(grp_path))
    assert labels_name in list(ms_read.labels.keys())
    if "c" in axes:
        assert ms_read.omero is not None
    assert ms_read.labels[labels_name].image_label is not None


def test_bad_image_label_metadata():
    """
    The `image_label` field of OMEZarrLabels
    """
    shape, axes, scale = (256, 256), "yx", {"y": 1.0, "x": 1.0}
    data = create_data(shape)
    data_labels = (data > data.mean()).astype(np.uint8)

    labels_name = "test_labels"
    labels = OMEZarrImage(data=data_labels, axes=axes, scale=scale, name=labels_name)
    labels_multiscales = OMEZarrLabels(image=labels, scale_factors=None)

    label_dict = {"colors": [1, 2, 3, 4], "properties": {"prop1": "value1"}}

    with pytest.raises(TypeError):
        labels_multiscales.image_label = label_dict


@pytest.mark.parametrize("version", ["0.4", "0.5", "0.6"], ids=["V04", "V05", "V06"])
@pytest.mark.parametrize(
    "shape",
    [(256, 256), (32, 256, 256), (2, 32, 256, 256), (1, 2, 1, 256, 256)],
    ids=["2D", "3D", "4D", "5D"],
)
def test_image_class_writer_transformations(tmp_path, shape, version):
    """
    Check that written (and downsampled) coordinateTransformations match the expected scale.
    """

    TRANSFORMATIONS = [
        [{"scale": [1, 1, 0.5, 0.18, 0.18], "type": "scale"}],
        [{"scale": [1, 1, 0.5, 0.36, 0.36], "type": "scale"}],
        [{"scale": [1, 1, 0.5, 0.72, 0.72], "type": "scale"}],
        [{"scale": [1, 1, 0.5, 1.44, 1.44], "type": "scale"}],
        [{"scale": [1, 1, 0.5, 2.88, 2.88], "type": "scale"}],
    ]

    axes = "tczyx"[-len(shape) :]
    axes_scale = TRANSFORMATIONS[0][0]["scale"][-len(shape) :]
    scale_factors = [
        {str(d): 2 ** i if d in ("x", "y") else 1.0 for d in axes}
        for i in range(1, len(TRANSFORMATIONS))
    ]

    data = create_data(shape)
    image = OMEZarrImage(data=data, axes=axes, scale=dict(zip(axes, axes_scale)))
    ms = OMEZarrMultiscale(image=image, scale_factors=scale_factors)

    grp_path = (
        tmp_path / "v3" / "test"
        if version.startswith(("0.5", "0.6"))
        else tmp_path / "test"
    )
    ms.to_ome_zarr(group=str(grp_path), version=version, overwrite=True)

    out = zarr.open_group(grp_path)
    node_metadata = out.attrs.get("ome", out.attrs)
    paths = [d["path"] for d in node_metadata["multiscales"][0]["datasets"]]
    node_data = [da.from_zarr(grp_path / path) for path in paths]

    for level, nd_array in enumerate(node_data):
        ds = node_metadata["multiscales"][0]["datasets"][level]
        if level == 0:
            # check first written scale values explicitly match those in TRANSFORMATIONS
            for d in axes:
                if version.startswith(("0.4", "0.5")):
                    tf = ds["coordinateTransformations"][0]
                    assert tf["scale"][axes.index(d)] == axes_scale[axes.index(d)]
                elif version.startswith("0.6"):
                    tf = ds["coordinateTransformations"][0]["transformations"][0]
                    assert tf["scale"][axes.index(d)] == axes_scale[axes.index(d)]
            continue

        # first calculate relative factors between this and previous level
        relative_factors = {
            d: node_data[0].shape[axes.index(d)] / nd_array.shape[axes.index(d)]
            for d in axes
        }

        # then convert into corresponding scale values
        expected_scale = {
            d: axes_scale[axes.index(d)] * relative_factors[d] for d in axes
        }

        # make sure we are doing this correctly for dimensions that
        # are not supposed to be downsampled
        if "t" in axes:
            assert expected_scale["t"] == 1.0
        if "c" in axes:
            assert expected_scale["c"] == 1.0
        if "z" in axes:
            assert relative_factors["z"] == 1.0

        # retrieve written scale factors from metadata and check they match expected
        if version.startswith(("0.4", "0.5")):
            cts = ds["coordinateTransformations"]
        elif version.startswith("0.6"):
            cts = ds["coordinateTransformations"][0]["transformations"]
        assert len(cts) == 2
        transf = cts[0]
        assert transf["type"] == "scale"
        for d in axes:
            assert transf["scale"][axes.index(d)] == expected_scale[d]


@pytest.mark.parametrize(
    "store_kind", ["path", "str", "local_store", "memory_store", "store_path", "group"]
)
@pytest.mark.parametrize("version", ["0.4", "0.5", "0.6"])
def test_image_and_labels_roundtrip_store_likes(tmp_path, store_kind, version):
    """to_ome_zarr and from_ome_zarr work uniformly on Path, str, stores, and Group."""
    zarr_format = 2 if version == "0.4" else 3
    img_data = create_data((16, 16))
    lbl_data = (img_data > 10).astype(np.uint8)
    ms_lbl = OMEZarrLabels(
        image=OMEZarrImage(data=lbl_data, axes="yx", name="seg"),
        scale_factors=None,
        method=None,
    )
    ms = OMEZarrMultiscale(
        image=OMEZarrImage(data=img_data, axes="yx", name="img"),
        scale_factors=None,
        method=None,
        labels={"seg": ms_lbl},
    )

    target_path = tmp_path / f"{store_kind}_{version}.ome.zarr"
    if store_kind == "path":
        target = target_path
        overwrite = False
    elif store_kind == "str":
        target = str(target_path)
        overwrite = False
    elif store_kind == "local_store":
        target = LocalStore(target_path)
        overwrite = False
    elif store_kind == "memory_store":
        target = MemoryStore()
        overwrite = False
    elif store_kind == "store_path":
        target = StorePath(MemoryStore(), "nested/img")
        overwrite = False
    else:
        target = zarr.open_group(target_path, mode="w", zarr_format=zarr_format)
        overwrite = True

    ms.to_ome_zarr(target, version=version, overwrite=overwrite)
    loaded = OMEZarrMultiscale.from_ome_zarr(target)
    assert np.array_equal(np.asarray(loaded.images[0].data), img_data)
    assert loaded.labels is not None and "seg" in loaded.labels
    assert np.array_equal(np.asarray(loaded.labels["seg"].images[0].data), lbl_data)

    # Also verify OMEZarrLabels.from_ome_zarr accepts non-str Path / StoreLike directly.
    if store_kind == "path":
        loaded_lbl = OMEZarrLabels.from_ome_zarr(target_path / "labels" / "seg")
        assert np.array_equal(np.asarray(loaded_lbl.images[0].data), lbl_data)
    elif store_kind == "memory_store":
        loaded_lbl = OMEZarrLabels.from_ome_zarr(StorePath(target, "labels/seg"))
        assert np.array_equal(np.asarray(loaded_lbl.images[0].data), lbl_data)


@pytest.mark.parametrize(
    "store_kind", ["path", "str", "local_store", "memory_store", "store_path"]
)
@pytest.mark.parametrize("version", ["0.4", "0.5"])
def test_image_class_overwrite_uses_zarr_mode(
    tmp_path, monkeypatch, store_kind, version
):
    """Overwriting clears stale data via Zarr mode='w' and fails on overwrite=False via mode='w-'."""
    recorded_modes: list[str | None] = []
    real_open_group = zarr.open_group

    def _spy_open_group(*args, **kwargs):
        recorded_modes.append(kwargs.get("mode"))
        return real_open_group(*args, **kwargs)

    img_v1 = create_data((16, 16))
    img_v2 = (img_v1 + 1).astype(np.uint8)
    ms_v1 = OMEZarrMultiscale(
        image=OMEZarrImage(data=img_v1, axes="yx"),
        scale_factors=[2],
        labels={
            "stale": OMEZarrLabels(
                image=OMEZarrImage(data=(img_v1 > 10).astype(np.uint8), axes="yx"),
                scale_factors=[],
                method=None,
            )
        },
    )
    ms_v2 = OMEZarrMultiscale(
        image=OMEZarrImage(data=img_v2, axes="yx"),
        scale_factors=[],
        method=None,
    )

    sibling_path = None
    if store_kind == "path":
        target = tmp_path / f"img_{version}.ome.zarr"
    elif store_kind == "str":
        target = str(tmp_path / f"img_{version}.ome.zarr")
    elif store_kind == "local_store":
        target = LocalStore(tmp_path / f"img_local_{version}.ome.zarr")
    elif store_kind == "memory_store":
        target = MemoryStore()
    else:
        backing = MemoryStore()
        sibling_path = StorePath(backing, "nested/keep")
        zarr.open_group(sibling_path, mode="w", zarr_format=3).create_array(
            "sentinel", data=np.array([7], dtype=np.uint8)
        )
        target = StorePath(backing, "nested/img")

    monkeypatch.setattr(zarr, "open_group", _spy_open_group)

    ms_v1.to_ome_zarr(target, version=version, overwrite=False)
    assert recorded_modes[-1] == "w-"

    expected_exc = ContainsGroupError if store_kind == "store_path" else FileExistsError
    with pytest.raises(expected_exc):
        ms_v2.to_ome_zarr(target, version=version, overwrite=False)
    assert recorded_modes[-1] == "w-"

    ms_v2.to_ome_zarr(target, version=version, overwrite=True)
    assert recorded_modes[-1] == "w"

    grp = real_open_group(target, mode="r")
    assert "s1" not in grp
    assert "labels" not in grp
    assert np.array_equal(grp["s0"][...], img_v2)

    if sibling_path is not None:
        sibling = real_open_group(sibling_path, mode="r")
        assert np.array_equal(sibling["sentinel"][...], np.array([7], dtype=np.uint8))


def test_image_class_group_requires_overwrite(tmp_path):
    """Passing an existing zarr.Group with overwrite=False still raises OSError."""
    grp = zarr.open_group(tmp_path / "existing.zarr", mode="w", zarr_format=3)
    ms = _small_multiscale()
    with pytest.raises(OSError):
        ms.to_ome_zarr(grp, version="0.5", overwrite=False)

import warnings
from collections.abc import Callable
from typing import Any, Self, TypedDict

import numpy as np
import pytest
import zarr
from pydantic import TypeAdapter
from yaozarrs.v06 import (
    AffineTransformation,
    ByDimensionItem,
    ByDimensionTransformation,
    CoordinateSystem,
    CoordinateSystemRef,
    CoordinateTransformation,
    DisplacementsTransformation,
    IdentityTransformation,
    MapAxisTransformation,
    ProjectAxisTransformation,
    RotationTransformation,
    ScaleTransformation,
    SequenceTransformation,
    TranslationTransformation,
)

from ome_zarr import OMEZarrImage, OMEZarrMultiscale, OMEZarrScene
from ome_zarr.classes.tnd_utils import (
    UnsupportedTransformation,
    _setup_vectorfield_args,
    _yaozarrs_tf_to_tnd,
)
from ome_zarr.utils import download

transform_adapter = TypeAdapter(CoordinateTransformation)

TRANSFORMS = [
    {"type": "scale", "scale": (1.0, 1.0)},
    {"type": "translation", "translation": (0.0, 0.0)},
    {"type": "rotation", "rotation": ((0.0, -1.0), (1.0, 0.0))},
    {"type": "affine", "affine": ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0))},
    {"type": "mapAxis", "mapAxis": (1, 0)},
    {
        "type": "sequence",
        "transformations": [
            {"type": "scale", "scale": (1.0, 1.0)},
            {"type": "translation", "translation": (0.0, 0.0)},
        ],
    },
    {
        "type": "byDimension",
        "transformations": [
            {
                "inputAxes": [1],
                "outputAxes": [1],
                "transformation": {"type": "translation", "translation": (0.0,)},
            },
            {
                "inputAxes": [0],
                "outputAxes": [0],
                "transformation": {"type": "scale", "scale": (1.0,)},
            },
        ],
    },
]

TRANSFORMS = [transform_adapter.validate_python(t) for t in TRANSFORMS]


@pytest.fixture
def test_data_dir(tmp_path):
    """Create a temporary directory with zarr v3 group for testing."""
    path = tmp_path / "data" / "v3"
    root_v3 = zarr.open_group(path, mode="w", zarr_format=3)
    root_v3.create_group("test")
    return path


def create_data(shape, dtype=np.uint8, mean_val=10):
    """Create dummy testing data of defined shape and type,
    with a given mean value."""
    rng = np.random.default_rng(0)
    return rng.poisson(mean_val, size=shape).astype(dtype)


@pytest.mark.parametrize("transform", TRANSFORMS)
def test_create_scene_without_coordinate_systems(test_data_dir, transform):
    """
    Create a scene with two images and a single coordinate transformation
    between them.
    One of the images has an additional coordinate system besides the
    physical coordinate system.
    The data is saved and loaded back in the test.
    """
    shape = (64, 64)
    img_a = OMEZarrImage(
        data=create_data(shape),
        name="imageA",
        axes=["y", "x"],
        scale={"y": 1.0, "x": 1.0},
    )

    img_b = OMEZarrImage(
        data=create_data(shape),
        name="imageB",
        axes=["y", "x"],
        scale={"y": 1.0, "x": 1.0},
    )

    additional_cs = CoordinateSystem.model_validate(
        {
            "name": "additional",
            "axes": [
                {"name": "y", "type": "space"},
                {"name": "x", "type": "space"},
            ],
        }
    )

    additional_tf = transform_adapter.validate_python(
        {
            "type": "rotation",
            "rotation": ((0.0, -1.0), (1.0, 0.0)),
            "input": {"name": "physical"},
            "output": {"name": "additional"},
        }
    )

    img_a_ms = OMEZarrMultiscale(image=img_a)
    img_b_ms = OMEZarrMultiscale(
        image=img_b,
        coordinate_systems=[additional_cs],
        coordinate_transformations=[additional_tf],
    )

    transform = transform.model_copy(
        update={
            "input": CoordinateSystemRef(name="physical", path="imageA"),
            "output": CoordinateSystemRef(name="physical", path="imageB"),
        }
    )

    scene = OMEZarrScene(
        images=[img_a_ms, img_b_ms],
        coordinate_transformations=[transform],
    )

    scene.to_ome_zarr(test_data_dir / "test_scene.zarr", overwrite=True)

    # test "downloading" the scene elsewhere
    download(
        test_data_dir / "test_scene.zarr", test_data_dir / "test_scene_downloaded.zarr"
    )

    # check that the graph is created correctly
    assert scene._graph is not None

    # check that the graph has the correct number of nodes
    # (aka coordinate systems)
    assert len(scene._graph.graph.nodes) == 3

    # traverse graph
    tf = scene._graph.get_sequence((img_a.name, "physical"), (img_b.name, "physical"))

    # make sure transform matrix is square
    # bydimension transforms cannot easily be expressed as matrix
    if transform.type != "byDimension":
        affine = tf.simplify().to_affine().matrix
        assert affine.shape[0] == affine.shape[1]

    # check that the transform graph can be traversed (i.e. transform is not None)
    assert tf is not None

    # write to disk and read back
    scene.to_ome_zarr(str(test_data_dir / "test_scene.zarr"), overwrite=True)
    scene_read = OMEZarrScene.from_ome_zarr(str(test_data_dir / "test_scene.zarr"))

    # check that the graph is created correctly on read
    assert scene_read._graph is not None
    assert len(scene_read._graph.graph.nodes) == 3

    # open the zarr group and check the metadata
    # and check that the correct metadata fields are present in the store
    zarr_group = zarr.open_group(str(test_data_dir / "test_scene.zarr"), mode="r")
    assert "ome" in zarr_group.attrs
    ome_metadata = zarr_group.attrs["ome"]
    assert "scene" in ome_metadata
    assert "version" in ome_metadata
    assert ome_metadata["version"] == "0.6"

    # check transforms
    assert "coordinateTransformations" in ome_metadata["scene"]
    assert len(ome_metadata["scene"]["coordinateTransformations"]) == 1

    transform_md = ome_metadata["scene"]["coordinateTransformations"][0]

    # make sure that the loaded transform is the same as the original
    assert transform_md == transform.model_dump(exclude_unset=True, mode="json")


@pytest.mark.parametrize("transform", TRANSFORMS)
def test_create_scene_with_coordinate_systems(test_data_dir, transform):
    """
    Create a scene with two images and three coordinate transformations
    between them. The data is saved and loaded back in the test.
    """
    shape = (64, 64)
    img_a = OMEZarrImage(
        data=create_data(shape),
        name="imageA",
        axes=["y", "x"],
        scale={"y": 1.0, "x": 1.0},
    )

    img_b = OMEZarrImage(
        data=create_data(shape),
        name="imageB",
        axes=["y", "x"],
        scale={"y": 1.0, "x": 1.0},
    )

    img_a_ms = OMEZarrMultiscale(image=img_a)
    img_b_ms = OMEZarrMultiscale(image=img_b)

    world1_cs = CoordinateSystem.model_validate(
        {
            "name": "world",
            "axes": [
                ax.model_dump() for ax in img_a_ms.metadata.coordinateSystems[0].axes
            ],
        }
    )
    world2_cs = CoordinateSystem.model_validate(
        {
            "name": "world2",
            "axes": [
                ax.model_dump() for ax in img_b_ms.metadata.coordinateSystems[0].axes
            ],
        }
    )

    transform1 = transform.model_copy(
        update={
            "input": CoordinateSystemRef(name="physical", path="imageA"),
            "output": CoordinateSystemRef(name="world"),
        }
    )

    transform2 = transform.model_copy(
        update={
            "input": CoordinateSystemRef(name="world"),
            "output": CoordinateSystemRef(name="world2"),
        }
    )

    transform3 = transform.model_copy(
        update={
            "input": CoordinateSystemRef(name="world2"),
            "output": CoordinateSystemRef(name="physical", path="imageB"),
        }
    )

    scene = OMEZarrScene(
        images=[img_a_ms, img_b_ms],
        coordinate_transformations=[transform1, transform2, transform3],
        coordinate_systems=[world1_cs, world2_cs],
    )

    # check that the graph is created correctly
    # and has the correct number of nodes (coordinate systems)
    assert scene._graph is not None
    assert len(scene._graph.graph.nodes) == 4

    scene.to_ome_zarr(str(test_data_dir / "test_scene_with_cs.zarr"), overwrite=True)

    # test "downloading" the scene elsewhere
    download(
        test_data_dir / "test_scene_with_cs.zarr",
        test_data_dir / "test_scene_with_cs_downloaded.zarr",
    )

    # read in saved scene and check everything's there
    scene_read = OMEZarrScene.from_ome_zarr(
        str(test_data_dir / "test_scene_with_cs.zarr")
    )

    # check that the graph is created correctly on read
    # and has the correct number of nodes (coordinate systems)
    assert scene_read._graph is not None
    assert len(scene_read._graph.graph.nodes) == 4

    # open zarr group and check metadata
    zarr_group = zarr.open_group(
        str(test_data_dir / "test_scene_with_cs.zarr"), mode="r"
    )

    # make sure that the correct metadata fields are present in the store
    assert "ome" in zarr_group.attrs
    ome_metadata = zarr_group.attrs["ome"]
    assert "scene" in ome_metadata
    assert "version" in ome_metadata
    assert ome_metadata["version"] == "0.6"
    assert "coordinateSystems" in ome_metadata["scene"]
    assert len(ome_metadata["scene"]["coordinateSystems"]) == 2


def test_coordinate_system_retrieval(test_data_dir):
    """
    Create a scene with two images and three coordinate transformations
    between them. The data is saved and loaded back in the test.
    """
    shape = (64, 64)
    img_a = OMEZarrImage(
        data=create_data(shape),
        name="imageA",
        axes=["y", "x"],
        scale={"y": 1.0, "x": 1.0},
    )

    img_b = OMEZarrImage(
        data=create_data(shape),
        name="imageB",
        axes=["y", "x"],
        scale={"y": 1.0, "x": 1.0},
    )

    img_a_ms = OMEZarrMultiscale(image=img_a)
    img_b_ms = OMEZarrMultiscale(image=img_b)

    world1_cs = {
        "name": "world",
        "axes": [ax.model_dump() for ax in img_a_ms.metadata.coordinateSystems[0].axes],
    }
    world2_cs = {
        "name": "world2",
        "axes": [ax.model_dump() for ax in img_b_ms.metadata.coordinateSystems[0].axes],
    }

    transform1 = {"type": "scale", "scale": [1.0, 1.0]}
    transform1["input"] = {"name": "physical", "path": "imageA"}
    transform1["output"] = {"name": "world"}

    transform2 = {"type": "scale", "scale": [1.0, 1.0]}
    transform2["input"] = {"name": "world"}
    transform2["output"] = {"name": "world2"}

    transform3 = {"type": "scale", "scale": [1.0, 1.0]}
    transform3["input"] = {"name": "world2"}
    transform3["output"] = {"name": "physical", "path": "imageB"}

    scene = OMEZarrScene(
        images=[img_a_ms, img_b_ms],
        coordinate_transformations=[transform1, transform2, transform3],
        coordinate_systems=[world1_cs, world2_cs],
    )

    # check that the get_coordinate_system returns the correct
    # number and instances of coordinate systems
    all_cs = scene.get_coordinate_system()

    # Keys are (path, name) tuples
    assert ("", "world") in all_cs
    assert ("", "world2") in all_cs
    assert all_cs[("", "world")].name == "world"
    assert all_cs[("", "world2")].name == "world2"

    assert ("imageB", "physical") in all_cs
    assert all_cs[("imageB", "physical")].name == "physical"

    assert ("imageA", "physical") in all_cs
    assert all_cs[("imageA", "physical")].name == "physical"

    world_cs = scene.get_coordinate_system(path="")
    assert ("", "world") in world_cs
    assert ("", "world2") in world_cs
    assert ("imageA", "physical") not in world_cs
    assert ("imageB", "physical") not in world_cs

    imageA_cs = scene.get_coordinate_system(path="imageA")
    assert ("imageA", "physical") in imageA_cs
    assert ("", "world") not in imageA_cs
    assert ("imageB", "physical") not in imageA_cs

    all_physical_cs = scene.get_coordinate_system(name="physical")
    assert ("", "world") not in all_physical_cs
    assert ("imageA", "physical") in all_physical_cs
    assert ("imageB", "physical") in all_physical_cs


def test_appending_scene(test_data_dir):
    """
    Create a scene with two images and a single coordinate transformation
    between them. The data is saved and loaded back.
    We then append a third image to the scene and make sure the graph is updated.
    We then save the scene again and ensure that we are writing only what's new
    (new data and metadata)
    """
    img_a = OMEZarrImage(
        data=create_data((64, 64)),
        name="imageA",
        axes=["y", "x"],
        scale={"y": 1.0, "x": 1.0},
    )
    img_b = OMEZarrImage(
        data=create_data((64, 64)),
        name="imageB",
        axes=["y", "x"],
        scale={"y": 1.0, "x": 1.0},
    )
    img_c = OMEZarrImage(
        data=create_data((64, 64)),
        name="imageC",
        axes=["y", "x"],
        scale={"y": 1.0, "x": 1.0},
    )

    img_a_ms = OMEZarrMultiscale(image=img_a)
    img_b_ms = OMEZarrMultiscale(image=img_b)
    img_c_ms = OMEZarrMultiscale(image=img_c)

    world_cs = {
        "name": "world",
        "axes": [ax.model_dump() for ax in img_a_ms.metadata.coordinateSystems[0].axes],
    }

    tf1 = {
        "type": "scale",
        "scale": [1.0, 1.0],
        "input": {"name": "physical", "path": "imageA"},
        "output": {"name": "world"},
    }

    tf2 = {
        "type": "scale",
        "scale": [1.0, 1.0],
        "input": {"name": "world"},
        "output": {"name": "physical", "path": "imageB"},
    }

    tf3 = {
        "type": "scale",
        "scale": [1.0, 1.0],
        "input": {"name": "world"},
        "output": {"name": "physical", "path": "imageC"},
    }

    scene = OMEZarrScene(
        images=[img_a_ms, img_b_ms],
        coordinate_transformations=[tf1, tf2],
        coordinate_systems=[world_cs],
    )

    scene.to_ome_zarr(str(test_data_dir / "test_scene_append.zarr"), overwrite=True)

    # now we load the scene and append a new image to it
    scene_read = OMEZarrScene.from_ome_zarr(
        str(test_data_dir / "test_scene_append.zarr")
    )

    new_scene = OMEZarrScene(
        images=list(scene_read.images.values()) + [img_c_ms],
        coordinate_transformations=list(scene_read.coordinate_transformations) + [tf3],
        coordinate_systems=[world_cs],
    )

    new_scene.to_ome_zarr(
        str(test_data_dir / "test_scene_append.zarr"), overwrite=False
    )

    # check that the graph is built correctly
    assert new_scene._graph is not None
    assert len(new_scene._graph.graph.nodes) == 4

    # check that the data is written and not empty
    zarr_group = zarr.open_group(
        str(test_data_dir / "test_scene_append.zarr"), mode="r"
    )
    assert "imageA" in zarr_group and "s0" in zarr_group["imageA"]
    assert "imageB" in zarr_group and "s0" in zarr_group["imageB"]
    assert "imageC" in zarr_group and "s0" in zarr_group["imageC"]

    # check that the metadata is written and correct
    assert "ome" in zarr_group.attrs
    ome_metadata = zarr_group.attrs["ome"]
    assert "scene" in ome_metadata
    scene_metadata = ome_metadata["scene"]
    assert "coordinateTransformations" in scene_metadata
    assert "coordinateSystems" in scene_metadata
    assert len(scene_metadata["coordinateTransformations"]) == 3
    assert len(scene_metadata["coordinateSystems"]) == 1


def test_scene_with_displacements(test_data_dir):
    """
    Create a scene with two images and a single coordinate transformation
    between them. The data is saved and loaded back in the test.
    """
    shape = (64, 64)
    img_a = OMEZarrImage(
        data=create_data(shape),
        name="imageA",
        axes=["y", "x"],
        scale={"y": 1.0, "x": 1.0},
    )

    img_b = OMEZarrImage(
        data=create_data(shape),
        name="imageB",
        axes=["y", "x"],
        scale={"y": 1.0, "x": 1.0},
    )

    vector_field = np.zeros((2, 64, 64), dtype=np.float32)
    dfield_img = OMEZarrImage(
        data=vector_field,
        name="displacementField",
        axes=["c", "y", "x"],
        scale={"y": 1.0, "x": 1.0},
        axes_types={"c": "displacement", "y": "space", "x": "space"},
    )

    img_a_ms = OMEZarrMultiscale(image=img_a)
    img_b_ms = OMEZarrMultiscale(image=img_b)
    dfield_img_ms = OMEZarrMultiscale(image=dfield_img)

    transform = {
        "type": "displacements",
        "input": {"name": "physical", "path": "imageA"},
        "output": {"name": "physical", "path": "imageB"},
        "path": "coordinateTransformations/displacementField",
    }

    scene = OMEZarrScene(
        images=[img_a_ms, img_b_ms],
        coordinate_transformations=[transform],
        coordinate_displacements={"displacementField": dfield_img_ms},
    )

    save_grp = str(test_data_dir / "test_scene_displacement.zarr")
    scene.to_ome_zarr(save_grp, overwrite=True)

    # check that all subgroups are there
    group = zarr.open_group(save_grp, mode="r")
    assert "coordinateTransformations" in group
    assert "displacementField" in group["coordinateTransformations"]
    assert "imageA" in group
    assert "imageB" in group

    # check that the metadata of the displacement field is correct
    dfield_attrs = group["coordinateTransformations"]["displacementField"].attrs
    assert "ome" in dfield_attrs
    assert dfield_attrs["ome"]["version"] == "0.6"
    axes_md = dfield_attrs["ome"]["multiscales"][0]["coordinateSystems"][0]["axes"]
    assert axes_md[0]["type"] == "displacement"
    assert axes_md[0]["discrete"]

    # read displacements back in and check that the (meta)data is correct
    scene_read = OMEZarrScene.from_ome_zarr(save_grp)
    assert "displacementField" in scene_read.coordinate_displacements

    dfield_img = scene_read.coordinate_displacements["displacementField"]
    for image in dfield_img.images:
        assert image.axes_types["c"] == "displacement"
    assert dfield_img.metadata.coordinateSystems[0].axes[0].discrete


def _two_image_scene():
    """A scene of two images, a coordinate system and two transformations."""
    images = [
        OMEZarrMultiscale(
            OMEZarrImage(data=create_data((16, 16)), axes="yx", name=name),
            scale_factors=[2],
        )
        for name in ("imageA", "imageB")
    ]
    return OMEZarrScene(
        images=images,
        coordinate_transformations=[
            ScaleTransformation(
                scale=(2.0, 2.0),
                input=CoordinateSystemRef(name="physical", path="imageA"),
                output=CoordinateSystemRef(name="world"),
            ),
            TranslationTransformation(
                translation=(1.0, 2.0),
                input=CoordinateSystemRef(name="physical", path="imageB"),
                output=CoordinateSystemRef(name="world"),
            ),
        ],
        coordinate_systems=[
            CoordinateSystem(
                name="world",
                axes=[{"name": "y", "type": "space"}, {"name": "x", "type": "space"}],
            )
        ],
    )


@pytest.mark.parametrize("container", [list, tuple])
def test_scene_setters(test_data_dir, container):
    """What is set can be written without serializer warnings, and read back."""
    scene = _two_image_scene()
    systems = [
        *scene.coordinate_systems,
        scene.coordinate_systems[0].model_copy(update={"name": "other"}),
    ]
    transforms = [
        scene.coordinate_transformations[0],
        scene.coordinate_transformations[1].model_copy(
            update={"output": CoordinateSystemRef(name="other")}
        ),
    ]
    scene.coordinate_systems = container(systems)
    scene.coordinate_transformations = container(transforms)
    # the properties are tuples, whatever was set
    assert scene.coordinate_systems == tuple(systems)
    assert scene.coordinate_transformations == tuple(transforms)

    path = str(test_data_dir / "test_scene_setters.zarr")
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message="Pydantic serializer warnings")
        scene.to_ome_zarr(path, overwrite=True)

    scene_read = OMEZarrScene.from_ome_zarr(path)
    assert scene_read.coordinate_systems == tuple(systems)
    assert scene_read.coordinate_transformations == tuple(transforms)


def test_scene_without_transformations(test_data_dir):
    """A scene needs at least one transformation, when creating and reading."""
    scene = _two_image_scene()
    with pytest.raises(ValueError, match="coordinateTransformations"):
        OMEZarrScene(
            images=scene.images,
            coordinate_transformations=[],
            coordinate_systems=scene.coordinate_systems,
        )

    path = str(test_data_dir / "test_scene_empty.zarr")
    scene.to_ome_zarr(path, overwrite=True)
    group = zarr.open_group(path, mode="r+")
    ome = group.attrs["ome"]
    ome["scene"]["coordinateTransformations"] = []
    group.attrs["ome"] = ome
    with pytest.raises(ValueError, match="coordinateTransformations"):
        OMEZarrScene.from_ome_zarr(path)


def test_scene_undeclared_coordinate_system():
    """A transformation to a coordinate system that isn't declared is rejected."""
    scene = _two_image_scene()
    with pytest.raises(ValueError, match="'world' has no 'path'"):
        OMEZarrScene(
            images=scene.images,
            coordinate_transformations=scene.coordinate_transformations,
        )


class CaseBuilder:
    def __init__(
        self, params: list[str], id_fn: Callable[[tuple], str] | None = None
    ) -> None:
        self.params = params
        self.cases: list[tuple] = []
        self.id_fn = id_fn
        self.ids: list[str] = []

    def get_id(self, args: tuple, override: str | None = None) -> str:
        if override:
            return override
        if self.id_fn is None:
            return f"case{len(self.cases)}"
        return self.id_fn(args)

    def add(self, *args, id: str | None = None) -> Self:  # noqa: A002
        assert len(self.params) == len(args)
        self.ids.append(self.get_id(args, id))
        self.cases.append(args)
        return self

    def parametrize(self, test_fn: Callable):
        return pytest.mark.parametrize(self.params, self.cases, ids=self.ids)(test_fn)


class TfKwargs(TypedDict):
    """TransForm KeyWord ARGumentS"""

    zarr_context: str
    source_ndim: int | None
    target_ndim: int | None
    coordinate_displacements: dict[str, Any]


# expected: the transformation of a single point, written by hand from the spec
@ (
    CaseBuilder(["transform", "expected", "kwargs"])
    .add(IdentityTransformation(), lambda p: p, {"source_ndim": 3}, id="identity")
    .add(ScaleTransformation(scale=(2, 3)), lambda p: p * [2, 3], {}, id="scale")
    .add(
        TranslationTransformation(translation=(2, 3)),
        lambda p: p + [2, 3],
        {},
        id="translation",
    )
    .add(
        AffineTransformation(affine=((1, 0, 0), (0, 1, 0))),
        lambda p: p,
        {},
        id="affine",
    )
    .add(
        # a 3x3 matrix maps 2D points to 3D points, it isn't a homogeneous matrix
        AffineTransformation(affine=((1, 0, 0), (0, 1, 0), (0, 0, 1))),
        lambda p: [p[0], p[1], 1],
        {},
        id="affine_square",
    )
    .add(
        MapAxisTransformation(mapAxis=(2, 1, 0)),
        lambda p: [p[2], p[1], p[0]],
        {},
        id="mapAxis",
    )
    .add(
        ProjectAxisTransformation(createdOutputs=(1,), droppedInputs=(0,)),
        lambda p: [p[1], 0, p[2]],
        {"source_ndim": 3},
        id="projectAxis",
    )
    .add(
        RotationTransformation(rotation=((1, 0), (0, 1))),
        lambda p: p,
        {},
        id="rotation",
    )
    .add(
        ByDimensionTransformation(
            transformations=(
                ByDimensionItem(
                    inputAxes=(0, 2),
                    outputAxes=(0, 2),
                    transformation=IdentityTransformation(),
                ),
                ByDimensionItem(
                    inputAxes=(1,),
                    outputAxes=(1,),
                    transformation=TranslationTransformation(translation=(10,)),
                ),
            )
        ),
        lambda p: p + [0, 10, 0],
        {},
        id="byDimension",
    )
    .add(
        SequenceTransformation(
            transformations=(
                TranslationTransformation(translation=(2, 3)),
                ScaleTransformation(scale=(10, 100)),
            )
        ),
        lambda p: (p + [2, 3]) * [10, 100],
        {},
        id="sequence",
    )
    .add(
        # slice (2D) -> volume (3D): project a new axis, then translate into place
        SequenceTransformation(
            transformations=(
                ProjectAxisTransformation(createdOutputs=(0,)),
                TranslationTransformation(translation=(30, 0, 0)),
            )
        ),
        lambda p: [30, p[0], p[1]],
        {"source_ndim": 2},
        id="sequence_projectAxis_translation",
    )
).parametrize
def test_convert_transformations(
    transform: CoordinateTransformation,
    expected: Callable[[np.ndarray], Any],
    kwargs: TfKwargs,
):
    defaults: TfKwargs = {
        "zarr_context": "",
        "source_ndim": None,
        "target_ndim": None,
        "coordinate_displacements": dict(),
    }
    defaults.update(kwargs)
    t = _yaozarrs_tf_to_tnd(transform, **defaults)

    rng = np.random.default_rng(1991)
    in_coords = rng.uniform(-100, 100, (10, t.ndims.source))
    out_coords = np.array([expected(row) for row in in_coords])
    assert t.apply(in_coords) == pytest.approx(out_coords)


def test_setup_vectorfield():
    t = DisplacementsTransformation(
        input=CoordinateSystemRef(name="in_name", path="in_path"),
        output=CoordinateSystemRef(name="out_name", path="out_path"),
        path="dpath",
    )

    with pytest.raises(UnsupportedTransformation):
        _setup_vectorfield_args(t, "", dict())


@pytest.mark.parametrize(
    ("transform",),
    [
        (IdentityTransformation(),),
        (ProjectAxisTransformation(droppedInputs=(0,)),),
    ],
)
def test_no_dimensionality(transform: CoordinateTransformation):
    with pytest.raises(UnsupportedTransformation):
        _yaozarrs_tf_to_tnd(transform, "", None, None, dict())


@pytest.mark.parametrize(
    ("transform",),
    [
        (AffineTransformation(path="affine"),),
        (RotationTransformation(path="rotation"),),
    ],
)
def test_path_form_unsupported(transform: CoordinateTransformation):
    with pytest.raises(UnsupportedTransformation, match="Path-form"):
        _yaozarrs_tf_to_tnd(transform, "", 2, 2, dict())


@pytest.mark.parametrize(("seq_len",), [(1,), (2,), (3,), (4,)])
def test_convert_sequence(seq_len):
    scale = ScaleTransformation(scale=(2, 3))
    _yaozarrs_tf_to_tnd(
        SequenceTransformation(transformations=(scale,) * seq_len),
        ",",
        None,
        None,
        dict(),
    )


if __name__ == "__main__":
    pytest.main([__file__])

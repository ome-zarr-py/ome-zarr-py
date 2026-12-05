"""Download validation must remain active under optimized Python."""

import os
import subprocess
import sys
import textwrap

import pytest


@pytest.mark.parametrize("optimized", [False, True], ids=["regular", "optimized"])
@pytest.mark.parametrize("existing_output", [False, True], ids=["invalid", "existing"])
def test_download_validation(optimized, existing_output, tmp_path):
    script = textwrap.dedent("""
        import sys
        from pathlib import Path
        from types import SimpleNamespace
        from unittest.mock import Mock, patch

        from ome_zarr.utils import download

        output = Path(sys.argv[1])
        existing = sys.argv[2] == "True"
        location = Mock(root_attrs={}) if existing else None
        node = Mock(zarr=SimpleNamespace(parts=lambda: ["image.zarr"]))
        reader = Mock(return_value=Mock(return_value=iter([node])))
        expected = (
            f"{output / 'image.zarr'} already exists!"
            if existing else "not a zarr: None"
        )
        expected_type = FileExistsError if existing else ValueError
        with (
            patch("ome_zarr.utils.parse_url", return_value=location),
            patch("ome_zarr.utils.Reader", reader),
            patch("ome_zarr.utils.Path.mkdir") as mkdir,
            patch("ome_zarr.utils.zarr.open_group") as open_group,
            patch("ome_zarr.utils.da.to_zarr") as to_zarr,
        ):
            try:
                download("image.zarr", str(output))
            except expected_type as error:
                if str(error) != expected:
                    raise RuntimeError(f"Unexpected message: {error}") from error
            else:
                raise RuntimeError("Download validation did not reject the input")
            mkdir.assert_not_called()
            open_group.assert_not_called()
            to_zarr.assert_not_called()
            node.write_metadata.assert_not_called()
            if not existing:
                reader.assert_not_called()
        """)
    if existing_output:
        target = tmp_path / "image.zarr"
        target.mkdir()
        sentinel = target / "sentinel.txt"
        sentinel.write_text("preserved")
    command = [sys.executable]
    if optimized:
        command.append("-O")
    subprocess.run(  # noqa: S603 - fixed script and current Python interpreter
        command + ["-c", script, str(tmp_path), str(existing_output)],
        check=True,
        capture_output=True,
        text=True,
    )
    if existing_output:
        assert sentinel.read_text() == "preserved"
        assert list(target.iterdir()) == [sentinel]
    else:
        assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("zarr_format", [2, 3])
@pytest.mark.parametrize("source_kind", ["plate", "well"])
def test_download_hcs(zarr_format, source_kind, tmp_path):
    import numpy as np
    import zarr

    from ome_zarr.utils import download
    from ome_zarr.writer import write_image, write_plate_metadata, write_well_metadata

    plate_path = tmp_path / "source" / "plate.zarr"
    plate = zarr.open_group(plate_path, mode="w", zarr_format=zarr_format)
    wells = ["A/1", "B/2"]
    write_plate_metadata(plate, ["A", "B"], ["1", "2"], wells)
    for i, path in enumerate(wells):
        well = plate.require_group(path)
        write_well_metadata(well, ["0", "1"])
        for j, field in enumerate(["0", "1"]):
            image = np.full((2, 8, 8), 2 * i + j + 1, dtype=np.uint8)
            write_image(
                image=image,
                group=well.require_group(field),
                axes="zyx",
                scale_factors=[],
            )

    output = tmp_path / "output"
    if source_kind == "plate":
        source = plate_path
        expected = plate
        datasets = wells
    else:
        source = plate_path / wells[0]
        expected = plate[wells[0]]
        datasets = [""]
    download(os.path.relpath(source), str(output))
    copy = zarr.open_group(output / source.name, mode="r")

    assert copy.attrs.asdict() == expected.attrs.asdict()
    for path in datasets:
        copied_well = copy
        expected_well = expected
        if path:
            row, column = path.split("/")
            copied_well = copy[row][column]
            expected_well = expected[row][column]
        assert copied_well.attrs.asdict() == expected_well.attrs.asdict()
        for field in ["0", "1"]:
            assert copied_well[field].attrs.asdict() == expected_well[field].attrs.asdict()
            for name in expected_well[field].array_keys():
                np.testing.assert_array_equal(
                    copied_well[field][name][:], expected_well[field][name][:]
                )

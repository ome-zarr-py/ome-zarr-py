"""Axes class for validating and transforming axes"""

import logging
from typing import Any

from .format import CurrentFormat, Format

LOGGER = logging.getLogger("ome_zarr.axes")

KNOWN_AXES = {"x": "space", "y": "space", "z": "space", "c": "channel", "t": "time"}

# Units of space axes (UDUNITS-2 names) expressed in micrometers
# See: https://ngff.openmicroscopy.org/0.5/#axes-md
LENGTH_UNITS_IN_UM = {
    "yoctometer": 1e-18,
    "zeptometer": 1e-15,
    "attometer": 1e-12,
    "femtometer": 1e-9,
    "picometer": 1e-6,
    "nanometer": 1e-3,
    "micrometer": 1.0,
    "millimeter": 1e3,
    "centimeter": 1e4,
    "decimeter": 1e5,
    "meter": 1e6,
    "hectometer": 1e8,
    "kilometer": 1e9,
    "megameter": 1e12,
    "gigameter": 1e15,
    "terameter": 1e18,
    "petameter": 1e21,
    "exameter": 1e24,
    "zettameter": 1e27,
    "yottameter": 1e30,
    "angstrom": 1e-4,
    "inch": 25400.0,
    "foot": 304800.0,
    "yard": 914400.0,
    "mile": 1609344000.0,
    "parsec": 3.0856775814913673e22,
}

# Units of time axes (UDUNITS-2 names) expressed in seconds
# See: https://ngff.openmicroscopy.org/0.5/#axes-md
TIME_UNITS_IN_S = {
    "yoctosecond": 1e-24,
    "zeptosecond": 1e-21,
    "attosecond": 1e-18,
    "femtosecond": 1e-15,
    "picosecond": 1e-12,
    "nanosecond": 1e-9,
    "microsecond": 1e-6,
    "millisecond": 1e-3,
    "centisecond": 1e-2,
    "decisecond": 1e-1,
    "second": 1.0,
    "hectosecond": 1e2,
    "kilosecond": 1e3,
    "megasecond": 1e6,
    "gigasecond": 1e9,
    "terasecond": 1e12,
    "petasecond": 1e15,
    "exasecond": 1e18,
    "zettasecond": 1e21,
    "yottasecond": 1e24,
    "minute": 60.0,
    "hour": 3600.0,
    "day": 86400.0,
}

KNOWN_SPATIAL_UNITS = list(LENGTH_UNITS_IN_UM)
KNOWN_TEMPORAL_UNITS = list(TIME_UNITS_IN_S)


class Axes:
    def __init__(
        self,
        axes: list[str] | list[dict[str, str]],
        axes_units: dict[str, str] | None = None,
        fmt: Format = CurrentFormat(),
    ) -> None:
        """
        Constructor, transforms axes and validates

        Raises ValueError if not valid
        """
        if axes is not None:
            self.axes = self._axes_to_dicts(axes)
        elif fmt.version in ("0.1", "0.2"):
            # strictly 5D
            self.axes = self._axes_to_dicts(["t", "c", "z", "y", "x"])

        for ax in self.axes:
            if axes_units and ax["name"] in axes_units:
                ax["unit"] = axes_units[ax["name"]]
                if ax.get("type") == "space" and ax["unit"] not in KNOWN_SPATIAL_UNITS:
                    LOGGER.warning(
                        "Unit %s for axis %s is not a known spatial unit",
                        ax["unit"],
                        ax["name"],
                    )
                if ax.get("type") == "time" and ax["unit"] not in KNOWN_TEMPORAL_UNITS:
                    LOGGER.warning(
                        "Unit %s for axis %s is not a known temporal unit",
                        ax["unit"],
                        ax["name"],
                    )
        self.fmt = fmt
        self.validate()

    def validate(self) -> None:
        """Raises ValueError if not valid"""
        if self.fmt.version in ("0.1", "0.2"):
            return

        # check names (only enforced for version 0.3)
        if self.fmt.version == "0.3":
            self._validate_03()
            return

        self._validate_axes_types()

    def to_list(
        self, fmt: Format = CurrentFormat()
    ) -> list[str] | list[dict[str, str]]:
        if fmt.version == "0.3":
            return self._get_names()
        return self.axes

    @staticmethod
    def _axes_to_dicts(axes: list[str] | list[dict[str, str]]) -> list[dict[str, str]]:
        """Returns a list of axis dicts with name and type"""
        axes_dicts = []
        for axis in axes:
            if isinstance(axis, str):
                axis_dict = {"name": axis}
                if axis in KNOWN_AXES:
                    axis_dict["type"] = KNOWN_AXES[axis]
                axes_dicts.append(axis_dict)
            else:
                axes_dicts.append(axis)
        return axes_dicts

    def _validate_axes_types(self) -> None:
        """
        Validate the axes types according to the spec, version 0.4+
        """
        axes_types = [axis.get("type") for axis in self.axes]
        known_types = list(KNOWN_AXES.values())
        unknown_types = [atype for atype in axes_types if atype not in known_types]
        if len(unknown_types) > 1:
            raise ValueError(
                f"Too many unknown axes types. 1 allowed, found: {unknown_types}"
            )

        def _last_index(item: str, item_list: list[Any]) -> int:
            return max(loc for loc, val in enumerate(item_list) if val == item)

        if "time" in axes_types and _last_index("time", axes_types) > 0:
            raise ValueError("'time' axis must be first dimension only")

        if axes_types.count("channel") > 1:
            raise ValueError("Only 1 axis can be type 'channel'")

        if "channel" in axes_types and _last_index(
            "channel", axes_types
        ) > axes_types.index("space"):
            raise ValueError("'space' axes must come after 'channel'")

    def _get_names(self) -> list[str]:
        """Returns a list of axis names"""
        axes_names = []
        for axis in self.axes:
            if "name" not in axis:
                raise ValueError(f"Axis Dict {axis} has no 'name'")
            axes_names.append(axis["name"])
        return axes_names

    def _validate_03(self) -> None:
        val_axes = tuple(self._get_names())
        if len(val_axes) == 2:
            if val_axes != ("y", "x"):
                raise ValueError(f"2D data must have axes ('y', 'x') {val_axes}")
        elif len(val_axes) == 3:
            if val_axes not in [("z", "y", "x"), ("c", "y", "x"), ("t", "y", "x")]:
                raise ValueError(
                    "3D data must have axes ('z', 'y', 'x') or ('c', 'y', 'x')"
                    f" or ('t', 'y', 'x'), not {val_axes}"
                )
        elif len(val_axes) == 4:
            if val_axes not in [
                ("t", "z", "y", "x"),
                ("c", "z", "y", "x"),
                ("t", "c", "y", "x"),
            ]:
                raise ValueError("4D data must have axes tzyx or czyx or tcyx")
        elif val_axes != ("t", "c", "z", "y", "x"):
            raise ValueError("5D data must have axes ('t', 'c', 'z', 'y', 'x')")

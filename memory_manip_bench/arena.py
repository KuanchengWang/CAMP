"""Table arena used by every Memory-Manip-Bench task.

Identical to robosuite's ``TableArena`` except for the lighting: the single
overhead light is re-angled and dimmed and a second light is added from the
opposite side, so fixtures do not render brighter on top than on their sides
and all camera views are lit evenly.  The released datasets were rendered with
this lighting, so keep it for rollouts.
"""
import xml.etree.ElementTree as ET

from robosuite.models.arenas import TableArena

_FRONT_LIGHT = {"pos": "1.0 1.0 1.5", "dir": "-0.4 -0.4 -1", "diffuse": "0.55 0.55 0.55",
                "specular": "0.25 0.25 0.25", "directional": "true", "castshadow": "false"}
_BACK_LIGHT = {"pos": "-1.0 -1.0 1.5", "dir": "0.4 0.4 -1", "diffuse": "0.40 0.40 0.40",
               "specular": "0.10 0.10 0.10", "directional": "true", "castshadow": "false"}


class MemoryManipTableArena(TableArena):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        lights = self.worldbody.findall("./light")
        if lights:
            lights[0].attrib.clear()
            lights[0].attrib.update(_FRONT_LIGHT)
            for extra in lights[1:]:
                self.worldbody.remove(extra)
        else:  # pragma: no cover - upstream always ships one light
            self.worldbody.append(ET.Element("light", attrib=dict(_FRONT_LIGHT)))
        self.worldbody.append(ET.Element("light", attrib=dict(_BACK_LIGHT)))

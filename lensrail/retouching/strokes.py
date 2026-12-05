"""Apply ordered world-coordinate overrides to the automatic layer map."""

from PIL import Image

from lensrail.project import Box, Stroke
from lensrail.registration import intersect


def apply_strokes(automatic: Image.Image, area: Box, layer_ids: tuple[str, ...],
                  strokes: tuple[Stroke, ...],
                  coverage: tuple[Image.Image, ...] | None = None) -> Image.Image:
    owners = automatic.copy()
    indices = {identity: index for index, identity in enumerate(layer_ids)}
    for stroke in strokes:
        visible = intersect(area, stroke.box)
        if visible is None:
            continue
        x0, y0, x1, y1 = visible
        local = x0 - area[0], y0 - area[1], x1 - area[0], y1 - area[1]
        if stroke.layer_id is None:
            owners.paste(automatic.crop(local), local)
            continue
        index = indices[stroke.layer_id]
        if coverage is None:
            owners.paste(index, local)
        else:
            # A layer can only take pixels it actually captured; points it missed
            # keep whichever owner (or the uncovered mark) they had before.
            allowed = coverage[index].crop(local)
            owners.paste(index, local, mask=allowed)
    return owners

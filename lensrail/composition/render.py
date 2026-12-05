"""Render crop, aligned previews, ownership and actual composite pixels."""

from dataclasses import dataclass, replace
from pathlib import Path

from PIL import Image, ImageChops

from lensrail.focus import (
    UNCOVERED, automatic_map, compose, compose_rgba, coverage_automatic_map,
)
from lensrail.project import Box, Project
from lensrail.registration import Placement, intersect, register, union
from lensrail.retouch import apply_strokes

COLORS = (
    (242, 143, 100), (72, 197, 191), (172, 155, 242), (234, 205, 88),
    (134, 201, 123), (243, 128, 178), (100, 171, 255), (214, 171, 136),
    (197, 226, 124), (180, 139, 189), (78, 219, 143), (250, 206, 179),
    (209, 206, 252), (128, 179, 188), (212, 156, 65), (226, 142, 142),
)
# Distinct neutral marking for points no layer captured.
UNCOVERED_COLOR = (48, 56, 64)


@dataclass(frozen=True)
class Render:
    placements: tuple[Placement, ...]
    coverage: Box
    area: Box
    aligned: tuple[Image.Image, ...]
    automatic: Image.Image
    owners: Image.Image
    composite: Image.Image
    masks: tuple[Image.Image, ...] = ()

    @property
    def edge_preserve(self) -> bool:
        return bool(self.masks)

    def focus_image(self) -> Image.Image:
        indexed = self.owners.copy()
        palette = [channel for color in COLORS for channel in color]
        palette += [0] * (256 * 3 - len(palette))
        for offset in range(UNCOVERED * 3, UNCOVERED * 3 + 3):
            palette[offset] = UNCOVERED_COLOR[offset - UNCOVERED * 3]
        indexed.putpalette(palette)
        image = indexed.convert("RGB")
        if self.edge_preserve:
            image.putalpha(self._covered_mask())
        return image

    def _covered_mask(self) -> Image.Image:
        if not self.edge_preserve:
            return Image.new("L", self.owners.size, 255)
        mask = self.masks[0].copy()
        for layer_mask in self.masks[1:]:
            mask = ImageChops.lighter(mask, layer_mask)
        return mask

    def probe(self, x: int, y: int) -> tuple[int, int, tuple[int, ...]] | None:
        x0, y0, x1, y1 = self.area
        if not (x0 <= x < x1 and y0 <= y < y1):
            return None
        position = x - x0, y - y0
        return (self.automatic.getpixel(position), self.owners.getpixel(position),
                self.composite.getpixel(position))


def render_project(project: Project, placements: tuple[Placement, ...] | None = None) -> Render:
    if placements is None:
        placements = register(project.layers, project.anchor)
    bounds = tuple(placement.bounds for placement in placements)
    shared = intersect(*bounds)
    if project.edge_preserve:
        coverage = union(*bounds)
        area = coverage if project.crop is None else intersect(coverage, project.crop)
        if area is None:
            raise ValueError("The requested crop misses every frame.")
        masks = tuple(placement.covers(area) for placement in placements)
        aligned = tuple(placement.sample_partial(area) for placement in placements)
        automatic = coverage_automatic_map(aligned, masks)
        owners, composite = _finish(project, area, aligned, automatic, masks)
        return Render(placements, coverage, area, aligned, automatic, owners, composite, masks)
    if shared is None:
        raise ValueError("The aligned frames have no shared coverage.")
    area = shared if project.crop is None else intersect(shared, project.crop)
    if area is None:
        raise ValueError("The requested crop misses the shared coverage.")
    aligned = tuple(placement.sample(area) for placement in placements)
    automatic = automatic_map(aligned)
    owners, composite = _finish(project, area, aligned, automatic)
    return Render(placements, shared, area, aligned, automatic, owners, composite)


def _finish(project, area, aligned, automatic, masks=()):
    layer_ids = tuple(layer.id for layer in project.layers)
    owners = apply_strokes(automatic, area, layer_ids, project.strokes,
                           masks if masks else None)
    if masks:
        composite = compose_rgba(aligned, owners, masks)
    else:
        composite = compose(aligned, owners)
    return owners, composite


def render_strokes(project: Project, previous: Render) -> Render:
    """Reuse base scores when only the ordered override list has changed."""
    owners, composite = _finish(
        project, previous.area, previous.aligned, previous.automatic, previous.masks
    )
    return replace(previous, owners=owners, composite=composite)


def export_png(project: Project, result: Render, path, *, focus_map=False) -> None:
    path = Path(path).resolve()
    if any(layer.path == path for layer in project.layers):
        raise ValueError("Export cannot overwrite a source frame.")
    image = result.focus_image() if focus_map else result.composite
    image.save(path, format="PNG")

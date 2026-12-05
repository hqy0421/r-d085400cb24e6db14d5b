"""Anchor registration and shared integer-grid geometry."""

from dataclasses import dataclass
from itertools import product

from PIL import Image, ImageChops

from lensrail.project import Box, Layer

SEARCH_RADIUS = 14
MAX_PATCH_SIDE = 72


@dataclass(frozen=True)
class Placement:
    layer: Layer
    dx: int
    dy: int
    error: float | None

    @property
    def bounds(self) -> Box:
        width, height = self.layer.image.size
        return self.dx, self.dy, self.dx + width, self.dy + height

    def sample(self, area: Box) -> Image.Image:
        if intersect(self.bounds, area) != area:
            raise ValueError("Sampling rectangle exceeds the source frame.")
        x0, y0, x1, y1 = area
        return self.layer.image.crop((
            x0 - self.dx, y0 - self.dy, x1 - self.dx, y1 - self.dy,
        ))

    def sample_partial(self, area: Box, fill=(0, 0, 0)) -> Image.Image:
        """Crop an output rectangle, filling the parts this frame did not capture."""
        x0, y0, x1, y1 = area
        canvas = Image.new("RGB", (x1 - x0, y1 - y0), fill)
        visible = intersect(self.bounds, area)
        if visible is None:
            return canvas
        v0, v1, v2, v3 = visible
        patch = self.layer.image.crop((v0 - self.dx, v1 - self.dy,
                                       v2 - self.dx, v3 - self.dy))
        canvas.paste(patch, (v0 - x0, v1 - y0))
        return canvas

    def covers(self, area: Box) -> Image.Image:
        """L-mode mask that is white where this frame covers the output rectangle."""
        x0, y0, x1, y1 = area
        mask = Image.new("L", (x1 - x0, y1 - y0), 0)
        visible = intersect(self.bounds, area)
        if visible is not None:
            v0, v1, v2, v3 = visible
            mask.paste(255, (v0 - x0, v1 - y0, v2 - x0, v3 - y0))
        return mask


def intersect(*boxes: Box) -> Box | None:
    if not boxes:
        return None
    x0 = max(box[0] for box in boxes)
    y0 = max(box[1] for box in boxes)
    x1 = min(box[2] for box in boxes)
    y1 = min(box[3] for box in boxes)
    return (x0, y0, x1, y1) if x0 < x1 and y0 < y1 else None


def union(*boxes: Box) -> Box | None:
    if not boxes:
        return None
    return (
        min(box[0] for box in boxes),
        min(box[1] for box in boxes),
        max(box[2] for box in boxes),
        max(box[3] for box in boxes),
    )


def _match(reference: Image.Image, target: Image.Image, area: Box):
    x0, y0, x1, y1 = area
    template = reference.crop(area)
    gray = target.convert("L")
    # Sample a bounded subset of the anchor while retaining its native scale.
    step = max(1, (max(template.size) + MAX_PATCH_SIDE - 1) // MAX_PATCH_SIDE)
    grid = (max(1, template.width // step), max(1, template.height // step))
    template = template.resize(grid, Image.Resampling.BOX)
    best = None
    for dx, dy in product(range(-SEARCH_RADIUS, SEARCH_RADIUS + 1), repeat=2):
        translated = x0 - dx, y0 - dy, x1 - dx, y1 - dy
        if intersect((0, 0, gray.width, gray.height), translated) != translated:
            continue
        patch = gray.crop(translated).resize(grid, Image.Resampling.BOX)
        delta = ImageChops.difference(template, patch).histogram()
        squared_error = sum(value * value * count for value, count in enumerate(delta))
        rank = squared_error, dx * dx + dy * dy, dy, dx
        if best is None or rank < best:
            best = rank
    if best is None:
        raise ValueError("The anchor cannot be matched within the search radius.")
    squared_error, _, dy, dx = best
    return dx, dy, squared_error / (grid[0] * grid[1])


def register(layers: tuple[Layer, ...], anchor: Box | None) -> tuple[Placement, ...]:
    reference = layers[0].image
    if anchor is None:
        return tuple(Placement(layer, 0, 0, None) for layer in layers)
    x0, y0, x1, y1 = anchor
    if (min(x1 - x0, y1 - y0) < 8
            or intersect(anchor, (0, 0, reference.width, reference.height)) != anchor):
        raise ValueError("Draw an anchor at least 8 × 8 inside the reference frame.")
    gray = reference.convert("L")
    low, high = gray.crop(anchor).getextrema()
    if high - low < 20:
        raise ValueError("Use an anchor with a recognizable contrast mark.")
    matches = [Placement(layers[0], 0, 0, 0.0)]
    for layer in layers[1:]:
        dx, dy, error = _match(gray, layer.image, anchor)
        matches.append(Placement(layer, dx, dy, error))
    return tuple(matches)

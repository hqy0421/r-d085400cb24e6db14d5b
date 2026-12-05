"""Automatic focus scores and pixel selection."""

from PIL import Image, ImageChops, ImageFilter

# Index stored for output pixels that no aligned frame captured.
UNCOVERED = 255

# Score difference from a smoothed luminance field in a local neighborhood.
def detail_score(image: Image.Image) -> Image.Image:
    gray = image.convert("L")
    return ImageChops.difference(gray, gray.filter(ImageFilter.GaussianBlur(1.1))).filter(
        ImageFilter.BoxBlur(2)
    )


_NONZERO = [0] + [255] * 255


def automatic_map(aligned: tuple[Image.Image, ...]) -> Image.Image:
    """Store the index of the highest-scoring source at each output pixel."""
    best = detail_score(aligned[0])
    owners = Image.new("L", best.size)
    for index, image in enumerate(aligned[1:], start=1):
        score = detail_score(image)
        stronger = ImageChops.subtract(score, best).point(_NONZERO)
        owners.paste(index, mask=stronger)
        best = ImageChops.lighter(best, score)
    return owners


def coverage_automatic_map(aligned: tuple[Image.Image, ...],
                           coverage: tuple[Image.Image, ...]) -> Image.Image:
    """Focus scoring restricted to pixels each layer actually captured."""
    owners = Image.new("L", aligned[0].size, UNCOVERED)
    best = Image.new("L", aligned[0].size, 0)
    seen = Image.new("L", aligned[0].size, 0)
    for index, (image, mask) in enumerate(zip(aligned, coverage, strict=True)):
        fresh = ImageChops.subtract(mask, seen)
        if fresh.getbbox() is None:
            continue
        score = detail_score(image)
        candidate = Image.composite(score, Image.new("L", score.size, 0), fresh)
        stronger = ImageChops.subtract(candidate, best).point(_NONZERO)
        # The first layer to cover a pixel always owns it; later layers only
        # replace it on a strictly stronger focus score, keeping tie behavior.
        owners.paste(index, mask=fresh)
        owners.paste(index, mask=stronger)
        best = ImageChops.lighter(best, candidate)
        seen = ImageChops.lighter(seen, mask)
    return owners


def compose(aligned: tuple[Image.Image, ...], owners: Image.Image) -> Image.Image:
    result = aligned[0].copy()
    for index, image in enumerate(aligned[1:], start=1):
        mask = owners.point([255 if slot == index else 0 for slot in range(256)])
        result.paste(image, mask=mask)
    return result


def compose_rgba(aligned: tuple[Image.Image, ...], owners: Image.Image,
                 coverage: tuple[Image.Image, ...]) -> Image.Image:
    """Paste owning layer pixels; points captured by nobody stay fully transparent."""
    result = Image.new("RGBA", owners.size, (0, 0, 0, 0))
    covered = coverage[0].copy()
    for mask in coverage[1:]:
        covered = ImageChops.lighter(covered, mask)
    base = compose(aligned, owners).convert("RGBA")
    result.paste(base, mask=covered)
    return result

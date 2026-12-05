"""Exercise real Tk widget events and exported image I/O under a display."""

from math import ceil
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import tkinter as tk

from PIL import Image

from lensrail.desk import Desk
from lensrail.samples import DEMO_ANCHOR, DEMO_ORIGINS

def drag(desk, box):
    x, y, width, height, area = desk.viewport
    left, top, right, bottom = area

    def canvas_point(px, py):
        return (x + ceil((px - left) * width / (right - left)),
                y + ceil((py - top) * height / (bottom - top)))

    start = canvas_point(box[0], box[1])
    end = canvas_point(box[2] - 1, box[3] - 1)
    for event, point in (
        ("<ButtonPress-1>", start), ("<B1-Motion>", end), ("<ButtonRelease-1>", end),
    ):
        desk.canvas.event_generate(event, x=point[0], y=point[1])
        desk.root.update()


def main():
    with TemporaryDirectory() as directory:
        root = tk.Tk()
        try:
            desk = Desk(root)
            root.update()
            with patch("lensrail.desk.filedialog.askdirectory", return_value=directory):
                desk.open_sample()
            root.update()
            desk.clear_alignment()
            desk.set_mode("Align")
            drag(desk, DEMO_ANCHOR)
            assert desk.project.anchor == DEMO_ANCHOR, desk.project.anchor
            assert tuple((p.dx, p.dy) for p in desk.result.placements) == DEMO_ORIGINS
            desk.set_mode("Crop")
            drag(desk, (180, 90, 266, 163))
            assert desk.result.area == (180, 90, 266, 163), desk.result.area

            desk.layers.selection_clear(0, "end")
            desk.layers.selection_set(2)
            desk.set_mode("Override")
            drag(desk, (198, 107, 211, 122))
            assert desk.result.probe(202, 112)[1] == 2
            desk.set_mode("Erase")
            drag(desk, (199, 109, 205, 116))
            assert desk.result.probe(202, 112)[:2] == (1, 1)
            desk.undo_override()
            point = (202 - 180, 112 - 90)
            expected = desk.project.layers[2].image.getpixel((202 - 5, 112 + 3))
            target = Path(directory) / "slide.png"
            with patch("lensrail.desk.filedialog.asksaveasfilename", return_value=str(target)):
                desk.save_composite()
            with Image.open(target) as image:
                assert image.size == (86, 73)
                assert image.getpixel(point) == expected
            print(f"Tk flow: registration {DEMO_ORIGINS}; crop {image.size}; override RGB {expected}")

            # Edge-preserving coverage: the output grows to the frame union and
            # exports alpha; the preview canvas keeps the same output geometry.
            assert desk.edge_preserve.get() is False
            desk.reset_crop()
            root.update()
            desk.edge_preserve.set(True)
            desk.toggle_edge_preserve()
            root.update()
            assert desk.project.edge_preserve is True
            assert desk.result.composite.mode == "RGBA"
            union_size = desk.result.composite.size
            assert union_size == (491, 327), union_size
            assert desk.result.area == (-6, -3, 485, 324)
            _, _, view_w, view_h, view_area = desk.viewport
            assert view_area == desk.result.area
            assert (view_w, view_h) and desk.photo.width() and desk.photo.height()
            alpha = desk.result.composite.getchannel("A")
            assert alpha.getextrema()[0] == 0  # some points are captured by nobody
            edge_target = Path(directory) / "edge.png"
            with patch("lensrail.desk.filedialog.asksaveasfilename",
                       return_value=str(edge_target)):
                desk.save_composite()
            with Image.open(edge_target) as image:
                assert image.mode == "RGBA"
                assert image.size == union_size
                exported_alpha = image.getchannel("A").tobytes()
                assert exported_alpha == alpha.tobytes()
            # Switching back to shared coverage returns the intersection RGB render.
            desk.edge_preserve.set(False)
            desk.toggle_edge_preserve()
            root.update()
            assert desk.project.edge_preserve is False
            assert desk.result.composite.mode == "RGB"
            assert desk.result.area == (5, 4, 474, 317)
            print(f"Tk edge flow: union {union_size} with transparent margins, "
                  f"back to intersection {desk.result.composite.size}")
        finally:
            root.destroy()


if __name__ == "__main__":
    main()

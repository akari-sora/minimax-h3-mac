"""The canvas and quick rules match the skill's (h3graph.dims, h3mac.MAX_PIXELS, h3mac.QUICK_ONLY)."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from h3mac_nodes import sizes  # noqa: E402


class CanvasTest(unittest.TestCase):
    def test_sizes(self):
        self.assertEqual(sizes.video_size("16:9", "480P"), (864, 480))     # the fast-path canvas
        self.assertEqual(sizes.video_size("9:16", "720P"), (704, 1280))   # the skill rounds 720 to 704 (round half to even)
        self.assertEqual(sizes.video_size("auto", "480P", (1024, 1024)), (480, 480))
        self.assertEqual(sizes.video_size("auto", "480P"), (864, 480))

    def test_limit(self):
        for aspect in sizes.ASPECTS:
            sizes.check_canvas(aspect, "480P")
        for aspect in ("16:9", "9:16", "1:1", "4:3", "3:4"):
            sizes.check_canvas(aspect, "720P")
        with self.assertRaisesRegex(ValueError, "720P with aspect 21:9 is 1664x704"):
            sizes.check_canvas("21:9", "720P")
        with self.assertRaisesRegex(ValueError, "frame's shape"):
            sizes.check_canvas("auto", "720P", (2100, 900))
        sizes.check_canvas("auto", "720P", (1920, 1080))

    def test_quick(self):
        for aspect in ("16:9", "9:16"):
            sizes.check_quick(5, "480P", aspect, "preview")
        for other in ((6, "480P", "16:9", "preview"), (5, "720P", "16:9", "preview"), (5, "480P", "1:1", "preview"),
                      (5, "480P", "16:9", "quality")):
            with self.assertRaisesRegex(ValueError, "quick makes 5 s at 480P"):
                sizes.check_quick(*other)


if __name__ == "__main__":
    unittest.main()

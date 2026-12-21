"""media.py round trips (needs torch, numpy, PIL and av: run with ComfyUI's Python)."""
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

try:
    import av  # noqa: F401
    import torch
    from h3mac_nodes import media
    import make_media
except ImportError as e:   # system Python without ComfyUI's packages
    raise unittest.SkipTest(f"needs ComfyUI's Python ({e})")


class MediaTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp())
        make_media.make(cls.tmp)

    def test_image_round_trip(self):
        img = torch.rand(2, 20, 30, 3)
        media.save_image(img, self.tmp / "a.png", index=1)
        back = media.load_image(self.tmp / "a.png")
        self.assertEqual(tuple(back.shape), (1, 20, 30, 3))
        self.assertLess((back[0] - img[1]).abs().max().item(), 1 / 255 + 1e-6)

    def test_rgba_and_gray_pictures(self):
        media.save_image(torch.rand(1, 8, 8, 4), self.tmp / "rgba.png")
        media.save_image(torch.rand(1, 8, 8, 1), self.tmp / "gray.png")
        media.save_image(torch.rand(1, 8, 8, 2), self.tmp / "gray_alpha.png")
        self.assertEqual(tuple(media.load_image(self.tmp / "gray_alpha.png").shape), (1, 8, 8, 3))
        self.assertEqual(tuple(media.load_image(self.tmp / "rgba.png").shape), (1, 8, 8, 3))
        self.assertEqual(tuple(media.load_image(self.tmp / "gray.png").shape), (1, 8, 8, 3))

    def test_audio_round_trip(self):
        wav = torch.rand(1, 2, 4800) * 1.6 - 0.8
        media.save_audio({"waveform": wav, "sample_rate": 24000}, self.tmp / "a.wav")
        back = media.load_audio(self.tmp / "a.wav")
        self.assertEqual(back["sample_rate"], 24000)
        self.assertEqual(tuple(back["waveform"].shape), (1, 2, 4800))
        self.assertLess((back["waveform"] - wav).abs().max().item(), 1e-3)
        self.assertAlmostEqual(media.audio_seconds(back), 0.2)

    def test_mono_without_batch(self):
        media.save_audio({"waveform": torch.zeros(1600), "sample_rate": 16000}, self.tmp / "m.wav")
        self.assertEqual(tuple(media.load_audio(self.tmp / "m.wav")["waveform"].shape), (1, 1, 1600))

    def test_audio_from_mp4(self):
        a = media.load_audio(self.tmp / "clip.mp4")
        self.assertEqual(a["sample_rate"], 48000)
        self.assertEqual(a["waveform"].shape[1], 2)
        self.assertGreater(a["waveform"].shape[2], 40000)
        self.assertGreater(a["waveform"].abs().max().item(), 0.1)

    def test_silence(self):
        s = media.silence(0.5)
        self.assertEqual((s["sample_rate"], tuple(s["waveform"].shape)), (48000, (1, 2, 24000)))
        self.assertEqual(s["waveform"].abs().max().item(), 0)

    def test_engine_style_wav(self):
        a = media.load_audio(self.tmp / "line.wav")
        self.assertEqual((a["sample_rate"], a["waveform"].shape[1], a["waveform"].shape[2]), (48000, 2, 48000))


if __name__ == "__main__":
    unittest.main()

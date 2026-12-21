"""Small real media for the fake skill (clip.mp4 with stereo AAC, line.wav, pic.png) and the media tests.

    python tests/make_media.py DIR
"""
import sys
import wave
from pathlib import Path


def make(out):
    import av
    import numpy as np
    from PIL import Image
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rate, secs = 48000, 1.0
    t = np.arange(int(rate * secs)) / rate
    stereo = np.stack([0.3 * np.sin(2 * np.pi * 440 * t), 0.3 * np.sin(2 * np.pi * 660 * t)])
    with wave.open(str(out / "line.wav"), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes((stereo.T * 32767).astype(np.int16).tobytes())
    Image.fromarray((np.indices((48, 64)).sum(0) % 256).astype(np.uint8)).convert("RGB").save(out / "pic.png")
    with av.open(str(out / "clip.mp4"), "w") as c:
        v = c.add_stream("libx264", rate=24)
        v.codec_context.width, v.codec_context.height, v.codec_context.pix_fmt = 64, 48, "yuv420p"
        a = c.add_stream("aac", rate=rate, layout="stereo")
        for i in range(24):
            img = np.full((48, 64, 3), i * 10, dtype=np.uint8)
            for p in v.encode(av.VideoFrame.from_ndarray(img, format="rgb24")):
                c.mux(p)
        for p in v.encode():
            c.mux(p)
        step = 1024
        for k in range(0, stereo.shape[1], step):
            chunk = np.ascontiguousarray(stereo[:, k:k + step].astype(np.float32))
            f = av.AudioFrame.from_ndarray(chunk, format="fltp", layout="stereo")
            f.sample_rate, f.pts = rate, k
            for p in a.encode(f):
                c.mux(p)
        for p in a.encode():
            c.mux(p)
    return out


if __name__ == "__main__":
    print(make(sys.argv[1]))

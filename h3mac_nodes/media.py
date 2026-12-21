"""ComfyUI values <-> files. IMAGE is a float tensor [B, H, W, C] in 0..1; AUDIO is {"waveform": float tensor
[B, C, T], "sample_rate": int}; VIDEO comes back as ComfyUI's VideoFromFile. torch, numpy, PIL and av are ComfyUI's
own dependencies and are imported only here, when a node runs.
"""
import wave
from pathlib import Path


def save_image(image, path, index=0):
    """One picture of an IMAGE batch -> RGB PNG (gray, gray+alpha and RGBA inputs are flattened)."""
    import logging
    import numpy as np
    from PIL import Image
    if image.shape[0] > 1 and index == 0:
        logging.getLogger("H3 Mac").warning("H3: a batch of %d pictures on one input; only the first is used",
                                            image.shape[0])
    arr = image[index].detach().cpu().float().clamp(0, 1).numpy()
    if arr.shape[-1] in (1, 2):
        arr = arr[..., 0]
    elif arr.shape[-1] == 4:
        arr = arr[..., :3]
    Image.fromarray((arr * 255.0 + 0.5).astype(np.uint8)).save(path)
    return Path(path)


def load_image(path):
    """PNG -> IMAGE [1, H, W, 3]."""
    import numpy as np
    import torch
    from PIL import Image
    with Image.open(path) as im:
        arr = np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(arr)[None]


def save_audio(audio, path):
    """AUDIO (first item of the batch) -> 16-bit PCM WAV, the format every H3 input path reads."""
    import numpy as np
    wav = audio["waveform"]
    if wav.dim() == 3:
        wav = wav[0]
    elif wav.dim() == 1:
        wav = wav[None]
    pcm = (wav.detach().cpu().float().clamp(-1, 1).numpy().T * 32767.0).round().astype(np.int16)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(pcm.shape[1])
        w.setsampwidth(2)
        w.setframerate(int(audio["sample_rate"]))
        w.writeframes(np.ascontiguousarray(pcm).tobytes())
    return Path(path)


def silence(seconds, rate=48000):
    """A silent stereo AUDIO of the given length."""
    import torch
    return {"waveform": torch.zeros(1, 2, max(1, int(seconds * rate))), "sample_rate": rate}


def audio_seconds(audio):
    return audio["waveform"].shape[-1] / float(audio["sample_rate"])


def load_audio(path):
    """The first audio stream of a WAV or an MP4 -> AUDIO [1, C, T] float32."""
    import av
    import numpy as np
    import torch
    chunks, rate = [], None
    with av.open(str(path)) as c:
        if not c.streams.audio:
            raise ValueError(f"{Path(path).name} has no audio")
        s = c.streams.audio[0]
        rate = s.codec_context.sample_rate
        for frame in c.decode(s):
            a = frame.to_ndarray()
            ch = len(frame.layout.channels)
            if not frame.format.is_planar:
                a = a.reshape(-1, ch).T
            if a.dtype == np.int16:
                a = a.astype(np.float32) / 32768.0
            elif a.dtype == np.int32:
                a = a.astype(np.float32) / 2147483648.0
            elif a.dtype == np.uint8:
                a = (a.astype(np.float32) - 128.0) / 128.0
            chunks.append(a.astype(np.float32))
    if not chunks:
        raise ValueError(f"{Path(path).name}: no audio samples")
    return {"waveform": torch.from_numpy(np.concatenate(chunks, axis=1))[None].contiguous(), "sample_rate": int(rate)}


def load_video(path):
    from comfy_api.latest import InputImpl
    return InputImpl.VideoFromFile(str(path))

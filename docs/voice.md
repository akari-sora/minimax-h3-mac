[Home](../README.md) / [Voice and lip-sync](../README.md#tasks) / Voice lines · English · [繁體中文](voice.zh-TW.md) · [简体中文](voice.zh-CN.md)

# Voice lines

### Voice lines

`--audio-only` renders only the sound of a Ref2VA clip, on a 32x32 canvas, and writes a WAV. `--ref-audio` on its
own gives it the voice of up to three reference recordings. With a 4-bit Ref2VA DiT (built one shard at a time by
`scripts/build_stream_quant.py`) whose blocks stay loaded (`--dit-resident-gb`), a 5.1 s line takes **15.45 s on the
24 GB M6** (64.3-64.7 s with the stock command; peak about 12.7 GB) and **6.1 s on an M5 Ultra** (32.4 s). The 4-bit
DiT scores like BF16 over four voices (character error rate 0, mean DNSMOS SIG 3.26 against 3.27) but changes the
voice slightly (speaker similarity 0.91 to the BF16 line at the same seed, one line). `scripts/generate_worker.py` runs several
lines in one process: a batch of five took 14 % less on the M5 Ultra, every WAV identical to its single run. Video clips can share one too:
[clips in a kept worker](clip-worker.md).

Weights (official links only; this repository mirrors none):

| Job | Weights | Licence |
|---|---|---|
| Voice lines, lip-sync | MiniMax-H3 Ref2VA transformer ([MiniMaxAI/MiniMax-H3](https://huggingface.co/MiniMaxAI/MiniMax-H3)) and a Ref2V Turbo 4-step LoRA converted with `scripts/convert_comfy_lora_to_mlx.py`: v0.1 by Comfy-Org ([Comfy-Org/MiniMax-H3](https://huggingface.co/Comfy-Org/MiniMax-H3/tree/4b53a35191437de05370da548e59aeabe2a5a09a)), the default; optionally v1.0 768p by LightX2V ([lightx2v/Minimax-h3-Turbo](https://huggingface.co/lightx2v/Minimax-h3-Turbo)) for video; a 4-bit store you build with `scripts/build_stream_quant.py` (about 25 GB) or a W8A8 store with `scripts/convert_int8_w8a8.py` (about 18 GB) | MiniMax H3 Community License |

See the [voice line recipe](audio-jobs.md#voice-line-recipe) for the full command and prompt format.

---

← Prev: [References and extend](references.md) · Next: [Lip-sync](lip-sync.md) → · [Troubleshooting](troubleshooting.md)

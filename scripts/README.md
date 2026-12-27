# Scripts

[Home](../README.md) · [How it fits together](../docs/architecture.md)

Run them from the repository root, for example `python scripts/generate.py --help`. For a first clip you need the first table and nothing
else; [Install](../docs/install.md) has the commands in order.

## To make clips and pictures

| Script | What it does |
|---|---|
| `accept_license.py` | shows the model licence's key terms and records that you accept it; once, before the first download |
| `quantize_text_encoder.py` | builds the 4-bit text encoder |
| `convert_int8_w8a8.py` | builds the int8 store of the fast path (`--w8a8-weights`) |
| `generate.py` | makes a clip, or a voice line with `--audio-only` ([First video](../docs/first-video.md)) |
| `generate_worker.py` | makes several clips in one process ([Several clips in a row](../docs/clip-worker.md)) |
| `fetch_p_image.py` | downloads and checks the weights for pictures ([Images](../docs/image.md)) |
| `generate_image.py` | makes or edits a picture |
| `doctor.py` | checks the installation without loading a model |

## To build and convert weights

Which one you need for which job: [Conversion tools](../docs/conversion.md).

| Script | What it does |
|---|---|
| `assets.py` | lists, downloads and verifies the files of the release manifest |
| `preflight_assets.py` | checks local model folders by their file headers |
| `convert_turbo_lora_to_mlx.py` | checks the Turbo LoRA and writes it in the engine's layout |
| `convert_community_model.py` | downloads, checks and converts a video model or text encoder that others published for ComfyUI, such as Singularity V3 ([Community models](../docs/community-models.md)) |
| `convert_comfy_lora_to_mlx.py` | the same for a LoRA in ComfyUI's format |
| `convert_p_image_lora.py` | writes the P-Image LoRA in the layout the engine reads, merged with more LoRAs if you like |
| `build_p_image_w8a8.py` | builds the int8 store for P-Image with its LoRA merged |
| `build_stream_quant.py` | quantizes a DiT one file at a time, on a Mac that cannot hold it whole |
| `build_quant.py` | quantizes the DiT for publishing |
| `build_unquantized.py` | writes an unquantized MLX copy of the DiT |
| `calibrate_int8.py` | records real activations of the DiT for a calibrated INT8 build |
| `calibrate_int8_torch.py` | the same on an NVIDIA GPU, with PyTorch |
| `build_calibrated_int8.py` | builds the calibrated INT8 DiT from them |
| `activation_quant_torch.py` | optimizes one layer's INT8 weights with PyTorch on an NVIDIA GPU |
| `fit_latent_enlarge.py` | fits the table of `--draft-upsample learned` on your own clips |
| `upload.py`, `make_collection.py` | publish a build on Hugging Face; group the builds in a collection |

## To measure speed

| Script | What it does |
|---|---|
| `profile_breakdown.py` | ranks where the time went in one run, from its `--forward-profile-json` file |
| `run_forward_profile_experiment.py` | runs one real clip with that profiler and collects the logs |
| `run_with_mlx_memory.py` | runs another script and reports MLX's memory use |
| `bench_dit.py` | one DiT block at real sequence lengths |
| `bench_block_gemm.py` | the four projections of one block, three ways |
| `bench_w8a8_peak.py` | where the int8 projections spend their time, against the peak of this GPU |
| `ab_w8a8_tile.py` | int8 tile sizes for the four projections, in turn |
| `bench_sdpa_heads.py`, `bench_sdpa_groups.py` | attention alone: one call or one per head; several heads per call |
| `bench_video_vae_decode.py` | the picture decoder alone, with alternatives checked against the stock decode |
| `bench_picture_encode.py` | the picture encoder in float32 and bfloat16 |
| `profile_dit_block_hotpath.py` | the parts of one warm DiT block |
| `profile_text_conditioning_cache.py` | `--cache-text-conditioning`, in turn with the normal path |

## To check that the output is right

| Script | What it does |
|---|---|
| `run_tests.sh` | runs the parity suite; most of it compares with diffusers and transformers |
| `vae_exact_probe.py` | the same-output switches of the picture decoder on your Mac; prints the fastest tile |
| `audio_fast_activation_check.py` | checks and times `--audio-fast-activation` |
| `base_fused_probe.py` | the kernels of `--base-fused-kernels`, off and on; needs no weights |
| `probe_fc2_splitk.py` | whether splitting the fc2 multiplication helps, and that its bits stay the same |
| `probe_w8a8_prefetch.py` | whether reading the next block overlaps the GPU's work |
| `tail_offdevice_ab.py` | the decoders and the MP4 with and without `--stream-mux` |
| `eval_media_pair.py` | compares two finished clips |
| `run_quality_suite_matrix.py` | makes and compares the clips of a quality suite at 320p |
| `eval_quant.py`, `eval_calibrated_int8.py`, `eval_int8_linear_quality.py`, `eval_adaln_quant.py` | what quantization does to the DiT: as a whole, calibrated INT8, single projections, the AdaLN projections |
| `audit_quant.py` | checks a quantized build without loading its weights |
| `verify_calibrated_int8.py` | loads the calibrated INT8 DiT and runs one real forward |
| `verify_nightly_gates.py`, `run_nightly_deployment.py` | checks with the released weights before a 5 s clip; the sequence around them |
| `check_latent_upsample.py` | how far an enlarged draft is from the full-size latent |
| `p_image_reference.py`, `p_image_parity.py` | P-Image in PyTorch; the engine against it |
| `probe_p_image_weights.py` | how P-Image's weights relate to MiniMax-H3's |
| `probe_real_cuda_parity.py`, `verify_cuda_optimizer.py` | MLX against PyTorch on an NVIDIA GPU: one block; the INT8 optimizer |

## Experiments that did not become a switch

| Script | What it does |
|---|---|
| `probe_macsol_reference.py`, `probe_macsol_metal.py`, `probe_macsol_metal_v5.py`, `profile_real_qkv_macsol.py` | a sparse attention: reference, Metal versions 1 to 4 and 5, statistics on real data |
| `probe_block_local_reshard.py` | another file layout for the blocks |
| `probe_selective_loading.py` | reading single tensors instead of whole files |
| `probe_apple_public_pipeline.py` | which public Metal features could help |

## To maintain this repository

| Script | What it does |
|---|---|
| `make_modifications.py` | writes [MODIFICATIONS.md](../MODIFICATIONS.md); `--check` says whether it is up to date |
| `make_perf_figures.py` | draws the charts in `docs/img` from `docs/data` |
| `make_compare_vpipe.py` | writes the [vpipe comparison](../docs/compare-vpipe.md) from its data |
| `make_fox_compare.sh` | builds the side-by-side picture of the fox clips |
| `run_release_cleanroom_smoke.py` | builds and installs the package in an empty folder and writes a test MP4 |

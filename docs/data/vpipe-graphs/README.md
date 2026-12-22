# The vpipe graphs we ran

These five pipeline graphs are the vpipe side of [MiniMax-H3 for Mac and vpipe on the same Mac](../../compare-vpipe.md).
They are adapted from one graph that [vpipe](https://github.com/tgo-app-dev/vpipe) ships, and **we changed each of them**.
JSON has no comments, so the changes are listed here.

- **Original:** [`docs/pipelines/pi-h3-text-to-video.vpipeline`](https://github.com/tgo-app-dev/vpipe/blob/2d1b8b16fc60e6cbacbd3fa94fd3632373c4a9b1/docs/pipelines/pi-h3-text-to-video.vpipeline)
  at commit `2d1b8b16fc60e6cbacbd3fa94fd3632373c4a9b1`, SHA-256 `1d034730344d85f8da1807fa56fde716b401b806e730716a0a34157d9a7823f0`.
- **Licence:** Apache-2.0 ([LICENSE](../../../LICENSE)). Copyright 2026 T-Go LLC; vpipe's attribution is in our
  [NOTICE](../../../NOTICE).

Every setting we changed or added (— means not set):

| Setting | vpipe's graph | V | D | D8 | D8L | D8S |
|---|---|---|---|---|---|---|
| `text-prompt.text` | vpipe's prompt | [our fox prompt](../../../examples/int8-turbo-768x448/prompt.txt) | the same | the same | the same | the same |
| `minimax-h3-model-config.lora` | `Lakonik/pi-H3-4step-dwd` | `Lakonik/pi-H3-1.5-2step` | `Lakonik/pi-H3-1.5-2step-dwd` | `Lakonik/pi-H3-1.5-2step-dwd` | `Lakonik/pi-H3-1.5-2step-dwd` | `Lakonik/pi-H3-1.5-2step-dwd` |
| `generate-video.height` | `768` | `480` | `480` | `480` | `480` | `480` |
| `generate-video.width` | `1344` | `864` | `864` | `864` | `864` | `864` |
| `generate-video.steps` | `4` | `2` | `2` | `2` | `2` | `2` |
| `generate-video.seed` | `42` | `43` | `43` | `43` | `43` | `43` |
| `generate-video.i8_gemm` | — | — | — | `true` | `true` | `true` |
| `generate-video.i8_gemm_tier` | — | — | — | `token` | `token` | `token` |
| `generate-video.sol_attn` | — | — | — | — | `true` | `true` |
| `generate-video.sol_tau` | — | — | — | — | `1.0` | `1.0` |
| `generate-video.sage_attn` | — | — | — | — | — | `true` |
| `generate-video.sage_pv8` | — | — | — | — | — | `true` |
| `save-video.output_url` | `pi-h3-text-to-video.mp4` | `out.mp4` | `out.mp4` | `out.mp4` | `out.mp4` | `out.mp4` |

The stages, their wiring and every other setting are vpipe's.

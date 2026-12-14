# Fork notes

This is a modified version of [RustingStrata](https://github.com/RustingStudio/RustingStrata) by
**Vasyl Trefilov** (the original author). It is distributed under the same license, the
[RustingStrata License 1.0](LICENSE.md); the original copyright and license are kept unchanged.

## Modifications

### 1. Deeper expert-staging pipeline (prefill)

`src/gpu_model/prefill.rs`, `src/backend.rs`, `src/cuda/mod.rs`

Upstream pipelines a missed expert's host-to-device copy beside the previous group's GEMMs with
`Gpu::beside`, which does `side.join(stream)` before every step: each copy overlaps exactly **one**
step of GEMMs, and the next layer's early staging (`copy_beside`) cannot start until the whole
current layer has drained. On a link-bound card that shows up as an exposed copy at every layer
boundary.

This fork replaces that with a per-section producer/consumer ring on the existing mark API
(`side_mark` / `main_mark` / `side_waits` / `main_waits`):

* `STAGE_GROUPS` (staging sections) is `STRATA_STAGE_GROUPS`, 2..=8, default **4** (upstream: 3).
* `STAGE_LEAD` (steps between a group's copy and the GEMMs reading it) is `STRATA_STAGE_LEAD`,
  default 2 (upstream's fixed value), at most `STAGE_GROUPS - 1`.
* A copy into a section waits only for that section's previous reader (`side_waits`), not for the
  step before, and the GEMMs wait for their own group's copy (`main_waits`). With more sections than
  `lead + 1` the copy stream runs ahead instead of serializing behind every step.
* Early staging of the next layer goes through the same ring, so it overlaps the current layer's
  tail instead of waiting for the layer to finish.
* `plan_early`'s window is capped at `EARLY_GROUPS = 3` groups independently of the ring depth: on a
  slow link, staging more predicted experts than the next layer routes to costs more than the deeper
  ring gains.
* A once-per-layer barrier bounds the lifetime of the marks (the mark ring holds the last 64 events).

Measured on an RTX 3070 (Qwen4-35B-A3B IQ3_XXS, 2300-token prefill, `--arena --mtp 1`, CUDA):

| sections | prefill tok/s | experts resident |
|---|---|---|
| 3 (upstream) | 2128 | 3011 |
| 4 (default) | 2217 | 2993 |
| 5 | 2225 | 2962 |
| 6 | 2223 | 2937 |

Decode unchanged (130 tok/s). On an RTX 2070 SUPER on a PCIe 2.0 x4 link the deeper ring lost 3%
(fewer resident experts, same link-bound prefill), hence the env override; the layer-boundary
serialization that the ring fixes is worst on that card in the other direction (dual-device layer
split) where the section count 4-6 measured neutral.

Correctness: the copy ordering is the only change; with greedy decoding over an 18 KB prompt the
patched binary's log-probabilities (top-1 agreement 242/255 at G=3, 239/255 at G=6) sit inside the
unpatched binary's own run-to-run variance (235/255), and output text is unchanged within that
variance. (Upstream is not bit-reproducible run to run in this configuration.)

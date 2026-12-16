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

### 2. CPU expert prefill kernels: AVX2 8-activation and 2/3-activation tails

`src/cpu_moe.rs`

The CPU side of prefill (`row_group` for fused expert rows) previously used `int_dot8` only where the
CPU had AVX-512VL (32 vector registers); on plain AVX2 it processed the token groups in 4-activation
chunks and fell back to single dots for 1-3 token tails. Two additions:

* `int_dot8` now selects the existing AVX2 8-activation kernels (`avx2::dot8_*`, const-generic in N)
  on AVX2 CPUs without AVX-512VL, for IQ2XXS/IQ2XS/IQ2S/IQ3XXS/IQ3S/Q2_0/IQ1M. `int_dot16` is also
  gated on AVX-512VL now: it returns the `avx2::vl` 16-way kernels, which must not be called on CPUs
  without AVX-512 once `int_dot8(Q2_0)` is Some.
* New `int_dot2`/`int_dot3` kernels and `row_group` tail parameters: the remainder after the 8/4
  loops is handled by one 2- or 3-activation kernel instead of 1-3 separate single dots (one row
  decode instead of 2-3).

Measured on the Ryzen 5 3600XT + RTX 3070/2070S box with Qwen3.8-Flash-Next IQ2_XS (expert matrices:
all Q2_0 down, gate/up IQ2_S/IQ2_XXS/IQ1_M), `bench --prompt-file ppl2.txt --pp 512 --tg 32 --reps 2
--prefill-cpu --chunk 1024 --threads 12` (arena-warmed pair): prefill 364.3 -> 374.6 tok/s (+2.8%;
best rep 418.1 -> 431.9 tok/s); decode unchanged by design (a single token per expert uses the
unchanged 1-activation dot; observed decode differences are expert-cache noise). Microbenchmark
(`bench_avx2_row_dots`, ignored test): dot8 is 1.13-1.19x cheaper per activation than dot4 for
IQ2_S/IQ2_XXS/IQ1_M on Zen 2 (Q2_0 neutral).

Correctness: new tests `dot8_matches_single_dots` (extended with IQ1_M) and
`avx2_row_group_matches_single_dots` (every tail length 0..24 for the four QFN expert types) assert
bit equality against individual dots x scale.

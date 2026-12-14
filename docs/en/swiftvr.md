# SwiftVR secondary restoration (`+modi`)

`--secondary-restoration swiftvr-inline` upscales each restored 256px mosaic crop
with [SwiftVR](https://github.com/H-oliday/SwiftVR) (one-step streaming diffusion
VSR on a Wan2.2-TI2V-5B backbone; jasna uses the fork
[`sh202603/SwiftVR`](https://github.com/sh202603/SwiftVR)), recovering texture the
primary BasicVSR++ leaves blurry on large mosaics, close-ups and 4K sources. It
processes at the model-native 1024px (4x) or at 512px with `--swiftvr-scale 2`.
Either way the blend
shrink-composites the crops back onto the frame, so the output resolution is
unchanged. The restored crops are always color-corrected against the primary
output they were built from ("[Color correction](#color-correction)").

SwiftVR runs with FP8 and torch.compile by default
("[Acceleration](#acceleration---swiftvr-accel)"); on an RTX 5080 one 90-frame crop
clip takes about 2 s at scale 4 and 0.6 s at scale 2
("[VRAM and speed](#vram-and-speed)"). `swiftvr-inline` is a single pass that
co-resides SwiftVR with the primary pipeline, meant for the `basicvsrpp` primary on
a 16 GB card.

`swiftvr-distill`, a small model distilled from SwiftVR that runs inside the jasna
process, is described under
"[SwiftVR distill](#swiftvr-distill---secondary-restoration-swiftvr-distill)", and
`--upscale swiftvr`, which upscales whole frames, in
[worker_upscale.md](worker_upscale.md). With an LTX model, `swiftvr-inline` and
`swiftvr-distill` redraw the LTX windows
("[Behavior and constraints](#behavior-and-constraints)").

> The offline 3-phase mode that ran SwiftVR alone on the GPU
> (`--secondary-restoration swiftvr`) was retired in `0.13.0+modi`. Retired features
> remain available at the git tag `modi-v0124-final` (the last `0.12.4+modi`), and
> the old commands are mapped in
> [appendix C of changes_vs_upstream.md](changes_vs_upstream.md#appendix-c-consolidation-since-0124modi).

## How it works

`swiftvr-inline` runs SwiftVR as the secondary restoration stage inside jasna's
normal streaming pipeline. The restorer spawns a resident worker
(`jasna/restorer/swiftvr_inline_worker.py`) under the SwiftVR virtualenv's Python
and, per clip, sends the 256px crops over stdin and reads the 256*scale px
restored crops back over stdout (a JSON header plus raw uint8). No intermediate
files are written.

The worker calls the fork's `SwiftVRPipeline.restore_clip()`. That API takes a
clip held in memory and returns exactly as many frames as it was given
(upstream's `restore_video()` works on files and truncates the frame count to
4k+1, and `StreamSession` drops leading frames, so neither meets the secondary
restorer's contract). SwiftVR restores a clip in fixed causal chunks (28 frames,
then 24 at a time), so its VRAM does not depend on the clip length.

The crops the worker receives are not the primary output as is but a **view**
of it whose placement is smoothed over time. The primary crops follow the
detection box and move from frame to frame, and SwiftVR redraws its detail on
that motion, so at the end of the primary stage each frame's 256px grid is
resampled into the placement averaged over 15 frames before it is sent, and
the blend composites SwiftVR's output straight into the frame with the view's
placement ("[Crop view smoothing](#crop-view-smoothing---swiftvr-view-window)").

## Requirements

SwiftVR is **not bundled**. You supply the checkout, the checkpoint (~20 GB) and
its own virtualenv, and point jasna at them with `--swiftvr-repo`.

Use the fork [`sh202603/SwiftVR`](https://github.com/sh202603/SwiftVR) (default
branch `modi`). It adds `restore_clip()`, uv packaging, the FP8 DiT,
torch.compile, cuDNN attention and a lower-memory ReAE to upstream; the model
and checkpoint are upstream's. An upstream checkout has no `restore_clip()`, and
jasna checks for it at startup and stops with an explicit error.

### Setting up the SwiftVR checkout (one-time)

```bash
# 1. Clone the fork (default branch modi).
git clone https://github.com/sh202603/SwiftVR.git ~/SwiftVR
cd ~/SwiftVR

# 2. Create .venv and install the dependencies. torch comes from the PyTorch cu132
#    index, as configured in pyproject.toml (Python 3.12+). On Linux the base
#    Python must ship the dev headers (Python.h): Triton, used by the FP8
#    quantization kernels and by torch.compile, builds a C launcher on first use
#    (install python3.X-dev for a system Python; Windows needs nothing, since
#    triton-windows bundles it). Without the headers jasna still runs, but the
#    worker drops the acceleration at startup and falls back to bf16 (~12 GiB).
uv sync

# 3. The checkpoint (~20 GB). The default location is <repo>/checkpoints; pass
#    --swiftvr-model-dir for any other.
uv run hf download H-oliday/SwiftVR --local-dir checkpoints/

# 4. (Recommended) Smoke-test SwiftVR on its own before wiring jasna in, with the
#    FP8 + torch.compile path inline uses.
uv run swiftvr --input some.mp4 --output out.mp4 --checkpoint checkpoints/ \
    --upscale 4 --fp8-dit --torch_compile
```

### Pointing jasna at it

- `--swiftvr-repo <path>` (required): the checkout from above.
- `--swiftvr-python <path>` (default `<repo>/.venv/bin/python`, on Windows
  `<repo>/.venv/Scripts/python.exe`): the Python of the venv from step 2.
- `--swiftvr-model-dir <path>` (default `<repo>/checkpoints`): the checkpoint.

## Usage

```bash
jasna --input in.mp4 --output out.mkv \
      --secondary-restoration swiftvr-inline \
      --swiftvr-repo ~/SwiftVR \
      --log-level info
```

### Flags

| Flag | Default | Meaning |
|------|---------|---------|
| `--swiftvr-repo` | (required) | Path to the SwiftVR checkout (the fork, with `restore_clip()`). |
| `--swiftvr-python` | `<repo>/.venv/bin/python` | Python of the SwiftVR env (the venv `uv sync` creates). |
| `--swiftvr-model-dir` | `<repo>/checkpoints` | Checkpoint directory (`reae.safetensors`, `prompt_embedding.safetensors`, `transformer/`). |
| `--swiftvr-scale` | `4` | Processing scale. `4` = model-native 1024px, `2` = 512px (faster, lower VRAM). See "[Processing scale](#processing-scale---swiftvr-scale)". |
| `--swiftvr-view-window` | `15` | Smooth the position and scale of the crop view SwiftVR sees with a moving average over N frames (`0` disables). See "[Crop view smoothing](#crop-view-smoothing---swiftvr-view-window)". |
| `--swiftvr-accel` / `--no-swiftvr-accel` | **on** | FP8 DiT and torch.compile. Needs an RTX 40 series or newer GPU and a working Triton; the worker drops unavailable parts at startup with a warning. See "[Acceleration](#acceleration---swiftvr-accel)". |

There are no flags for a model variant, a precision, tiling or a clip cap: there
is one model, bf16 only (FP8 requires it), no tiling is needed, and VRAM does not
depend on the clip length, so no clip cap is needed. Color correction has no flag
either (always on, see below).

## Processing details

### Processing scale (`--swiftvr-scale`)

SwiftVR is a 4x model: the 256px crops are pre-upscaled bilinearly by the scale
and the DiT processes the result. `4` processes at 1024px as in training; `2`
processes at 512px. The output video resolution is the same for both.

Scale 2 is about 2.5 times faster than scale 4 over a whole run and peaks 2 to
2.5 GB lower GPU-wide ("[VRAM and speed](#vram-and-speed)"). In quality, with
crop view smoothing (on by default) it is visually on par with scale 4: no
difference in temporal steadiness, texture, placement accuracy or the look of
clip boundaries ("[Quality gates](#quality-gates)"). The default is scale 4,
the training configuration; use scale 2 where speed and VRAM matter.

What still differs between the two is the structure of the generation. At
512px the DiT's token grid is 16x16, one window, so the window shift has no
effect and the attention structure differs from training. And since the
one-step generation makes texture at the scale of its output pixels, scale 2
generates at a scale twice as coarse relative to the subject as scale 4. No
setting changes this; settings that weaken the generation (downscaling or
blurring the input, scaling down the DiT prediction, a lower timestep) remove
texture as fast as they remove unsteadiness
("[What determines temporal stability](#what-determines-temporal-stability)").

### Crop view smoothing (`--swiftvr-view-window`)

On by default (15 frames, `0` disables), for scale 2 and scale 4 alike.

The primary crops follow the detection box. jasna shrinks each crop with one
scale per clip (fitted to the clip's largest box), centres it in the 256px grid
and mirrors the margins, so the subject's position in the grid moves from frame
to frame (measured on 1080p material: 3.0 grid px per frame on average, box
width changes of up to 18%). SwiftVR reacts to sub-pixel input shifts by
redrawing its detail, and its output follows the input shift only about half
way (phase correlation: 1.2 to 1.6 px at 512 per frame). Left alone, the
restored region drifts against its surroundings every frame and the thickness
of edges and the texture appear to flicker. At scale 2 this is clearly visible
on 1080p material. The cause and the fix come from a report by
[mioh-labs](https://github.com/mioh-labs/mioh)
("[Acknowledgement](#acknowledgement)").

The smoothing stabilises only the framing of what SwiftVR sees and puts its
output back exactly where it belongs. The primary restoration, the blend mask,
the worker and the wire are unchanged.

- At the end of the primary stage (on the GPU), each frame's 256px grid is
  resampled bilinearly into a view whose placement is the moving average of
  the placements over N frames. Outside the grid the content is mirrored.
- Where the smoothed view would not cover the frame's own crop (about 10% of
  the frames at window 15; the uncovered band is 5 px in the median and 82 px
  at most), the view is shifted by the minimum that covers it. After this
  clamp the framing jitter is still less than half the unsmoothed one (3.04 to
  1.45 grid px per frame).
- The blend samples SwiftVR's output (in the view grid) straight into the
  frame's pixels, in one resample. With the frame's own placement this samples
  the same positions as the legacy composite, so the disabled case and the
  other secondary restorers are unchanged.

The effect saturates from a window of 15 (crop-level flow-warping error ratio
2.38 at 7, 2.24 at 15, 2.16 at 31), and a wider window makes the clamp bind on
more frames, so 15 is the default. Filling the outside of the grid from the
source frame instead of mirroring differs little on this metric (2.24 vs 2.34)
and would need a path that hands the source frame to the secondary stage, so
it is not used.

The effect is a crop-level flow-warping error ratio of 4.99 to 2.57 at scale 2
(scale 4: 2.16), and visually scale 2 becomes on par with scale 4 in temporal
steadiness and texture ("[Quality gates](#quality-gates)",
"[What determines temporal stability](#what-determines-temporal-stability)").
The cost is one `grid_sample` per clip; speed and VRAM are within measurement
noise ("[VRAM and speed](#vram-and-speed)").

What remains after the smoothing is a low-frequency variation with a 2-frame
period that is SwiftVR's own (the TAE's temporal compression) and the coarser
generation scale of scale 2.

### Acceleration (`--swiftvr-accel`)

On by default. It uses the fork's two acceleration parts.

- **FP8 DiT:** the DiT blocks' linear layers run as FP8 GEMMs. RTX 40 series or
  newer only (compute capability 8.9+). The DiT weights shrink from 9.4 GiB to
  4.8 GiB and the peak VRAM from about 12 GiB (bf16) to about 8 GiB.
- **torch.compile:** fuses the DiT's elementwise ops. The first warmup compiles
  four graphs (two chunk kinds times with/without the window shift), which adds
  a few seconds to the startup; since the crops are always 256px, nothing
  recompiles afterwards.

In the fork's measurements (RTX 5060 Ti, 640x480 to 1280x960) the two together
raise the GPU throughput from 9.1 to 23.3 fps and lower the peak from 12.0 to
8.0 GiB. The output differs slightly from bf16 (the DiT amplifies the FP8
rounding to about 47 dB against bf16; the fork's visual A/B saw no difference).

Both parts use Triton. Before loading the model, the worker checks the GPU
generation and that Triton works (it runs a small kernel once), drops whatever
is unavailable and reports why in jasna's log. Without FP8 the DiT runs in bf16
(~12 GiB), which **does not co-reside with the primary on a 16 GB card**: jasna
warns and continues, and if VRAM runs out a clip fails with an out-of-memory
error (the worker retries it once, then stops). With 24 GB or more,
`--no-swiftvr-accel` also runs. On Windows a 16 GB card was measured to
complete instead of running out of memory (about 2x slower, with VRAM at the
limit; see "[Notes for Windows](#notes-for-windows)").

### Color correction

SwiftVR's generated crops can also drift in tone from the primary restoration
they were built from, which after the blend reads as a color mismatch between
the restored region and its surroundings. Every output crop is therefore
corrected against the **bicubic-upscaled input crop (the primary output)**. The
method is a wavelet reconstruction (SwiftVR's high frequencies on the input's low
frequencies); its functions are inlined in the worker. Since SwiftVR's output
lives on the GPU, the correction is applied there frame by frame.

There is no CLI flag. For A/B verification the environment variable
`JASNA_SWIFTVR_COLOR_FIX=adain|wavelet|none` overrides the method. A value left
in the shell overrides every later run, so pass it per command, as in
`JASNA_SWIFTVR_COLOR_FIX=none jasna ...`.

### Clip length and short clips

The clip length is set by `--max-clip-size` (default 90) as usual, with no cap.
SwiftVR restores a clip in fixed chunks (28 frames, then 24 at a time), so VRAM
is flat in the clip length (four DiT passes for 90 frames).

Short clips are padded inside `restore_clip()` by repeating the last frame, both
to the chunk protocol's 4k+1 and to **at least 25 frames**. A clip of up to 28
frames is a single LAST chunk whose DiT input always holds 7 latents, so the DiT
cost is the same for 2 frames and for 25. What differs is the padding: at 25
frames all 7 latents come from (repeated) real frames, while a shorter clip has
the missing latents filled with zeros. The 25-frame floor is a design choice
that avoids zero latents; its extra cost is a few autoencoder frames.

Note that however it is padded, a short clip's output differs from the same
frames restored inside a longer clip (the DiT sees every frame of its chunk, so
whether the following frames are copies or zeros changes the result). Measured
on an RTX 5080, clips of 1 to 21 frames restored on their own sit 31 to 37 dB
from the same frames inside an 89-frame clip, and which padding comes closer
varies with the clip length (with 25 real frames the difference is 47 dB).
Since the numbers do not separate the two, the padding that produces no zero
latents is used. How short clips look is checked visually.

## Behavior and constraints

- **Not combinable with `--frame-generation` or `--upscale`** (rejected at
  startup): nothing else that needs VRAM runs next to the resident worker. Run
  frame generation as a separate pass with `--restoration-model-name none`
  ([frame_generation.md](frame_generation.md#two-pass-workflow---restoration-model-name-none)).
- **With an LTX model it redraws the LTX windows.** With an LTX model and no
  `--ltx-auto-split`, `swiftvr-inline` and `swiftvr-distill` redraw each LTX
  window at 2x in the compose pass (neither uses crop view smoothing there, and
  `swiftvr-inline` is fixed at scale 2;
  [changes_vs_upstream.md §3.4](changes_vs_upstream.md#34-secondary-restorers-that-redraw-ltx-windows-swiftvr-inline--swiftvr-distill--relayvsr)).
  They do not go together with `--ltx-auto-split`. Upstream turned auto split
  on by default in v0.13.1, so an LTX job with one of the two sets
  `--ltx-auto-split` to 0 when it is not given and prints one line saying so.
  With a value above 0, startup stops with
  `cannot combine --secondary-restoration <name> with --ltx-auto-split <value>`. Since
  v0.13.0 upstream's auto split routes small mosaics to BasicVSR++ inside the
  same LTX job, and that BasicVSR++ would share the GPU with the secondary
  restorer (up to `0.12.4+modi` the combination was accepted and SwiftVR ran on
  the part routed to BasicVSR++).
- Synchronous. SwiftVR is the rate limiter, so mosaic-dense stretches run at its
  speed (frames without mosaic are primary-only and fast).
- VR modes and `--stream` are not rejected.
- Starting the worker takes the checkpoint read (~20 GB; a few seconds when it
  is in the page cache) plus the warmup (a few seconds including
  torch.compile). The handshake wait gives up after 600 s.
- **Not bundled, unrelated to the supporter models.** SwiftVR is an Apache-2.0
  third-party model; the checkout, checkpoint and venv are the user's. Not
  exposed in the GUI.

## SwiftVR distill (`--secondary-restoration swiftvr-distill`)

`swiftvr-distill` runs a small convolutional network distilled from SwiftVR's
outputs (24 channels, 12 residual blocks, about 131k parameters) in place of
SwiftVR itself. It takes the same 256px primary crops, five frames at a time,
and returns the centre frame at 512px (2x); the blend shrink-composites it back
as with `--swiftvr-scale 2`. It runs in PyTorch FP32 inside the jasna process:
no SwiftVR checkout, venv or resident worker, about 0.2 GB of VRAM on top of
the primary, and a secondary stage 4 to 6 times faster than `swiftvr-inline`
at scale 2. What it adds is tighter outlines and a plausible texture synthesized
from the restored crop. It is not a restoration model on its own, and nothing
in its output is information recovered from the source.

The model (`TinyROIEnhancer`, checkpoint `roi-distill-pilot-v1`) was trained by
the author of [mioh](https://github.com/mioh-labs/mioh) as a student of SwiftVR
run on lada-restored crops, then fine-tuned with a detail loss against aligned
uncensored frames. It is published at
[`okatti/swiftvr-distill`](https://huggingface.co/okatti/swiftvr-distill) under
AGPL-3.0 (the same license as jasna; the repository carries the
`not-for-all-audiences` tag). jasna does not bundle it: download
`swiftvr-distill.pt` from there into `model_weights/`, where the other weights
live (`--swiftvr-distill-model` points at another location). The network jasna
builds is the one that repository's README defines; the published state dict
loads unchanged.

### Usage

```bash
# the weights, once, into model_weights/
wget -O model_weights/swiftvr-distill.pt \
  https://huggingface.co/okatti/swiftvr-distill/resolve/main/swiftvr-distill.pt

jasna --input in.mp4 --output out.mkv --secondary-restoration swiftvr-distill
```

`model_weights/` is searched as for the other models (`$JASNA_MODEL_WEIGHTS_DIR`,
next to the executable, the current directory, next to the package). Without the
file, jasna stops before engine compilation and names the download.

### Flags

| Flag | Default | Meaning |
|------|---------|---------|
| `--swiftvr-distill-model` | `<model_weights>/swiftvr-distill.pt` | Path to the checkpoint. Unset, it is `swiftvr-distill.pt` in `model_weights/`; a bare file name is looked up there too. The file is a dict with `version`, `architecture` and `model`, read with `weights_only=True`. |
| `--swiftvr-distill-view-window` | `15` | Crop view smoothing over N frames, the same mechanism as `--swiftvr-view-window` (`0` disables). See "[Crop view smoothing](#crop-view-smoothing---swiftvr-view-window)". |
| `--swiftvr-distill-strength` | `0.75` | Scale of the detail the model adds to the bilinear 2x of its input (0 to 2). `0` is the plain upscale, `1` the model's output. Flicker and texture both grow roughly in proportion to it. |
| `--swiftvr-distill-stabilize` | `0` | Experimental. Blend the added detail over N frames on each side (0 to 8) where the inputs agree. jasna's own addition, not something the author's app does; on the test clip it traded detail for flicker like a lower strength, and it is not measured on real footage. |

### Behavior and constraints

- Synchronous in-process `SecondaryRestorer`, the same frame as
  `rtx-super-res`: no worker, no handshake, no clip cap. It runs in batches of
  4 centre frames, so VRAM is flat in the clip length.
- The five-frame window repeats the clip's edge frames; frames outside the
  kept range are not returned but still serve as temporal context.
- Unlike `swiftvr-inline`, it does not reject `--frame-generation` or `--upscale`
  at startup (nothing else is resident; `--upscale swiftvr` / `relayvsr` cannot
  be combined with any secondary restoration). There is no color correction
  either: the model adds detail to a bilinear upscale of the primary output,
  so the colours stay the primary's.
- The author's app also passes the composited frame through macOS's
  VideoToolbox temporal noise filter, which it credits with much of its
  steadiness. jasna has no counterpart on Windows or Linux and does not
  replicate it; the view smoothing and the default strength are what hold the
  flicker down here.
- Not exposed in the GUI. `--stream` and `--segments` are not rejected but were
  not tested with it (`--segments` could not be exercised: on the material at
  hand the smart render fails without a secondary restorer as well). VR was run
  once on Linux on an 8K SBS clip; it completed with the same frame count as
  without a secondary restorer, and the user's visual check confirmed the
  effect. Verified on Windows (RTX 5060 Ti) and Linux (RTX 5080).

### Measurements

Windows, RTX 5060 Ti 16 GB, BasicVSR++ (TensorRT) primary. Three 12 s segments
(361 frames each) of one 1080p source were taken where the mosaic is detected
throughout, with little, medium and much motion in the primary crops. Flicker
increase and texture ratio are the `flicker_increase` / `texture_ratio` of
mioh-labs' `swiftvr_view_smoothing.py` (the reference script of their flicker
report, see "Acknowledgement"), relative to no secondary restoration, with the
mask from the `swiftvr-inline` output. `swiftvr-inline` ran at scale 2, view window
15, acceleration on. Average of the three segments:

| Secondary restoration | Flicker increase | Texture | Secondary stage |
|-----------------------|------------------|---------|-----------------|
| `swiftvr-distill`, strength 1.0, window 0 | +19.1% | 132.2% | 2.0 s |
| `swiftvr-distill`, strength 1.0, window 15 | +13.9% | 133.7% | 1.9 s |
| `swiftvr-distill`, strength 0.75, window 15 (default) | +8.6% | 122.4% | 2.0 s |
| `swiftvr-distill`, strength 0.5, window 15 | +4.2% | 111.6% | 2.0 s |
| `rtx-super-res` 2x | +0.8% | 106.1% | 0.8 s |
| `swiftvr-inline` scale 2 | +10.9% | 130.0% | 8.2 to 12.0 s |

The GPU-wide peak was about 6.0 GB with no secondary restoration, 6.0 to
6.4 GB with `swiftvr-distill` and 11.4 to 11.8 GB with `swiftvr-inline`
(about 2.7 GB of residents included).

- **View smoothing works for this model too.** At strength 1.0 it takes the
  flicker from +19.1% to +13.9% at the same texture; on the quiet segment from
  +38.7% to +25.7%. (On the 1080p test clip it moved the number by one point,
  which did not generalize: the crop framing there barely moves.)
- **Flicker and texture scale with the strength.** At equal texture the flicker
  is 1 to 2 points above `swiftvr-inline` at scale 2.
- **It behaves differently on motion.** On the high-motion segment
  `swiftvr-inline` adds almost nothing (texture 101.5%) while `swiftvr-distill`
  raises the texture by 23%.
- **A still input does not flicker**: on repeated identical frames the added
  detail is exactly constant. On the test clip about 70% of the flicker
  increase is also produced by a linear sharpen of the same texture, so most of
  it comes with stronger outlines as such.

The defaults (strength 0.75, window 15) were chosen from these numbers and the
user's visual check of several clips: the flicker is unobtrusive and the
texture acceptable. Outlines come out tighter than SwiftVR's, surfaces
smoother.

### Measurements on Linux

Linux, RTX 5080 16 GB, 2026-10-08. BasicVSR++ (TensorRT) primary; `swiftvr-inline`
at scale 2, view window 15, acceleration on. The GPU-wide peak includes about
1.9 GB of desktop residency and is the maximum of a 500 ms `nvidia-smi` poll.
The secondary stage is the `restore` of the `[timing] secondary` log line
(a synchronous restorer, so close to the GPU time); the output frame count
matched the input in every run.

| Material | Secondary restoration | Secondary stage | Wall time | GPU-wide peak |
|---|---|---|---|---|
| Test clip, 1080p, 300 frames | none | 0.0 s | 5.9 s | 4.8 GB |
| same | `swiftvr-distill` (defaults) | 0.4 s | 5.3 s | 4.9 GB |
| same | `swiftvr-inline` scale 2 | 2.7 s | 35.3 s | 10.5 GB |
| 480p, 4931 frames | none | 0.0 s | 18.4 s | 4.5 GB |
| same | `swiftvr-distill` (defaults) | 3.8 s | 21.7 s | 4.8 GB |
| same | `swiftvr-inline` scale 2 | 26.0 s | 42.3 s | 10.4 GB |
| 1080p, 4203 frames | none | 0.1 s | 24.0 s | 5.5 GB |
| same | `swiftvr-distill` (defaults) | 5.8 s | 27.5 s | 5.7 GB |
| same | `swiftvr-inline` scale 2 | 38.9 s | 52.4 s | 11.2 GB |

- The secondary stage takes 1/6.7 to 1/6.8 of `swiftvr-inline` at scale 2; on
  the test clip 0.4 s against 1.0 s on the RTX 5060 Ti (Windows). The
  `swiftvr-inline` wall time includes the worker start (model load 9 s,
  warmup 9 s).
- The GPU-wide peak rises by 0.05 to 0.3 GB over no secondary restoration.
- Strength 0 against no secondary restoration: Y PSNR 61 dB between lossless
  encodes. It is not bit-identical, since the primary crop makes a round trip
  through the bilinear 2x and the shrink composite, but the difference is far
  below what can be seen. `--swiftvr-distill-stabilize 2` adds 0.1 s to the
  secondary stage and 0.44 GB of VRAM on the test clip.
- On an 8K SBS VR clip (2998 frames) no secondary restoration took 103.6 s at
  a 14.0 GB peak and `swiftvr-distill` 112.1 s at 13.8 GB; the peak difference
  is within the measurement noise (the primary dominates).

The flicker and texture metrics are the same `flicker_increase` /
`texture_ratio` as on Windows, taken on three 361-frame windows of the 1080p
outputs above (chosen by masked area, largest first), relative to no secondary
restoration, with the mask from the `swiftvr-inline` output. Average of the
three windows:

| Secondary restoration | Flicker increase | Texture |
|---|---|---|
| `swiftvr-distill`, strength 1.0, window 0 | +3.4% | 139.3% |
| `swiftvr-distill`, strength 0.75, window 15 (default) | +2.0% | 119.9% |
| `swiftvr-inline` scale 2 | +1.0% | 212.4% |

The texture ranking (inline highest, strength 1.0 next, the default lowest) and
the default flickering less than strength 1.0 / window 0 match Windows. The
flicker of `swiftvr-inline`, however, came out below the default
`swiftvr-distill`, the reverse of the Windows ranking (+10.9% against +8.6%).
All three windows of this material carry much motion (the base luma changes by
9 to 10 levels per frame), and every configuration's flicker increase stays
below a third of the Windows values, so the ranking depends on the material.
The numbers themselves are material-specific and are not compared with the
Windows table.

The user compared the 1080p and 480p outputs with no secondary restoration and
with `swiftvr-inline` at scale 2, and checked the 8K SBS VR output as well:
no issues, and the effect is visible on 8K SBS too.

### Implementation

`jasna/restorer/swiftvr_distill_model.py` (the network and the checkpoint
checks: known version, `architecture` bounds, finite tensors, strict load),
`swiftvr_distill_secondary_restorer.py` (the restorer, strength and
stabilization), the wiring in `cli_modi.py` / `session_config.py` /
`session_factory.py` (the model path goes through the same `model_weights/` lookup
as the other weights and is checked before engine compilation as well).
Tests: `tests/test_swiftvr_distill.py` (CPU; the cases on the real weights run
when `model_weights/swiftvr-distill.pt` exists or `JASNA_SWIFTVR_DISTILL_MODEL`
points at the checkpoint) and `tests/test_main_modi.py`.

## Measurements

Linux, RTX 5080 16 GB. The GPU-wide peak includes about 1.9 GB of desktop
residency and is the maximum of a 1 s `nvidia-smi` poll. Default clip 90,
wavelet color correction, view smoothing at its default (15). The material is
480p (4930 frames) and 1080p (4203 frames); the output frame count matched the
input in every run.

Every measurement in this document was taken on `0.12.4+modi` or earlier. In
the `swiftvr-inline` runs among them, a backend that ran the BasicVSR++ upsample
in FP8 was enabled automatically and lowered jasna's own peak VRAM by about 0.9
to 1.7 GB. That backend was retired in `0.13.0+modi`, and BasicVSR++ now always
runs on the TensorRT path. The `swiftvr-inline` VRAM figures therefore understate
jasna's side by up to that margin, and combinations that were close to the 16 GB
limit may no longer fit. This has not been re-measured on `0.13.0+modi`.

### VRAM and speed

`flashvsr-inline` in the table is the inline mode of FlashVSR (a diffusion-based
secondary restoration, retired in `0.13.0+modi`); its measurements of that time
are kept as the reference for SwiftVR's speed.

| Material | Configuration | Wall time | GPU-wide peak |
|----------|---------------|-----------|---------------|
| 480p | primary only | 25.0 s | 3.8 GB |
| 480p | `swiftvr-inline` scale 4 | **102.2 s** | **12.7 GB** |
| 480p | `swiftvr-inline` scale 2 | **44.2 s** | **10.3 GB** |
| 480p | `swiftvr-inline` scale 4, color fix none | 97.7 s | 12.8 GB |
| 480p | `flashvsr-inline` scale 4 tiles 2 | 411.7 s | 14.4 GB |
| 480p | `flashvsr-inline` scale 2 | 100.7 s | 10.6 GB |
| 1080p | `swiftvr-inline` scale 4 | **137.0 s** | **13.9 GB** |
| 1080p | `swiftvr-inline` scale 2 | **54.1 s** | **11.2 GB** |

- Whole runs are about 4x (scale 4) and 2.3x (scale 2) faster than with
  FlashVSR inline. Net of the 25 s primary-only run, the secondary share is
  about 5x faster at scale 4 (387 to 77 s) and 4x at scale 2 (76 to 19 s).
  Earlier 1080p FlashVSR measurements: scale 2 127 s / 10.1 GB, scale 4 tiles 2
  556 s / 13.8 GB.
- Scale 4 at 1080p reaches 13.9 GB, a little over 2 GB below the ceiling.
  There is no strip tiling.
- View smoothing costs nothing measurable: `--swiftvr-view-window 0` gives
  53.8 s / 11.2 GB at 1080p scale 2 and 43.8 s / 10.3 GB at 480p scale 2 (0.3
  to 0.4 s from the default). The FlashVSR comparison rows and the 480p scale 4
  row are runs without the smoothing; the difference is within the same noise.
- The color correction costs about 4.6% of the wall time (102.2 s vs 97.7 s).
- `--no-swiftvr-accel` (bf16, 480p, scale 4): jasna warned and continued, the
  worker ran out of VRAM on the first clip (one retry, then a clip error), and
  the secondary thread's exception ended the run with exit code 1 after 13 s
  (no hang; 14.6 GB GPU-wide). As designed.

### Quality gates

- **Color drift** (per-channel median |Δmean| inside the pixels the secondary
  changed, against the primary-only output, 480p,
  `scripts/evaluation/flashvsr-color-fix-report.py`): uncorrected 0.765 to
  **wavelet 0.225 at scale 4, 0.224 at scale 2** (pass). FlashVSR's same metric
  is 1.73 to 0.25: SwiftVR drifts less uncorrected and lands at the same level
  corrected.
- **Temporal change** (adjacent-frame difference inside the changed region,
  relative to the primary-only output; a crude proxy without flow
  compensation): at 480p 1.021 at scale 4 and 1.029 at scale 2; at 1080p (every
  4th frame pair) 1.33 at scale 4 and 1.43 at scale 2. Scale 2 without view
  smoothing is 1.054 at 480p and 1.50 at 1080p, so the smoothing brings it
  close to scale 4 without reaching it. This proxy also counts the detail
  change that comes with subject motion and the 2-frame variation the
  smoothing does not address, so it falls less than the crop-level
  flow-warping error ratio.
- **Visual A/B** (the user's, 480p and 1080p): texture and detail at scale 4
  are on par with FlashVSR inline's output of the same material. Scale 2 is on
  par with scale 4 in temporal steadiness and texture, with no misplacement
  and no visible seam at the clip boundaries (every 74 frames). Smoothing at
  scale 4 loses no texture. Scale 2 without view smoothing is temporally less
  stable than scale 4, clearly visible on 1080p material.

### What determines temporal stability

The causes of the scale 2 unsteadiness were isolated on the primary-restored
crops of the 1080p material: 58 crop clips, 5085 frames. SwiftVR's
`restore_clip()` is run directly, its output gets the production wavelet color
correction, and it is compared against the primary-only crops
(bicubic-upscaled). The metric is the flow-warping error ratio (flow computed
once from the primary-only crops with SPyNet and applied to both; lower is
steadier over time), evaluated at 512px inside the crops' valid region.

| Variant | Flow-warping error ratio |
| --- | --- |
| scale 2 | 4.99 |
| scale 2, view smoothing (mirrored margins + clamp, the production setup) | 2.57 |
| scale 2, view smoothing (margins filled from the source frame, no clamp) | 2.24 |
| scale 4 | 2.16 |
| scale 4, view smoothing (margins filled from the source frame, no clamp) | 1.59 |

- **The input framing is the main cause:** a blur-only control (the output
  shifted by the same sub-pixel amounts as the smoothing) gives 4.23, so the
  drop to 2.2 to 2.6 comes from the stabilised input itself. On sharpness, the
  bilinear resample that maps the output back to the own grid for this
  evaluation halves the Laplacian variance, but the production blend does not
  take that path, and in view space the variance is kept (324 to 323).
- **The DiT generation is where the unsteadiness arises:** a TAE round trip
  alone, without the DiT, is steady even at scale 2 (ratio 1.26, first 20
  clips, 768px evaluation). The generation reacts to the input shifts.
- **Not the chunk boundaries:** pairs across a chunk boundary (output frames
  25, 49, 73) and all other pairs have the same ratio (3.758 and 3.763).
  Overlap (1 or 2 latents of the previous chunk as context) and a chunk length
  of 48 do not help.
- **Not FP8:** bf16 gives 3.75, the same (FP8 3.76).
- **Not the window size:** an 8x8 window, which restores the window shift at
  512px, does not help.
- **Weakening the generation removes texture too:** downscaling the input
  (128px then 4x: 3.11) or blurring it, scaling down the DiT prediction, and a
  lower timestep all lose as much sharpness as unsteadiness and do not reach
  scale 4.

### SwiftVR-side checks

The fork's `restore_clip()` was checked on an RTX 5080 with an 89-frame 256px
clip.

- Extracting the chunk processing out of `runner.py` left `restore_video()`'s
  PNG output bit-identical in all three configurations: bf16, FP8 +
  torch.compile at 4x, FP8 + torch.compile at 2x.
- The same 89 frames through `restore_clip()` are bit-identical to
  `restore_video()` in all three configurations (4k+1 frames, so the chunking
  is the same).
- Time per 90-frame clip (median after warmup) and peak VRAM (allocated /
  reserved):

| Configuration | 1 clip | Peak VRAM |
|---------------|--------|-----------|
| scale 4, FP8 + compile | 1.58 s (57 fps) | 7.9 / 8.6 GiB |
| scale 2, FP8 + compile | 0.41 s (217 fps) | 5.6 / 6.1 GiB |
| scale 4, bf16 (`restore_video`, 89 frames) | 4.2 s | 12.1 / 12.6 GiB |

Started from jasna's restorer as the real worker (random crops, color
correction and wire transfer included), startup takes about 7 s (model load
2 s, warmup 4 s), and a 90-frame clip 2.1 s at scale 4, 0.6 s at scale 2, and
3.9 s at scale 4 in bf16 (`--no-swiftvr-accel`).

## Implementation

- `jasna/restorer/swiftvr_common.py`: registration of `--swiftvr-*` and path
  resolution (no torch import).
- `jasna/restorer/swiftvr_inline_secondary_restorer.py`: the synchronous
  `SecondaryRestorer`. Worker spawn and handshake, wire I/O, RGB/BGR flips, the
  keep-window slice; it announces the view smoothing window through its
  `view_smoothing_window` attribute.
- `jasna/restorer/swiftvr_inline_worker.py`: the worker under the SwiftVR venv.
  Imports neither jasna nor lada (it can be carried over to lada-ex as is).
  Acceleration decision, model load, warmup, per-clip `restore_clip()` and color
  correction. The color-correction primitives (wavelet / AdaIN) are inlined. The
  worker of `--upscale swiftvr` (`swiftvr_frame_worker.py`) loads this file by
  path as well.
- `jasna/tracking/crop_view.py`: the crop view geometry (placements,
  smoothing, clamp, resampling into the view, sampling for the blend).
  `restorer/restoration_pipeline.py` reads the secondary restorer's
  `view_smoothing_window` and builds the view at the end of the primary stage,
  `pipeline_items.py` carries the placements as `view_placements`, and
  `blend_buffer.py` composites straight from the view only when they are set
  (0 or no attribute means the legacy path).
- `jasna/cli_modi.py` / `session_config.py` / `session_factory.py`: startup
  checks (rejection of `--frame-generation` and `--upscale`, the checks for an
  LTX model), config fields, restorer construction. The LTX window side is
  `jasna/ltx/window_restorer.py`.
- `scripts/build_nuitka.py`: copies the worker as a real file to
  `<dist>/jasna/restorer/`.
- Tests: `tests/test_swiftvr_inline.py` (stub worker: wire, flags, handshake,
  the color fix), `tests/test_main_modi.py` (choices and defaults),
  `tests/test_crop_view.py` (view geometry: the own placement reproduces the
  legacy path, round trip through a smoothed view, clamp coverage), the view
  path in `test_restoration_pipeline_modi.py` and `test_blend_buffer_modi.py`,
  and `tests/test_ltx_window_restorer_modi.py` (LTX windows).

Fork side: `restore_chunk()` in `swiftvr/runner.py` (shared with the offline
runner) and `restore_clip()` in `swiftvr/pipeline.py`.

## Acknowledgement

The scale 2 temporal stability fix (crop view smoothing) is due to a report and
reference implementation by [mioh-labs](https://github.com/mioh-labs/mioh).
They traced the flicker not to SwiftVR itself but to the framing of the crop
SwiftVR sees moving from frame to frame, and published the countermeasure
(smooth the crop's position and scale with a 15-frame moving average and map
the output back to the original box) together with the probe experiments and
the evaluation metrics. jasna's implementation places that geometry in the
pipeline's primary and blend stages; the mirrored margins and the clamp are
jasna's own design.

The SwiftVR distill model (`roi-distill-pilot-v1`) was trained by okatti, the
same author of mioh, as a student of SwiftVR, and published together with its
network definition at [`okatti/swiftvr-distill`](https://huggingface.co/okatti/swiftvr-distill)
under AGPL-3.0. Its integration into jasna follows the layout of the proposal
they submitted (PR #4 of this repository); the restorer frame (a synchronous
`SecondaryRestorer` reusing the crop view smoothing), the strength and
stabilization options and the choice of defaults are jasna's own design.

## Notes for Windows

Inline (`swiftvr-inline`) was verified on Windows 11 with an RTX 5060 Ti 16 GB
(2026-09-27, jasna `32168df`, SwiftVR fork `e7f186b`).

- Setup is the same as on Linux. Triton comes as `triton-windows` through
  `uv sync`; neither a C++ compiler nor dev headers are needed. Acceleration
  (FP8 DiT, torch.compile) passed its checks and was enabled.
  `--swiftvr-python` defaults to `<repo>/.venv/Scripts/python.exe`.
- Worker startup took 5 to 6 s of model load and 11 to 12 s of warmup (with the
  checkpoints in the page cache). The first time only, compiling Triton's probe
  kernel prints one line, `remark: ... instructions in function`, on the
  worker's stderr. It is harmless and gone once the kernel cache is warm.
- **It fits 16 GB.** Without `expandable_segments`, the whole-GPU peak at 1080p
  scale 4 was 13.2 GB (including 1.5 GB of desktop residents, out of 15.9 GB),
  leaving 2.7 GB of headroom. More resident usage raises it by as much (14.2 GB
  in a run with 2.5 GB resident).
- **`--no-swiftvr-accel` (bf16) completed instead of stopping with an
  out-of-memory error** (480p, scale 4), unlike on Linux. It took about 1.9x
  the accelerated wall time, and the whole-GPU peak of 15.6 GB sat at the
  card's limit (15.9 GB). Whether the Windows driver's CUDA Sysmem Fallback
  (on by default) spilled the shortfall to system RAM, or the primary's small
  VRAM at 480p just left enough room, was not isolated. With Sysmem Fallback
  disabled or on larger inputs it can still run out of memory.
- In PowerShell, set the test-only variable `JASNA_SWIFTVR_COLOR_FIX` with
  `$env:JASNA_SWIFTVR_COLOR_FIX="none"` and clear it after the run with
  `Remove-Item Env:JASNA_SWIFTVR_COLOR_FIX` (left in the shell it applies to
  every later run). In Git Bash, `JASNA_SWIFTVR_COLOR_FIX=none jasna ...`
  passes it for one command.
- View smoothing is GPU work on jasna's side only, so nothing about it is
  Windows-specific. Its cost was within noise, as on Linux.

Measurements (Windows 11, RTX 5060 Ti 16 GB. The inputs differ from Linux, with
10661 frames at 480p and 6242 at 1080p, so do not compare wall times with the
Linux table above. The whole-GPU peak is the maximum of `nvidia-smi` polled
every 0.5 s and includes 1.4 to 1.6 GB of desktop residents. GB is MiB / 1024.
Output frame counts matched the input in every run):

| Input | Configuration | Wall time | Whole-GPU peak |
|-------|---------------|-----------|----------------|
| 480p | primary only | 114 s | 3.7 GB |
| 480p | `swiftvr-inline` scale 4 | 671 s | 12.8 GB |
| 480p | `swiftvr-inline` scale 2 | 280 s | 9.8 GB |
| 480p | `swiftvr-inline` scale 4, color fix none | 613 s | 13.0 GB |
| 480p | `swiftvr-inline` scale 4, `--no-swiftvr-accel` | 1287 s | 15.6 GB |
| 1080p | `swiftvr-inline` scale 4 | 477 s | 13.2 GB |
| 1080p | `swiftvr-inline` scale 2 | 189 s | 10.4 GB |
| 1080p | `swiftvr-inline` scale 2, `--swiftvr-view-window 0` | 197 s | 10.4 GB |

- Color correction costs about 9.5% of wall time (671 s vs 613 s), more than
  Linux's 4.6%.
- The `--no-swiftvr-accel` row was measured with 2.9 GB of desktop residents.
- Color drift (480p, against the primary-only output, measured every 10th frame
  over a shared mask of the pixels the uncorrected output changed; the mask
  differs from the Linux gate, so do not compare absolute values): per-channel
  median |Δmean| went from 3.98 uncorrected to 0.71 with wavelet at scale 4 and
  0.66 at scale 2 (pass; wavelet is below uncorrected in over 94% of frames).
- Visual check (user): the scale 4 and scale 2 outputs (with and without view
  smoothing), side by side with FlashVSR inline on the same inputs, showed no
  problems.

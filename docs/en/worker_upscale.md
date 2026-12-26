# Whole-frame upscaling with SwiftVR / RelayVSR (`--upscale swiftvr` / `relayvsr`, `+modi`)

`--upscale swiftvr` and `--upscale relayvsr` upscale whole frames with SwiftVR or RelayVSR. They
are this fork's additions to upstream's `--upscale` (`span`, `realplksr`, `rtx-super-res`,
`dlss5`). Each one puts a worker that runs in its own venv at the output of the restoration
pipeline. They are far slower than the other upscalers, so they suit short videos, excerpts and
low-resolution sources.

> The separate command `jasna-postprocess` (up to `0.12.4+modi`) was retired in `0.13.0+modi`.
> To upscale a video that is already restored, use `--restoration-model-name none`, which upstream
> added in v0.13.0 (see [Upscaling a restored video afterwards](#upscaling-a-restored-video-afterwards)).
> The old command's arguments are mapped in
> [appendix C of changes_vs_upstream.md](changes_vs_upstream.md#appendix-c-consolidation-since-0124modi).

## Usage

```bash
# Restore and upscale in one run (the primary can be BasicVSR++ or LTX)
jasna --input in.mp4 --output out.mp4 \
    --upscale relayvsr --upscale-height 1080 --relayvsr-repo ~/RelayVSR
jasna --input in.mp4 --output out.mp4 \
    --upscale swiftvr --upscale-height 1080 --swiftvr-repo ~/SwiftVR
```

- **Height.** `--upscale-height` is an even number from 480 to 4320; the width keeps the aspect
  ratio. A video that is already that tall is not upscaled.
- **Options.** `--swiftvr-repo`, `--swiftvr-python`, `--swiftvr-model-dir`, `--swiftvr-accel` and
  `--relayvsr-*` are the arguments of the secondary restoration. `--upscale-swiftvr-tile` and
  `--upscale-swiftvr-window` are for whole frames only.
- **Order.** With an LTX model and `--upscale relayvsr`, `--upscale-order before` does the upscale
  before the restoration (see
  [Upscaling before the LTX restoration](#upscaling-before-the-ltx-restoration---upscale-order-before)).
- **Not combinable.** `--secondary-restoration` (anything but `none`) and `--frame-generation`: the
  worker shares the GPU with the restoration, so nothing else is put beside it. The limits of
  `--upscale` in general (`--segments`, `--stream`) apply as well.
- **Worker lifetime.** It starts for the first video that is upscaled and is reused for the later
  videos of a folder input.
- **GUI.** Not offered; CLI only.

### Upscaling a restored video afterwards

`--restoration-model-name none` is upstream's mode that detects and restores nothing and applies
only the whole-video steps (`--upscale`, `--frame-generation` and so on). Use it to upscale
without restoring again, or to redo the output with other upscale settings or another codec.

```bash
# Pass 1: restore only (the video is encoded once more, so write it at a high bitrate)
jasna --input in.mp4 --output restored.mkv --encoder-settings cq=16

# Pass 2: SwiftVR on whole frames
jasna --input restored.mkv --output out.mkv --restoration-model-name none \
    --upscale swiftvr --upscale-height 2160 --swiftvr-repo ~/SwiftVR

# Pass 2: RelayVSR on whole frames
jasna --input restored.mkv --output out.mkv --restoration-model-name none \
    --upscale relayvsr --upscale-height 2160 --relayvsr-repo ~/RelayVSR
```

The worker does not share VRAM with a restoration here, so the combinations that do not fit 16 GB
beside a restoration (see [Beside an LTX primary](#beside-an-ltx-primary)) go through in two passes.

## SwiftVR on whole frames (`--upscale swiftvr`)

[SwiftVR](swiftvr.md) is the one-step diffusion video restorer the secondary restoration runs on
256px mosaic crops. `--upscale swiftvr` runs it on whole frames. It is far slower than the other
upscalers: about 1.9 frames per second for 1080p to 2160p on an RTX 5060 Ti (see
[Measurements](#measurements)). It suits short videos and excerpts.

### Requirements

The same checkout, checkpoint and venv as the SwiftVR secondary restoration; the setup is in
[swiftvr.md](swiftvr.md#requirements).

| Option | Default | Meaning |
|---|---|---|
| `--swiftvr-repo` | (required) | Checkout of the fork `sh202603/SwiftVR`. |
| `--swiftvr-python` | the Python of `<repo>/.venv` | Python of the SwiftVR venv. |
| `--swiftvr-model-dir` | `<repo>/checkpoints` | Checkpoint directory. |
| `--swiftvr-accel` / `--no-swiftvr-accel` | on | FP8 DiT and torch.compile. The worker drops whatever is unavailable, with a warning. |
| `--upscale-swiftvr-tile` | `1.25` | Largest tile in megapixels after upscaling. Decides the VRAM. |
| `--upscale-swiftvr-window` | `89` | Frames restored per call. |

### How it works

SwiftVR's VRAM follows the output pixels of one call, and a whole 4K frame in one call does not
fit a consumer GPU. The `restore_clip()` jasna uses also keeps no state between calls. So the
frame is cut into tiles in space and the video into windows in time, and one call restores one
tile of one window.

- **Tiles**: the frame is divided evenly into rectangles, as few as keep each tile's output
  within `--upscale-swiftvr-tile`; neighbours share at least 96 output pixels. 1080p at 2x is
  4 columns by 2 rows, 8 tiles of 528×576, which is 1.12 times the frame's pixels. Shared pixels
  are mixed with linear weights.
- **Windows**: 89 frames per window, 16 of them shared with the next. Of the shared frames, the
  first 5 come from the earlier window, the last 5 from the later one, and the middle 6 are mixed
  linearly. The start of a window is generated without past context; the overlap keeps that part
  out of the output. The numbers are those of the main pipeline's clip boundaries.
- **Factor**: SwiftVR upscales 2x or 4x only. It generates at 2x when the target height is at
  most 2.5 times the input's, else at 4x, and a bicubic resize makes up the difference. 1080p to
  1440p is generated at 2x and shrunk, 2.25 times the pixels the output has.
- **Color correction**: the blended frame gets a wavelet correction against the bicubic-upscaled
  input frame. It is the function of the SwiftVR secondary restoration and always on
  (`JASNA_SWIFTVR_COLOR_FIX` overrides it for verification).

The tiles and the color correction run in a worker of the SwiftVR venv
(`jasna/restorer/swiftvr_frame_worker.py`); the windows and their crossfade are jasna's writer
(`jasna/upscale/clip_writer.py`). The worker starts once and serves every video of a folder
batch. When the frame size or the factor changes, torch.compile recompiles during that video's
first window.

### Measurements

Windows 11, RTX 5060 Ti 16 GB, 2026-11-17, measured with `jasna-postprocess` of `0.12.4+modi`
(the worker alone, without a restoration: what `--restoration-model-name none` is now). SwiftVR fork `137de20`, FP8 and torch.compile on,
default tile and window. The whole-GPU peak is the largest `nvidia-smi` reading at 0.5 s
intervals and includes the desktop (about 3.5 GB).

| Input | Output | Factor and tiles | Time per window | Whole-GPU peak |
|---|---|---|---|---|
| 1080p, 180 frames | 3840×2160 | 2x, 4×2 (528×576) | 89 frames: restore 33.7 s + blend and transfer 5.5 s | 15.3 GB |
| 720p, 60 frames | 2560×1440 | 2x, 2×2 (672×384) | 60 frames: restore 10.3 s + blend and transfer 1.9 s | not measured |
| 480p, 60 frames | 2562×1440 | 4x, 3×2 (304×256) | 60 frames: restore 49.5 s (recompilation included) + blend and transfer 2.9 s | not measured |

- 1080p to 2160p advances 73 frames per window of about 39 s: about 1.9 frames per second in
  steady state, or about 16 minutes for one minute of 30 fps video.
- The worker started with a model load of about 6.5 s and a warmup of 7 to 41 s; the spread is
  the torch.compile cache.
- The 15.3 GB peak is close to the 16 GB limit. With a larger desktop footprint, or on a 12 GB
  card, lower `--upscale-swiftvr-tile` (more tiles, slower).
- The frame counts and the audio packet counts of all three outputs match their inputs.
- The 720p and 480p rows ran back to back in one folder batch: the same worker handled the
  change of factor and tile shape.

Seams in the 1080p output, measured:

- **Window boundaries**: the output's frame-to-frame difference divided by the input's is 0.995
  on average (1.009 at most) over the shared frames and 0.997 (1.021 at most) elsewhere.
  Nothing jumps at a boundary. The measure is coarse, dominated by the subject's motion, and does
  not capture a mismatch in texture.
- **Tile boundaries**: the difference from the bicubic-upscaled input (the amount of generated
  detail) is about 9% lower than its surroundings in 3 of the 4 shared bands, and equal in the
  fourth. The two tiles' results are averaged there, so a band holds slightly less detail.

The user reviewed this 1080p to 2160p output by eye and found no problem. Another real video
(720p to 1080p, 1763 frames) ran at 4.3 frames per second, and its result looked good.

## RelayVSR on whole frames (`--upscale relayvsr`)

[RelayVSR](https://github.com/kopperx/RelayVSR) is a streaming video super-resolution model. A
large model (Wan) restores a keyframe every few frames, and a small decoder fills in the frames
between two keyframes. `--upscale relayvsr` runs it on whole frames. On an RTX 5060 Ti, 1080p to
2160p runs at about 1.7 frames per second with the defaults (see
[RelayVSR measurements](#relayvsr-measurements)).

### What RelayVSR needs

RelayVSR pins another torch than jasna (2.10, CUDA 12.8), so it runs in a venv of its own.

1. Clone the fork [sh202603/RelayVSR](https://github.com/sh202603/RelayVSR) (branch
   `windows-support`). Upstream has neither the `build_stream()` jasna calls nor the 2x
   checkpoints. Weight streaming (`--relayvsr-wan-offload`) is in the fork since `d21ecae` of
   2026-12-06: update an older checkout with `git pull`. `3decc41` (2026-12-07) behaves like
   `d21ecae` as far as jasna is concerned
   ([Measured with the fork at `3decc41`](#measured-with-the-fork-at-3decc41)). The tip is now
   `a2e5896` (2026-12-26), which adds the INT8 settings `--relayvsr-fast` uses
   ([INT8 inference](#int8-inference---relayvsr-fast)). None of these updates changed the
   dependencies, so `uv sync` need not be run again.
2. Run `uv sync --locked --extra cu128` in the checkout.
3. Put the checkpoints into `weights/`. Each factor has its own pair; the pair of the factor you
   use is enough.

| Factor | Files | Download |
|---|---|---|
| 2x | `wan_x2.safetensors`, `flash_x2.safetensors` | `uvx hf download lightx2v/RelayVSR_X2 wan_x2.safetensors flash_x2.safetensors --local-dir weights` |
| 4x | `wan.safetensors`, `flash.safetensors` | `uvx hf download kopper/RelayVSR wan.safetensors flash.safetensors --local-dir weights` |

| Option | Default | Meaning |
|---|---|---|
| `--relayvsr-repo` | (required) | Checkout of the fork `sh202603/RelayVSR`. |
| `--relayvsr-python` | the Python of `<repo>/.venv` | Python of the RelayVSR venv. |
| `--relayvsr-weights-dir` | `<repo>/weights` | Where the checkpoints are. |
| `--relayvsr-window-size` | `16` | Keyframe interval + 1. Larger is faster, and drifts further from the input where the motion is fast. |
| `--relayvsr-wan-weights` | `fp8` | `fp8`, `bf16`. The Wan weights where `--relayvsr-fast` is not in use. `fp8` needs an RTX 40 series or newer GPU; elsewhere the worker warns and runs `bf16`. `bf16` gives RelayVSR's reference output. |
| `--relayvsr-kv-cache` | `auto` | `auto`, `gpu`, `cpu`. Where the Wan K/V cache lives. `auto` puts it on the GPU only when it fits beside the VRAM jasna takes after the video has begun. |
| `--relayvsr-kv-cache-dtype` | `native` | `native`, `int8`. `int8` halves the cache and changes the output slightly. |
| `--relayvsr-wan-offload` | `auto` | `auto`, `on`, `off`. Keeps the Wan weights in host memory and streams them to the GPU ahead of the computation ([Weight streaming](#weight-streaming---relayvsr-wan-offload)). The output is the same and the worker takes less VRAM. |
| `--relayvsr-fast` | `auto` | `auto`, `on`, `off`. Runs RelayVSR with the settings of its `--fast` (INT8 weights and attention, among others; [INT8 inference](#int8-inference---relayvsr-fast)). Faster, with slightly different frames. `auto` uses them with a checkout of the fork at `a2e5896` or later and not with an older one. |

### How RelayVSR runs

- **The state spans the video.** RelayVSR keeps the Wan K/V cache until the video ends. Cutting
  the video into windows, as for SwiftVR, would throw that context away, so there are no tiles,
  no overlapping windows and no crossfade: the frames go in one by one, in order.
- **The output comes late.** A frame is emitted once the keyframe after it exists. The first 16
  frames come out together after the 16th was read, then 15 frames per 15 frames (with
  `--relayvsr-window-size 16`). jasna's writer (`jasna/upscale/stream_writer.py`) keeps the
  timestamps of the frames that have not come out yet, in order.
- **Factor.** RelayVSR upscales 2x or 4x only, and the factor belongs to the pair of
  checkpoints. It is chosen as for SwiftVR: 2x when the target height is at most 2.5 times the
  input, else 4x, and a bicubic resize covers the rest.
- **Memory follows the generated pixels.** The K/V cache dominates: about 12 GB in bf16 when
  2160p is generated. `auto` looks at the free VRAM when the video starts and keeps the cache in
  host memory when it does not fit (the same output).
- **The place of the K/V cache leaves room for jasna.** The worker looks at the free VRAM at the
  first frame of the video and cannot see what jasna takes after that (the encoder, the output
  frames and, with LTX, the decode of the windows). So jasna tells the worker with every video
  what it expects to take, and the worker puts the cache on the GPU only when it fits beside that.
  The expectation comes from measurements: a part that grows with the output pixels, the decode
  of an LTX window (2.5 GiB at 512 px, 7.0 GiB at 768 px) and 1 GiB to spare. An explicit `gpu`
  or `cpu` skips this. On Windows the worker reads the free memory of the whole card (NVML), and
  decides also when jasna expects to take nothing (since 2026-12-14): under WDDM `cudaMemGetInfo`
  does not count other processes, so it does not see what jasna itself uses
  ([Weight streaming measured on Windows](#weight-streaming-measured-on-windows)).
- **Generating above 2160p.** 720p to 2160p generates 5120x2880 at 4x and shrinks it; 1440p to
  2160p generates the same size at 2x. The cache is about 1.8 times that of 2160p, so such a
  video gets a warning when it starts. These combinations have not been measured.

The worker (`jasna/restorer/relayvsr_frame_worker.py`) starts once in the RelayVSR venv, and a
folder batch shares it across its videos. A video of the other factor makes the worker load the
other pair of checkpoints (about 8 seconds here).

### RelayVSR measurements

Windows 11, RTX 5060 Ti 16 GB, 2026-11-17, with `jasna-postprocess` of `0.12.4+modi` like the
SwiftVR measurements. RelayVSR fork `77be23e`. The speed is the time the
worker spent on one video, so it includes decoding, the transfer and encoding. The GPU peak is
the maximum of `nvidia-smi` polled every 0.5 s and includes the desktop (about 3.0 GB).

151 frames of 1920x1080 to 3840x2160 (2x):

| Settings (changes from the defaults) | Speed | K/V cache | GPU peak |
|---|---|---|---|
| none (`fp8`, `auto`, `native`, window 16) | 1.69 fps | host memory | 13.2 GiB |
| `--relayvsr-window-size 32` | 2.38 fps | host memory | 11.9 GiB |
| `--relayvsr-kv-cache-dtype int8` | 0.72 fps | GPU (chosen by `auto`) | 15.6 GiB |
| `--relayvsr-kv-cache gpu --relayvsr-kv-cache-dtype int8` | 0.73 fps | GPU | 15.6 GiB |
| the same with `--relayvsr-window-size 32`, `--upscale-strength 0.8` | 0.86 fps | GPU | 15.5 GiB |

- **The defaults are the fastest here.** The three runs with the K/V cache on the GPU hit the
  16 GB limit and ran slower than the defaults. That includes the run with `int8` alone: the
  smaller cache made `auto` choose the GPU. `auto` only sees the free VRAM at the start of the
  video, so what is allocated later (jasna's encoder, for one) and a desktop that holds much VRAM
  put its estimate off. The `fp8`, `gpu`, `int8` combination the RelayVSR README recommends for
  16 GB cannot be recommended through jasna on this machine.
- **A larger window is faster and drifts further from the input.** The PSNR of the output,
  shrunk to 1080p, against the input was 34.3 dB on average (minimum 26.8 dB) with window 16 and
  29.7 dB (minimum 20.4 dB) with window 32. The drop is where the motion is fast. These are
  numbers of one clip; which one looks better has not been judged.
- **Folder input.** 48 frames each of 1440x1080 (2x, 1.56 fps) and 720x540 (4x, 2.12 fps) ran
  one after the other on the same worker, across the change of factor. Both generate 2880x2160;
  the peak was 13.9 GiB.
- **Startup.** Loading the checkpoints took about 7 seconds, and about 10 seconds passed from
  spawning the worker to the start of the first video.
- **The worker does not change a pixel.** For 33 frames of 360x270, running RelayVSR's
  `build_stream()` directly and going through the worker gave the same value for every pixel of
  every frame.
- The frame count and the audio packet count of every output match the input. Compared one frame
  off, the PSNR falls to 23.1 dB, so the frames are in the input's order.

### Compared with SwiftVR

On the same day and machine, both upscaled 180 frames of a restored native 1080p video to 2160p,
both encoded with `cq=16`. RelayVSR's GPU peak is lower than in the table above because the
desktop held about 1.75 GiB this time.

| | SwiftVR (defaults) | RelayVSR (defaults) | RelayVSR window 32 | RelayVSR `bf16` |
|---|---|---|---|---|
| Speed (without startup) | 1.81 fps | 1.74 fps | 2.38 fps | 0.79 fps |
| Startup (load and warmup) | 34.9 s | 7.1 s | 7.1 s | 6.4 s |
| Whole run | 155 s | 119 s | 91 s | 244 s |
| GPU peak | 13.3 GiB | 12.1 GiB | 12.3 GiB | 15.2 GiB |
| Peak host memory of the worker | 19.5 GiB | 17.7 GiB | 17.7 GiB | 19.6 GiB |
| Agreement with the input (PSNR of the shrunk output, mean / minimum) | 37.3 / 32.9 dB | 36.4 / 33.8 dB | 33.8 / 18.5 dB | 36.3 / 33.8 dB |
| Sharpness (Laplacian variance, relative to bicubic) | 41.9 | 8.1 | 7.5 | 8.3 |

- **With the defaults, speed and VRAM are about the same.** The difference is the startup:
  RelayVSR has no torch.compile warmup and starts about 28 seconds sooner.
- **Both use close to 20 GiB of host memory.** RelayVSR keeps the K/V cache there; SwiftVR keeps
  the tiles of one window on the CPU.
- **SwiftVR adds about five times the high frequencies.** This is the largest difference in the
  numbers. The agreement with the input is about the same.
- **With window 32 some frames drift far from the input.** The minimum fell to 18.5 dB. The
  default of 16 is recommended.
- **`bf16` is slow on 16 GB.** The VRAM filled up to the limit and the speed more than halved.
  Its numbers are about those of `fp8`.

The user reviewed the outputs of this comparison by eye and judged SwiftVR's and RelayVSR's
results to be on the same level.

## Upscaling before the LTX restoration (`--upscale-order before`)

With an LTX model and `--upscale relayvsr`, the default order (`after`) restores at the source
resolution and RelayVSR then upscales the restored frames. `--upscale-order before` swaps the two:
LTX restores on frames that are already upscaled, and what it restores does not pass through
RelayVSR afterwards.

```bash
jasna --input in.mp4 --output out.mp4 --restoration-model-name ltx \
    --upscale relayvsr --upscale-height 1080 --relayvsr-repo ~/RelayVSR --upscale-order before
```

### The order of the work

The job runs in three steps.

1. **Upscale.** RelayVSR upscales the source video with its mosaics still in place, and the result
   is written as an intermediate file into the job's saved work (`.<output name>.jasna-resume`).
   The worker then stops and leaves its VRAM to LTX.
2. **Detect.** The LTX scan detects the mosaics on the frames of the source video and maps what it
   finds to the upscaled size. Tracks, crops and canvases are planned in upscaled coordinates.
3. **Restore.** Encode and compose read the frames of the intermediate file. The timestamps and
   the audio of the output are those of the source video.

Only the detection reads the source video because RelayVSR redraws the mosaic blocks, and the
detection breaks up on the upscaled frames. On four clips the scan was run on the source video, on
the video upscaled by RelayVSR and on the video brought to the same size with bicubic scaling
(Linux, RTX 5080, `rfdetr-v6`, 2026-12-19).

| Clip | Scanned | Frames with a detection | Tracks | IoU with the boxes of the source (mean) |
|---|---|---|---|---|
| 720x480, 890 frames | source | 890 | 2 | |
| | RelayVSR to 1620x1080 | 890 | 2 | 0.94 |
| | bicubic to 1620x1080 | 890 | 2 | 0.99 |
| 852x480, 767 frames | source | 767 | 2 | |
| | RelayVSR to 1916x1080 | 767 | 2 | 0.91 |
| | bicubic to 1916x1080 | 767 | 2 | 0.98 |
| 1280x720, 662 frames | source | 661 | 8 | |
| | RelayVSR to 1920x1080 | 610 | 22 | 0.37 |
| | bicubic to 1920x1080 | 662 | 9 | 0.94 |
| 640x480, 11,641 frames | source | 9,224 | 16 | |
| | RelayVSR to 1440x1080 | 8,853 | 57 | 0.84 |
| | bicubic to 1440x1080 | 9,231 | 17 | 0.99 |

The bicubic video keeps almost all of the detection, so what breaks it is RelayVSR's redrawing and
not the size of the frame.

### Measured with both orders

Linux, RTX 5080 16 GB, 2026-12-19. LTX is kukkiri's `kiyo-ltx-v1.1` (512 px canvas), the output is
HEVC at `cq=16`, worker defaults. Wall clock is process start to exit; the whole-GPU peak is the
maximum of `nvidia-smi` polled every 0.5 s and includes about 1.6 GiB of the desktop.

| Clip | Wall clock, `after` | Wall clock, `before` | of which upscale | of which LTX | Whole-GPU peak (`after` / `before`) | Intermediate file |
|---|---|---|---|---|---|---|
| 720x480, 890 frames (29.7 s) | 66.6 s | 68.3 s | 31.0 s | 34.0 s | 13.77 / 13.79 GiB | 51 MB |
| 852x480, 767 frames (25.6 s) | 64.5 s | 63.3 s | 30.7 s | 29.6 s | 13.56 / 13.57 GiB | 36 MB |
| 1280x720, 662 frames (26.5 s) | 110.6 s | 97.4 s | 53.0 s | 41.3 s | 13.95 / 13.91 GiB | 20 MB |
| 640x480, 11,641 frames (388.5 s) | 596.2 s | 617.5 s | 302.8 s | 311.5 s | 14.26 / 14.20 GiB | 586 MB |

The K/V cache was on the GPU in every run. The 720x480 clip was also measured once with `before`
right after the test suite, and took 85.4 s then (upscale 45.1 s). For all four clips the frame
count and the video timestamps of the output equal those of the `after` output, and for the
640x480 clip, the one with audio, the number of audio packets (12,137) equals the input's.

The user compared, for the same four clips, the output of the `before` processing with the output
of `after` in side-by-side videos whose left and right were not disclosed.

- 720x480: about the same, `before` more natural; `after` slightly too sharp.
- 852x480: about the same, the fingers slightly sharper with `before`, which the user preferred.
- 1280x720: no difference that could be told.
- 640x480 (6 min 28 s): about the same, `before` more natural. In one scene something that looked
  like a mosaic showed for a moment with `before` (judged acceptable).

These were outputs of a prototype in which only the detection was switched to the source video.
Between the output of `--upscale-order before` and the prototype's the PSNR is 50.4 to 55.4 dB on
the four clips (LTX output varies slightly from run to run, so the two are not equal pixel for
pixel).

### Measured at `0.13.2+modi`

Linux, RTX 5080 16 GB, 2026-12-20, the configuration of the table above.

Since `0.13.2+modi` the VRAM limit for decoding LTX windows (the memory plan's `decode budget`)
comes from a plan made for the frame size after the upscale. The upscale has ended before LTX is
on the GPU, so the plan counts no upscaler. In a job that upscales 720x480 to 1620x1080, the video
decoder and the frames in flight the plan counts go from 34 MiB to 173 MiB. `plan=` in the
`memory decision decode budget` lines of the log was 11,964 to 12,256 MiB in the `before` runs and
12,640 MiB with the same LTX configuration without an upscale. A `before` job does not print the
memory plan lines of the job start (`memory plan ...`).

| Clip | Wall clock, `before` | of which upscale | of which LTX | Whole-GPU peak | PSNR against the output of `0.13.1+modi` |
|---|---|---|---|---|---|
| 720x480, 890 frames | 73.2 s | 35.2 s | 34.7 s | 13.84 GiB | 53.6 dB, 56.1 dB (two runs) |
| 852x480, 767 frames | 69.7 s | 36.4 s | 30.1 s | 13.63 GiB | 56.2 dB, 58.4 dB (two runs) |
| 1280x720, 662 frames | 107.7 s | 59.1 s | 45.1 s | 13.94 GiB | 54.7 dB |
| 640x480, 11,641 frames | 650.9 s | 316.4 s | 313.5 s | 14.32 GiB | 54.8 dB |

`after` on the 720x480 clip took 72.2 s (68.1 s in the LTX stage). The lower two rows were
measured once, right after the test suite.

The wall clock is 5 to 33 s longer than in the table of 2026-12-19. The 852x480 clip, run the
same day under the same conditions with `0.13.1+modi` too, took 71.4 s (upscale 37.9 s, LTX
30.2 s), about the same as the 69.7 s of `0.13.2+modi`; the other three clips were not measured
again with `0.13.1+modi`. That day the worker took 6.6 to 9.0 s to load its weights (2.5 s on 2026-12-19), while
the time it spends on the 767 frames was 26.6 s (`0.13.1+modi`) and 27.3 s (`0.13.2+modi`),
against 26.4 s on 2026-12-19. Two runs of `0.13.1+modi` (2026-12-19 and 2026-12-20) differ by a
PSNR of 55.8 dB, the same level as the last column.

For the 1280x720 clip the LTX plan now has 9 tracks and 16 windows (8 tracks and 15 windows with
`0.13.1+modi`).

For all four clips the number of video packets equals the input's. The video timestamps differ
from the input's by 0.0 ms on three clips and by the same 33 ms in every frame of the 640x480
clip, as they do with `0.13.1+modi`. The number of audio packets of the 640x480 clip (12,137)
equals the input's.

A 1920x1080 clip with audio (899 frames) was also run once with an upscale to a height of 1440.
The worker kept the K/V cache in host memory, and the wall clock was 215 s (upscale 170.1 s, LTX
39.3 s). The output has 899 frames of 2560x1440 and the input's number of audio packets (1,454).
The audio of this clip starts 1.046 s before the video, and the `.mkv` output moves both streams
back by the same amount so that the audio starts at 0 s. Relative to the start of the audio, the
video timestamps equal the input's within 0.5 ms, and they equal those of the default
configuration without an upscale.

The job was interrupted with SIGINT once during the upscale and once during LTX, and resumed (the
720x480 clip). After the first interruption only the unfinished intermediate file was left, and
the second run did the upscale again from the start (35.5 s). The third run printed
`Reusing the upscaled video saved for this job (890 frames)`, skipped the upscale, wrote 890
frames and removed the saved work.

### `before` measured on Windows

Windows 11, RTX 5060 Ti 16 GB, driver 621.40, 2026-12-20 (`0.13.2+modi`). LTX is kukkiri's
`kiyo-ltx-v1` (512 px canvas), with the default output and worker settings. Each row is a single
run, and the whole-GPU peak includes the desktop.

| Clip and output | Order | Wall clock | of which upscale | of which LTX | Whole-GPU peak | K/V cache | Intermediate file |
|---|---|---|---|---|---|---|---|
| 720x480, 890 frames, to 1620x1080 | `after` | 158 s | | | 13.1 GiB | GPU | |
| the same | `before` | 159 s | 72.9 s | 80.5 s | 12.8 GiB | GPU | 51 MB |
| 1920x1080, 899 frames with audio, to 2560x1440 | `before` | 480 s | 379.7 s | 94.7 s | 13.5 GiB | host memory | 84 MB |

Alternating `before` with `0.13.1+modi`, two runs each, gave means of 159.3 s (`0.13.1+modi`) and
159.5 s (`0.13.2+modi`).

For the upscale to 1440p the K/V cache (11.2 GiB) and its headroom (3.5 GiB) did not fit into the
free memory (12.9 GiB as NVML reports it) beside what jasna itself reserves (3.3 GiB), so the cache
went to host memory, as it did on Linux with the same configuration.

The number of frames, the number of audio packets (1,454) and the offset between audio and video
equal the input's. Resuming after an interruption during the upscale and during LTX worked as on
Linux. The user looked at the three outputs and found no problem.

### The intermediate file

- **Format.** HEVC (`cq=16` with NVENC). Its bitrate ceiling does not follow the bitrate of the
  source video; it is 1 bit per pixel per frame (about 62 Mbit/s for 1080p at 30 fps).
  For the clips measured above it came to 45 to 103 MB per minute of video.
- **Place and lifetime.** It is kept in the job's saved work (`render/upscaled/`) and goes away
  with the saved work when the job is done. With `--working-directory` it is under that directory.
- **Resume.** A job interrupted after the upscale has finished resumes at LTX with the same
  command and reuses the intermediate file. A job interrupted during the upscale does the upscale
  again from the start.
- **Changed settings.** Changing output settings such as the codec or the CQ keeps the
  intermediate file and the saved LTX work. Changing `--upscale-height`, `--upscale-strength`,
  `--relayvsr-window-size`, `--relayvsr-wan-weights` or `--relayvsr-kv-cache-dtype`, or whether
  `--relayvsr-fast` is in use, no longer matches the saved work, and jasna asks whether to discard
  it.
- **Effect on the picture.** The parts that are not restored are encoded twice, once in the
  intermediate file and once in the output. Between the intermediate file and the output
  (`cq=16`), the luma PSNR of the parts that were not restored was 50.1 to 52.8 dB (the four clips
  above, measured on the prototype).

### Limits of `before`

- Only with `--upscale relayvsr` and an LTX model. `--upscale swiftvr`, BasicVSR++ and
  `--restoration-model-name none` are startup errors.
- The limits of `--upscale` stay (`--secondary-restoration`, `--frame-generation`, `--segments`
  and `--stream` cannot be combined).
- The worker is started again for every video, because it is stopped after each upscale to leave
  its VRAM to LTX. With a folder input every video adds the loading of the weights (2.6 s on this
  machine).
- LTX plans at the upscaled size, so the same mosaic gets a larger crop. A mosaic that fits the
  512 px canvas in the source video can become one that `--ltx-large-canvas` applies to (a crop
  over 640 px).
- The margin by which a detected outline is widened is a fixed number of pixels (20 px), so it is
  relatively narrower on upscaled frames. On the bicubic videos the area of the outlines was 0.78
  to 0.92 times that of the source video.
- Not measured: VR, upscaling to 2160p, the 768 px canvas, the `--ltx-auto-split` route that sends
  small mosaics to BasicVSR++, the official LTX weights, the intermediate file with encoders other
  than NVENC.

## Beside the restoration

The measurements below ran the worker inside the same run as the restoration (`0.12.4+modi`).

### Measured beside the restoration

Linux, RTX 5080 16 GB, 2026-11-28. BasicVSR++ primary without a secondary restoration, a 640x480
input of 1,950 frames (65 s), worker defaults. Wall clock is process start to exit, engine and model
loading included. The whole-card peak is the maximum of `nvidia-smi` polled every 0.5 s and includes
the desktop (about 2.3 GiB).

| `--upscale` | Output | Wall clock | Whole-card peak |
|---|---|---|---|
| none | 640×480 | 11.5 s | 5.2 GiB |
| `rtx-super-res` | 1440×1080 | 12.4 s | 5.6 GiB |
| `swiftvr` | 960×720 | 92.7 s | 14.4 GiB |
| `swiftvr` | 1440×1080 | 71.6 s | 14.5 GiB |
| `relayvsr` | 1440×1080 | 64.7 s | 13.0 GiB |
| `swiftvr` | 2880×2160 | 303.7 s | 15.0 GiB |
| `relayvsr` | 2880×2160 | 219.7 s | 14.0 GiB |

- All seven cases finished, each with 1,950 output frames.
- `swiftvr` at 2160p reached the limit of the 16 GB card: jasna moved frames to host memory 21 times
  (697 MiB in total). No other case did. Where there is no headroom, lower `--upscale-swiftvr-tile`
  or split the job into two passes with `--restoration-model-name none`.
- The K/V cache of `relayvsr` sat on the GPU at 1080p and in host memory at 2160p (`auto`).
- `swiftvr` at 720p generates the same 2x frame (1280x960) as at 1080p and shrinks it, so it is not
  faster. Its longer wall clock comes from the worker's warmup in the first case (26 s).
- Not measured: picture quality, 1080p input.

### Measured on Windows

Windows, RTX 5060 Ti 16 GB, 2026-11-28. Inputs of 720x480 with 890 frames and 1920x1080 with 899
frames (about 30 s each), worker defaults. LTX runs kukkiri's weights, with 9 windows for either
input. The whole-card peak is the maximum of the same 0.5 s polling and includes 1.2 to 2.2 GiB of
other applications.

| Primary | Input | `--upscale` | Output | Wall clock | Compose part | Whole-card peak |
|---|---|---|---|---|---|---|
| BasicVSR++ | 720×480 | none | 720×480 | 39 s | | 4.7 GiB |
| BasicVSR++ | 720×480 | `rtx-super-res` | 1080×720 | 33 s | | 5.0 GiB |
| BasicVSR++ | 720×480 | `relayvsr` | 1620×1080 | 117 s | | 13.4 GiB |
| BasicVSR++ | 720×480 | `swiftvr` | 1620×1080 | 167 s | | 13.0 GiB |
| LTX | 720×480 | none | 720×480 | 112 s | 25.2 s | 14.6 GiB |
| LTX | 720×480 | `relayvsr` | 1080×720 | 190 s | 117.1 s | 13.3 GiB |
| LTX | 720×480 | `relayvsr` | 1620×1080 | 173 s | 99.4 s | 13.2 GiB |
| LTX | 720×480 | `swiftvr` | 1620×1080 | 194 s | 121.5 s | 14.1 GiB |
| LTX | 720×480 | `swiftvr` | 3240×2160 | 394 s | 321.8 s | 15.1 GiB |
| LTX | 720×480 | `relayvsr` | 3240×2160 | 398 s | 324.5 s | 15.1 GiB |
| LTX | 1920×1080 | `relayvsr` | 3840×2160 | 534 s | 456.9 s | 15.3 GiB |
| LTX, 768 px windows | 1920×1080 | `relayvsr` | 3840×2160 | 635 s | 483.3 s | 15.5 GiB |

- All twelve cases finished, each with as many output frames as the input.
- The compose part took 2.1 to 2.6 times as long as on Linux (RTX 5080) with the same clip. Against
  the run without upscaling, `relayvsr` at 1080p took 3.9 times as long, like the 4.0 times on Linux.
- `relayvsr` at 2160p beside LTX ran out of memory on Linux with both the 720x480 input (4x) and the
  1920x1080 input (2x), and finished on Windows. The cause of the difference was not looked into.
- `swiftvr` from 1920x1080 to 2160p beside LTX was stopped after 10 minutes (it finished in 277.7 s
  on Linux). It had raised no error.
- The K/V cache of `relayvsr` sat on the GPU beside BasicVSR++ and in host memory beside LTX.
- With a folder input (BasicVSR++ primary, `relayvsr` at 1080p, two videos) the worker started once
  and was reused for the second video.
- The user looked at the outputs of the 720x480 input (BasicVSR++ and LTX primary, `relayvsr` and
  `swiftvr`), found nothing wrong and judged them to be on the same level as the Linux outputs.
  Picture quality was not measured in numbers.

### Beside an LTX primary

With LTX the worker shares the GPU with the VAE decode of the LTX windows in the compose pass. A
16 GB card cannot hold both peaks at once, so:

- **They take turns.** No window decodes while the worker works, and a decode hands its VRAM back
  when it ends (`share_gpu_turn` in `jasna/ltx/compose_pass.py`).
- **RelayVSR's K/V cache.** The worker decides at the start of the video, where it cannot see the
  VRAM the later decodes take. With `--relayvsr-kv-cache auto` jasna tells the worker what the
  decodes will take, and the worker puts the cache on the GPU only when it fits beside that
  ([How RelayVSR runs](#how-relayvsr-runs)). An explicit `gpu` puts it on the GPU.
- **RelayVSR's weights are streamed.** On a card with less than 20 GB the Wan weights stay in host
  memory by default and are streamed to the GPU. The worker takes less VRAM, and the combinations
  that fail in the table below finish
  ([Weight streaming](#weight-streaming---relayvsr-wan-offload)).

The table below was measured before weight streaming and the expectation for the K/V cache
(`0.12.4+modi`). At that time the K/V cache always went to host memory on a card with less than
20 GB.

Same machine and clip, LTX with kukkiri's weights as the primary (22 windows at 512 px), 2026-11-28.

| `--upscale` | Output | Wall clock | Compose part | Whole-card peak |
|---|---|---|---|---|
| none | 640×480 | 84.3 s | 23.2 s | 13.4 GiB |
| `relayvsr` | 1440×1080 | 137.1 s | 80.6 s | 14.0 GiB |
| `swiftvr` | 1440×1080 | 158.3 s | 93.8 s | 14.1 GiB |
| `swiftvr` | 2880×2160 | 367.3 s | 308.6 s | 15.3 GiB |
| `relayvsr` | 2880×2160 | failed | | 15.4 GiB |

- The peak without upscaling is the denoise: LTX fills free VRAM with resident transformer blocks.
- `relayvsr` at 2160p (4x, generating 2560x1920) ran out of memory in jasna at frame 481, with
  6.1 GiB in jasna and 6.9 GiB in the worker. A job that generates 2560x1920 or more with the
  weights on the GPU warns when it starts. Turn weight streaming on, lower the height, use
  `swiftvr`, or split the job into two passes with `--restoration-model-name none`.
- Before the turns and the K/V cache in host memory only `relayvsr` at 1080p finished; the other
  three cases ran out of memory.
- Not measured on this machine: 768 px windows (`--ltx-large-canvas`), picture quality. 1080p input
  and 768 px windows were measured on Windows, see [Measured on Windows](#measured-on-windows).

#### A long video

On Linux (RTX 5080), a 640x480 video at 29.97 fps with 233,520 frames (2 h 9 min 52 s) went through
LTX with kukkiri's weights and `--upscale relayvsr --upscale-height 720` in one run (2026-11-28).
LTX made 2,053 windows at 512 px, and ran on the `torch.compile` path, without the native blocks.
The stages are named as LTX's progress display names them.

| Stage | Time | Rate |
|---|---|---|
| scan | 476.8 s | 490.0 frames/s |
| encode | 912.9 s | 256.0 frames/s |
| denoise | 3,560.1 s | 0.86 s/window-step |
| compose (with RelayVSR) | 8,242.9 s | 28.3 frames/s |
| total | 13,192.7 s (3 h 39 min 53 s) | 1.69x the video's length |

- The output is 960x720 with 233,520 frames, as many as the input.
- One worker ran from the first frame to the last, with the K/V cache in host memory.
- The whole-card peak in jasna's log was 14,253 MiB (13.9 GiB). That is level with the short run
  that generates the same 1280x960 (the 1080p row above, 14.0 GiB): the peak did not grow with the
  length.
- The compose pass, where RelayVSR runs, took 62% of the time.

## Weight streaming (`--relayvsr-wan-offload`)

The RelayVSR worker keeps the Wan weights on the GPU. With weight streaming they stay in locked
host memory, and while one block computes the next one is copied to the GPU. Only two blocks of
weights are on the GPU at a time, and the output does not change. It applies to both
`--upscale relayvsr` and `--secondary-restoration relayvsr`.

| Value | What it does |
|---|---|
| `auto` (default) | On, when the GPU has less than 20 GB, the checkout has weight streaming and twice the host memory it locks is free. Otherwise the weights stay on the GPU and the log says why. |
| `on` | Always on. A checkout without weight streaming is a startup error. |
| `off` | The weights stay on the GPU. |

- **Locked host memory.** 4.1 GiB with `fp8`, 8.1 GiB with `bf16`. What the worker holds on the
  GPU between two videos drops from 4.9 GiB to 1.2 GiB with `fp8` and from 8.9 GiB to 1.5 GiB
  with `bf16`.
- **The peak while loading drops too.** With the weights on the GPU the worker takes 9 to 10 GiB
  while it loads. With weight streaming it stayed within 1.5 GiB (polled every 0.5 seconds).
- **When the lock is refused.** If the OS refuses to lock the memory, the worker warns and streams
  from pageable memory. The output is the same and the keyframes take about twice as long
  (measured in RelayVSR itself).
- **Why `auto` is off from 20 GB up.** Sharing a card of that size has not been measured. `on`
  turns it on.

### Weight streaming measured

Linux, RTX 5080 16 GB, 64 GB of host memory, 2026-12-07, `0.13.0+modi`, RelayVSR fork `d21ecae`.
The inputs are the 640x480 clip of 1,950 frames from
[Measured beside the restoration](#measured-beside-the-restoration) and a 1920x1080 clip of 899
frames. LTX runs kukkiri's weights with 512 px windows (22 and 9 of them). The worker runs its
defaults (`fp8`); the runs without weight streaming add `--relayvsr-wan-offload off`. Every case
was measured two or three times, and the table gives the smallest and the largest value. The
whole-card peak is the maximum of `nvidia-smi` polled every 0.5 seconds and includes the desktop
(0.8 to 1.2 GiB). In the LTX rows it is the peak after the worker has started (the compose
pass). The peak of the denoise is 13.4 to 13.6 GiB with and without weight streaming.

| Primary | Input | Output | Without weight streaming | With weight streaming (default) |
|---|---|---|---|---|
| BasicVSR++ | 640×480 | 1440×1080 | 64.5 to 65.3 s, 11.5 to 11.6 GiB | 65.3 to 66.0 s, 7.2 to 7.6 GiB |
| BasicVSR++ | 640×480 | 2880×2160 | 210.0 to 213.1 s, 12.7 to 12.9 GiB | 212.0 to 212.4 s, 8.8 to 9.0 GiB |
| LTX | 640×480 | 1440×1080 | 125.6 to 151.3 s, 12.2 to 12.3 GiB | 126.0 to 126.4 s, 9.7 to 9.9 GiB |
| LTX | 640×480 | 2880×2160 | 271.1 to 271.4 s, 14.6 to 14.8 GiB | 272.4 to 273.3 s, 10.9 to 11.1 GiB |
| LTX | 1920×1080 | 3840×2160 | failed (out of memory, both times) | 200.3 to 201.0 s, 12.8 to 13.0 GiB |
| LTX, `--secondary-restoration relayvsr` | 640×480 | 640×480 | 127.5 to 129.1 s, 12.2 to 12.5 GiB | 129.3 to 131.1 s, 7.2 GiB |

- **The time does not change.** The cases that finished differ by 2% at most. The 151.3 seconds of
  LTX at 1080p are the first run only; the second took 125.6 seconds.
- **LTX with 1080p input and 2160p output finishes.** Without weight streaming it ran out of
  memory in the compose pass both times. This is the combination that
  [Measured on Windows](#measured-on-windows) reports as failing on Linux only.
- **The output is the same, pixel for pixel.** The worker was driven directly with ten videos in
  a row (three at 2x, one at 4x, six of 24 frames at 512x512). With `fp8` and `bf16`, and with the
  K/V cache at `auto`, `cpu` and `int8`, four configurations run twice each, the hashes of all
  frames were equal with and without weight streaming. Outputs that went through jasna were not
  compared.
- **Short videos get a little slower.** In the same check 24 frames at 512x512 went from 0.70 to
  0.73 seconds with `fp8` and from 0.84 to 0.97 seconds with `bf16`. Reloading the weights for
  the other factor took about 1 second longer.
- **Host memory.** Where the K/V cache is in host memory, the peak of the worker's resident
  memory grew by the locked weights (from 9.4 GiB to 13.5 GiB at 2880x2160). At 3840x2160 it was
  18.2 GiB. Where the K/V cache is on the GPU it dropped from 8.2 to 8.8 GiB to 6.7 GiB.
- **Where the K/V cache went.** With the default (weight streaming on) the two 1440x1080 rows had
  it on the GPU, the three 2160p rows in host memory and the secondary restoration row on the GPU.
  Moving it did not change the time: BasicVSR++ at 1080p took 65.3 to 66.0 seconds with the cache
  on the GPU and 65.6 seconds with `--relayvsr-kv-cache cpu` (peak 5.6 GiB); LTX at 1080p took
  126.0 to 126.4 seconds on the GPU and 126.9 to 127.1 seconds in host memory (peak 7.9 GiB).
- **What leaving room for jasna changed.** Before that rule `auto` put the K/V cache of
  BasicVSR++ at 2880x2160 on the GPU, and the whole-card peak rose to 14.9 to 15.3 GiB (211.0 to
  211.6 seconds). With the rule the cache goes to host memory and the peak is the 8.8 to 9.0 GiB
  of the table. On this machine no case got faster with the K/V cache on the GPU.

### When other programs use VRAM

The failure of 2026-11-28 ([Beside an LTX primary](#beside-an-ltx-primary)) happened with about
2.3 GiB taken by the desktop. This time the desktop took 0.8 to 1.2 GiB, and LTX at 2880x2160
finished even without weight streaming (the table above). So another process was given 1.8 GiB,
which makes 2.9 GiB taken by others, and the cases were run once each.

| Case | Without weight streaming | With weight streaming (default) |
|---|---|---|
| LTX, 640×480 to 2880×2160 | failed (out of memory) | 274.8 s, 13.0 GiB |
| LTX, 1920×1080 to 3840×2160 | not measured | 202.2 s, 14.9 GiB |
| BasicVSR++, 640×480 to 2880×2160 | not measured | 215.5 s, 10.8 GiB |
| LTX (768 px windows), `--secondary-restoration relayvsr`, 1920×1080 | failed (out of memory) | 134.4 s, 15.3 GiB |

- Both runs without weight streaming ran out of memory in jasna within 12 seconds of the start of
  the compose pass. At that moment the worker held 5.0 GiB (768 px windows) and 7.1 GiB
  (2880x2160), and jasna 7.8 GiB and 5.6 GiB for the decode of a window.
- **768 px windows with `--secondary-restoration relayvsr`.** This combination was refused at
  startup on a GPU with less than 20 GB. It is now accepted when weight streaming is on (and
  refused as before when it is off). With 0.8 to 1.2 GiB taken by the desktop it took 134.2 to
  135.5 seconds with a peak of 14.5 to 14.6 GiB (three runs). The decode of a window uses the
  VRAM that is free, so the peak is close to the limit.
- The row that generates 3840x2160 peaks at 14.9 GiB, 1 GiB below the limit of a 16 GB card. A
  setup with more taken by other programs has not been measured.

### Weight streaming measured on Windows

Windows 11, the same RTX 5080 16 GB (dual boot with Linux), 64 GB of host memory, 2026-12-07,
`0.13.0+modi` (`41ee197b`), RelayVSR fork `d21ecae`. The inputs are a 720x480 clip of 890 frames
and a 1920x1080 clip of 899 frames. LTX runs kukkiri's weights on the native block. Every case
was measured once (for BasicVSR++ at 1620x1080 without weight streaming, the second run). The
whole-card peak is the maximum of `nvidia-smi` polled every 0.5 seconds and includes the desktop
(1.6 to 1.8 GiB, 1.2 GiB for the `bf16` row). In the LTX rows it is the peak of the whole run, the denoise included.

| Primary | Output | Without weight streaming | With weight streaming (default) |
|---|---|---|---|
| BasicVSR++ | 1620×1080 | 49.1 s, 13.3 GiB | 48.6 s, 8.1 GiB |
| BasicVSR++ | 3240×2160 | 130.6 s, 13.3 GiB | 129.6 s, 9.2 GiB |
| LTX | 1620×1080 | 77.5 s, 14.8 GiB | 76.5 s, 13.1 GiB |
| LTX | 3240×2160 | 162.6 s, 15.1 GiB | 162.6 s, 13.2 GiB |
| LTX (1920×1080 input) | 3840×2160 | 212.5 s, 15.2 GiB | 216.3 s, 13.3 GiB |
| LTX, `--secondary-restoration relayvsr` | 720×480 | 78.0 s, 13.9 GiB | 77.4 s, 13.1 GiB |
| LTX (768 px windows), `--secondary-restoration relayvsr` | 1920×1080 | refused at startup | 153.9 s, 15.0 GiB |
| BasicVSR++, `bf16` weights | 1620×1080 | 53.0 s, 13.7 GiB | 52.5 s, 8.0 GiB |

- **The time does not change.** The pairs differ by 2% at most. The runs take 12 to 20 seconds
  (8 to 33%) longer than the Linux runs of the same clips, with and without weight streaming
  alike.
- **The outputs through jasna are equal too.** Of the eight pairs with and without weight
  streaming, seven have bit-identical encoded video streams (the `bf16` pair even though its K/V
  cache sat in different places). Only the LTX pair at 3240x2160 differs, by a PSNR of 48 to 55 dB
  in every frame. The output of LTX can come out as one of two variants from run to run of the
  same command, and the difference here is of that size, so it is not attributed to weight
  streaming (not confirmed by repeating the same condition).
- **Locking the memory works on Windows too.** The warning about streaming from pageable memory
  never appeared. The identity check of the worker alone (the four configurations of Linux) gave
  equal hashes for all frames as well.
- **LTX with 1080p input and 2160p output finished even without weight streaming.** It ran out of
  memory on Linux; the startup warning still appears. The K/V cache went to host memory and the
  peak, 15.2 GiB, is close to the limit.
- **Where the K/V cache went.** LTX at 1620x1080 without weight streaming had it on the GPU (in
  host memory on Linux). The other rows match Linux. The free VRAM the worker read was 2.2 to
  3.2 GiB higher than in the Linux runs of the same clips, though (13.8 GiB at 3240x2160 with
  weight streaming, 10.6 to 11.6 GiB on Linux). On 2026-12-14 it was confirmed that under Windows
  (WDDM) `cudaMemGetInfo` does not count what other processes use (RTX 5060 Ti: while another
  process held 4 GiB and 8 GiB the reading stayed at 14.81 GiB and only `nvidia-smi`'s figure rose;
  the reading process's own allocations do show). So on Windows a cache of a size that goes to
  host memory on Linux stayed on the GPU. On Windows the worker now decides from the free memory
  of the whole card (NVML; see "The place of the K/V cache leaves room for jasna" in
  [How RelayVSR runs](#how-relayvsr-runs)). The placements in this table are from before the fix.
- 768 px windows with `--secondary-restoration relayvsr` without weight streaming, and `on` with
  an old checkout, were refused at startup with the same messages as on Linux. `auto` with an old
  checkout kept the weights on the GPU and finished.
- With a folder input (two files) the worker started once, and both files ran with weight
  streaming.
- The user looked at the two outputs that weight streaming made possible and at the pair of
  BasicVSR++ at 1620x1080 with and without it, and found nothing wrong (2026-12-07).

### Measured with the fork at `3decc41`

Linux, RTX 5080 16 GB, 64 GB of host memory, 2026-12-14, `0.13.1+modi`. The tip of the RelayVSR fork
moved three commits past `d21ecae` to `3decc41` (contiguous token sequences, the element-wise steps
of a Wan block fused, a README update). Nothing changed in jasna. The sources of the two revisions
were swapped in the same venv, and each case ran twice at the defaults (`fp8`, K/V `auto`, weight
streaming `auto`). Times are the wall clock of the whole jasna process; GPU is the peak of the whole
card (`nvidia-smi` polled every 0.5 s).

| Case | `d21ecae` | `3decc41` | Peak of the whole card |
|---|---|---|---|
| `--upscale relayvsr` in the same run as BasicVSR++, 890 frames of 720x480 to 1620x1080 | 38.4 s, 37.7 s | 41.3 s, 37.5 s | 7.4 to 7.7 GiB |
| `--restoration-model-name none --upscale relayvsr`, 300 frames of 1920x1080 to 2560x1440 (generated at 3840x2160 and scaled down) | 64.1 s, 61.4 s | 58.9 s, 58.5 s | 7.1 to 7.3 GiB |
| LTX (kukkiri's weights) with `--secondary-restoration relayvsr`, 890 frames of 720x480 | 71.4 s, 66.0 s | 70.1 s, 65.4 s | 13.7 GiB |

- **The two revisions give the same output**: in the first two rows every frame is bit-identical.
  The third row was not compared, because LTX output varies from run to run.
- **The times are about the same**: rows 1 and 3 lie within the difference between two runs of one
  revision (3 to 5 s). Row 2, which generates the most pixels, is 5 to 8 % shorter with `3decc41`.
  VRAM and the worker's host memory do not change.
- A checkout at `d21ecae` or later gives the same results without an update.

On Windows (RTX 5060 Ti 16 GB, 2026-12-14, `0.13.1+modi`) the four cases that use RelayVSR
completed at `3decc41` with the defaults, with the expected frame counts. The two revisions were
not compared. Each case ran once; times are the wall clock of the whole process, GPU is the peak
of the whole card (including about 2 GiB of other applications). The right column ran after the
K/V cache decision above was changed to NVML.

| Case | Before the fix | After the fix |
|---|---|---|
| `--upscale relayvsr` in the same run as BasicVSR++, 890 frames of 720x480 to 1620x1080 | 130 s, 9.1 GiB | 95 s, 8.5 GiB |
| `--restoration-model-name none --upscale relayvsr`, 300 frames of 1920x1080 to 2560x1440 | 151 s, 8.4 GiB | 139 s, 7.8 GiB |
| LTX (kukkiri's weights) with `--upscale relayvsr`, 890 frames of 720x480 to 1080x720 | 157 s, 13.3 GiB | 171 s, 13.5 GiB |
| LTX (kukkiri's weights) with `--secondary-restoration relayvsr`, 890 frames of 720x480 | 173 s, 13.9 GiB | not run |

- **The K/V cache of `--upscale` went to the same place before and after the fix** (GPU, host
  memory, GPU from the top). In row 2 the decision line read 14.0 GiB free before the fix and
  12.4 GiB (the whole card) after it.
- The 35 s between before and after in row 1 is not from the fix, as the placement is the same.
  Its cause was not looked into.
- The times are longer than on Linux because of the GPU (RTX 5060 Ti against RTX 5080).

The same three cases ran once each at `3decc41` with the K/V cache placed explicitly,
`--relayvsr-kv-cache gpu` and `cpu`. Each cell lists the time, the peak of the whole card and the
peak host memory (RSS) of the worker.

| Case | Weights | `gpu` | `cpu` |
|---|---|---|---|
| `--upscale`, 1620x1080 | `fp8` | 36.9 s, 7.65 GiB, 6.7 GiB | 37.2 s, 5.76 GiB, 8.6 GiB |
| | `bf16` | 41.0 s, 7.69 GiB, 10.7 GiB | 44.6 s, 6.02 GiB, 12.6 GiB |
| `none` with `--upscale`, 2560x1440 | `fp8` | fails, out of VRAM | 58.3 s, 7.21 GiB, 18.2 GiB |
| | `bf16` | fails, out of VRAM | 66.3 s, 7.43 GiB, 22.2 GiB |
| LTX with the secondary restorer | `fp8` | 65.2 s, 13.71 GiB, 6.7 GiB | 69.1 s, 13.91 GiB, 8.6 GiB |
| | `bf16` | 71.7 s, 13.92 GiB, 10.7 GiB | 76.6 s, 13.91 GiB, 12.6 GiB |

- **The placement does not change the output**: at 1620x1080 with `fp8`, every frame of the `gpu`
  and the `cpu` output is bit-identical.
- **With `fp8`, `--upscale` takes the same time either way**: the difference is 0.3 s, and `cpu`
  uses 1.9 GiB less of the GPU and 1.9 GiB more host memory. With `bf16`, `cpu` is 3.6 s (9 %)
  longer.
- **On LTX windows `cpu` came out 4 to 5 s (6 to 7 %) longer**: that is as large as the difference
  between two runs of one configuration (4.7 s in the table above), so single runs do not establish
  a difference. The peak of the whole card is set by the LTX side and does not depend on the
  placement.
- **An explicit `gpu` fails for lack of VRAM where 3840x2160 is generated**: the K/V cache is 11.2
  GiB there. `auto` picks host memory in that case.

### Not measured

- Cards with 8 to 12 GB of VRAM, and cards with 20 GB or more.
- The `bf16` weights beside LTX (only one BasicVSR++ case, measured on Windows).
- A system where the OS refuses to lock the memory.
- `auto` turning weight streaming off because host memory is short.
- On Windows, a run at an in-between output where the change to NVML moves the K/V cache (LTX
  with 720p input to 1440p, for example). That the reading leaves out other processes was
  confirmed and fixed on 2026-12-14.

The user looked at the two outputs that weight streaming made possible (LTX from 1920x1080 to
3840x2160, and 768 px windows redrawn with `--secondary-restoration relayvsr`) and found nothing
wrong (2026-12-07).

## INT8 inference (`--relayvsr-fast`)

Since `a2e5896` of 2026-12-26 the RelayVSR fork has INT8 inference and settings that cut the work
of the attention. With `--relayvsr-fast` the worker runs with the settings RelayVSR's own `--fast`
stands for. It applies to both `--upscale relayvsr` and `--secondary-restoration relayvsr`. The
default is `auto`, so a checkout updated to `a2e5896` or later runs with these settings without
the option being given. The frames differ slightly: pass `--relayvsr-fast off` for the output from
before the update.

| Value | What it does |
|---|---|
| `auto` (default) | Used where the checkout has the settings. Elsewhere the worker runs with the weights of `--relayvsr-wan-weights` and the log says why. |
| `on` | Always used. A checkout without the settings is a startup error. |
| `off` | Not used. The Wan weights follow `--relayvsr-wan-weights`. |

`--fast` stands for the four settings below. The worker reads RelayVSR's
`refvsr_inference.cli.FAST` as it is, so the list follows the revision of the checkout.

- The linear layers of Wan and Flash compute with INT8 weights.
- The queries and keys of the spatial attention are INT8.
- Nearby tokens share one attention window.
- The frame two windows share is decoded once.

How it behaves:

- **Order of the weights.** With the settings in use the Wan weights are INT8 and
  `--relayvsr-wan-weights` is not used. Where they cannot be used the weights are those of
  `--relayvsr-wan-weights` (default `fp8`), and `bf16` on a GPU without FP8, as before.
- **When the worker cannot load with them.** Even with a checkout that has the settings, the
  worker can fail while it loads the models (a kernel that does not compile, for example). With
  `auto` it warns and loads again with the weights of `--relayvsr-wan-weights`; with `on` this is
  an error. A failure in the middle of a video is not retried: the job fails.
- **GPU.** Unlike FP8, the INT8 kernels do not ask for a GPU generation. They have been run on an
  RTX 5080 (Linux) and an RTX 5060 Ti (Windows).
- **VRAM and host memory.** Weight streaming locks 4.05 GiB of host memory with INT8 too, the same
  as with `fp8`. The K/V cache stays BF16, so `--relayvsr-kv-cache` and
  `--relayvsr-kv-cache-dtype` work as before.
- **Saved work.** With `--upscale-order before`, saved work no longer matches when the settings
  go into or out of use, and jasna asks whether to discard it. `auto` is compared by what the
  checkout gives, so a checkout updated to `a2e5896` or later after an interruption is treated
  the same way. With `--relayvsr-fast off` the work saved before the update is used as it is.
- **Settings tag.** The settings tag of a `--upscale relayvsr` output records as `fast` whether
  the settings were used, not the value given (`auto`).
- **First run.** Compiling the kernels takes several seconds.

### `--relayvsr-fast` measured

Linux, RTX 5080 16 GB, 2026-12-26, `0.13.2+modi`. The input is one clip of 640×480 at 29.97 fps
with 11,641 frames (388 seconds). LTX runs with the kukkiri v1.1 weights and 512 px windows (97 of
them), and the output is HEVC at `cq=16`. "Before" is the fork at `3decc41` with the default
settings (`fp8`); "fast" is `a2e5896` with `--relayvsr-fast on`. The other worker settings are the
defaults (`--relayvsr-window-size 16`, weight streaming on), and each case ran once.

Whole-frame upscaling (`--upscale relayvsr`). "The stage with the upscale" is the upscale stage
for `before` and the compose pass (decoding the windows, compositing, upscaling and encoding) for
`after`. The speed in parentheses is the worker's own count.

| Output | `--upscale-order` | Before: stage with the upscale, whole job | Fast: stage with the upscale, whole job | Stage time ratio |
|---|---|---|---|---|
| 1280×960 (2x) | `before` | 302.6 s (39.0 fps), 623.9 s | 133.8 s (89.8 fps), 442.1 s | 0.44 |
| 1280×960 (2x) | `after` | 378.0 s (31.1 fps), 596.6 s | 208.8 s (56.9 fps), 426.5 s | 0.55 |
| 2560×1920 (4x) | `before` | 1103.1 s (10.6 fps), 1477.1 s | 409.8 s (28.8 fps), 783.4 s | 0.37 |
| 2560×1920 (4x) | `after` | 1176.0 s (10.0 fps), 1394.8 s | 484.0 s (24.4 fps), 702.4 s | 0.41 |

Redrawing the LTX windows (`--secondary-restoration relayvsr`, 640×480 output):

| | Before | Fast | Ratio |
|---|---|---|---|
| Compose pass (with the redraw) | 335.5 s | 232.0 s | 0.69 |
| LTX as a whole | 548.5 s | 446.5 s | 0.81 |

- **Why the ratio of `after` is higher than that of `before`.** The compose pass of `after` holds
  more than the upscale, and that part does not change. The compose pass of `before` took 85 to
  87 seconds at 2x and 131 seconds at 4x.
- **The other LTX stages do not change.** For the same output and order, the scan, the encode and
  the denoise took the same time with both revisions (the denoise about 147 seconds). The
  exception is "before" at 2x with `--upscale-order before`, where LTX took 318.1 seconds, 13
  seconds more than the 305.0 seconds of "fast". It was the first run of the whole measurement,
  which is the likely reason, and the difference is part of the "whole job" column.
- **VRAM.** LTX sets the peak of the whole GPU: 14.2 to 14.3 GiB with "fast" and 14.2 to 15.4 GiB
  with "before" (15.4 GiB for 4x with `after` and for the window redraw). The peak during the
  upscale stage of `before` went from 5.8 to 5.4 GiB at 2x and from 7.1 to 6.9 GiB at 4x. These
  are the maxima of `nvidia-smi` polled every 0.5 seconds and include the desktop (0.9 to
  1.5 GiB).
- **Place of the K/V cache.** The GPU at 2x and host memory at 4x, with both revisions.
- **`a2e5896` with `--relayvsr-fast off`.** At 2x the upscale stage of `before` took 283.5 seconds
  (41.7 fps) and the compose pass of `after` 360.5 seconds, 5 to 6% less than with `3decc41`.
  RelayVSR's commit message says the frames of the default settings are the same as before; the
  outputs through jasna were not compared.
- **The outputs are complete.** Every output has 11,641 frames and 12,137 audio packets, like the
  input.
- **Quality metrics.** Not measured on outputs through jasna. RelayVSR's README gives, for one
  720×480 clip of 450 frames against its ground truth, a PSNR of 31.96 dB and a VMAF of 80.2 at
  2x (31.96 dB and 79.7 with the default settings), and 33.23 dB and 77.2 at 4x (33.38 dB and
  78.0).
- **By eye.** The user compared the ten outputs of the two tables above ("before" and "fast" at
  2x and 4x with `before` and with `after`, and for the window redraw) and found no problem
  (2026-12-26).

### `--relayvsr-fast` measured on Windows

Windows 11, RTX 5060 Ti 16 GB, driver 621.47, 64 GB of host memory, 2026-12-26, `0.13.2+modi`
(`77c067b4`), RelayVSR fork `a2e5896`. The INT8 kernels compile with `triton-windows` (3.6.0), and
with the default `auto` the worker ran with the INT8 settings. The input and the LTX settings are
those of the Linux measurement above (the weights are
`ltx-restore-alpha2-distill2-int8.safetensors`). Unlike the Linux tables, "off" is the same
`a2e5896` with `--relayvsr-fast off` and "auto" is a run without the option. Each case ran once.

| Case | Off: stage with the upscale, whole job | Auto: stage with the upscale, whole job | Stage time ratio | Whole job ratio |
|---|---|---|---|---|
| 1280×960 (2x), `before` | 719.4 s (16.4 fps), 1446.9 s | 398.7 s (30.0 fps), 1120.1 s | 0.55 | 0.77 |
| 1280×960 (2x), `after` | 893.5 s (13.2 fps), 1418.1 s | 579.2 s (20.4 fps), 1097.5 s | 0.65 | 0.77 |
| 2560×1920 (4x), `before` | 2614.3 s (4.5 fps), 3408.4 s | 968.8 s (12.2 fps), 1780.5 s | 0.37 | 0.52 |
| Window redraw (640×480) | 837.6 s, 1432.3 s | 624.7 s, 1161.9 s | 0.75 | 0.81 |

- **Against Linux.** Under the same conditions (`a2e5896` with `off`, and the INT8 settings) the
  stage time ratios on Linux were 0.47 for 2x with `before` and 0.58 with `after`. The ratios of
  the RTX 5060 Ti on Windows are higher.
- **Whole job of the window redraw.** The 1432.3 seconds of "off" include a speed test of about
  77 seconds at the start. LTX as a whole took 1347.0 and 1151.2 seconds, a ratio of 0.85.
- **The other LTX stages do not change.** With `before`, LTX as a whole took 721.3 and 714.5
  seconds at 2x, and 787.6 and 803.7 seconds at 4x.
- **VRAM.** The peak of the whole GPU was 14.2 to 15.3 GiB with "off" and 14.2 to 14.9 GiB with
  "auto". These are the maxima of `nvidia-smi` polled every 0.5 seconds and include the desktop
  (0.4 to 2.0 GiB at the start). No case was slower with "auto" than with "off".
- **Place of the K/V cache.** The GPU in all eight runs, 4x included, where the desktop held 0.6
  to 0.7 GiB at the start. For 720×480 at 4x with a desktop of 1.6 GiB (the 30-second clip below)
  it was host memory.
- **The outputs are complete.** Every output has 11,641 frames and 12,137 audio packets, like the
  input.
- **Combinations on a 30-second clip.** With 890 frames of 720×480, each of these ran once to the
  end with the INT8 settings: beside a BasicVSR++ primary (1440×960; the worker ran at 13.0 fps
  with "off" and 23.3 fps with "auto", and the peak of the whole GPU was 7.1 GiB with both), 4x
  with `before`, `--relayvsr-wan-weights bf16`, `--relayvsr-kv-cache-dtype int8` and
  `--relayvsr-wan-offload off`. With `bf16` given the Wan weights were still INT8. Without weight
  streaming the peak of the whole GPU was 15.5 GiB (14.0 GiB with it).
- **An older checkout.** Pointed at a checkout at `3decc41`, `auto` logged the reason and ran to
  the end with `fp8`, and `on` stopped with an error before any model was loaded.
- **RelayVSR alone.** Upscaling the bundled `assets\demo\input.mp4` (624×360, 1000 frames) to 2x
  with `relayvsr --fast` took 116 seconds the first time and 78 seconds the second (wall clock of
  the whole process).
- **By eye.** The user compared six outputs of the 30-second clip ("off" and "auto" at 2x, "auto"
  at 4x, "off" and "auto" for the window redraw, and "auto" beside a BasicVSR++ primary) and found
  no problem (2026-12-27).

### `--relayvsr-fast`: not measured

- GPUs other than the RTX 5080 and the RTX 5060 Ti. The default `auto` turns the settings on with
  any GPU.
- 768 px windows, 1080p input.
- A worker that really cannot load with the INT8 settings (the tests cover it with a stand-in),
  and interrupting a job with `--upscale-order before` and resuming it with another
  `--relayvsr-fast` (tests only).
- Beside a BasicVSR++ primary, and with `--relayvsr-wan-weights bf16`,
  `--relayvsr-kv-cache-dtype int8` or `--relayvsr-wan-offload off`, the settings ran only once
  each, on the 30-second clip on Windows.

## Behavior and limits

- `--upscale swiftvr` and `--upscale relayvsr` cannot be combined with `--frame-generation`
  (startup error): a 4K frame generator next to the worker has not been measured. Run two passes
  with `--restoration-model-name none` when you need both.
- The upscale itself cannot be resumed. When a long `swiftvr` or `relayvsr` job stops, the upscale
  starts over (RelayVSR's `--resume` belongs to RelayVSR's own command and is not available
  here). With `--upscale-order before`, an upscale that has finished is reused when the job
  resumes.
- CLI only; not in the GUI.
- The measurements before [Weight streaming](#weight-streaming---relayvsr-wan-offload) are those
  of `0.12.4+modi`, without weight streaming. Measurements of `0.13.0+modi` go into
  [appendix B of changes_vs_upstream.md](changes_vs_upstream.md#appendix-b-rebase-history).

## Implementation

- `jasna/session_factory.py`: `worker_upscale_writer` (spawning the worker, building the writer),
  `worker_upscale_ltx_warning`, `relayvsr_wan_offload` (whether the weights are streamed),
  `relayvsr_fast` (`--relayvsr-fast` resolved against the checkout) and
  `relayvsr_reserve_bytes` (what jasna expects to take, for the place of the K/V cache).
  `_frame_writer` in `jasna/pipeline.py` puts the writer at the output.
- `jasna/cli_modi.py`: the `--upscale` choices, the `--upscale-swiftvr-*` arguments and the
  startup checks (`_check_worker_upscale`).
- `jasna/upscale/first.py`: the upscale of `--upscale-order before` (writing, reusing and reading
  back the intermediate file). `_upscale_first` in `jasna/pipeline.py` calls it, and `_run_ltx`
  hands LTX the frames of the intermediate file and the frames of the source video for the scan.
  The scan's source is `LtxSpan.scan_frames` (`jasna/ltx/spans.py`); the match with the saved work
  is in `jasna/job_resume.py`.
- `jasna/upscale/clip_writer.py`: the `ClipUpscaler` protocol and `ClipUpscaleWriter` (windows,
  overlap, crossfade).
- `jasna/upscale/swiftvr.py`: `SwiftvrWorker` (spawning the worker, the wire),
  `SwiftvrClipUpscaler`, the choice of factor.
- `jasna/restorer/swiftvr_frame_worker.py`: the worker of the SwiftVR venv (tile layout,
  blending, color correction). It loads `swiftvr_inline_worker.py` by path for the model
  handling.
- `jasna/upscale/stream_writer.py`: the `StreamUpscaler` protocol and `StreamUpscaleWriter`
  (frames that come out late, and their timestamps).
- `jasna/upscale/relayvsr.py`: `RelayvsrWorker` (spawning the worker, the wire),
  `RelayvsrStreamUpscaler`.
- `jasna/restorer/relayvsr_frame_worker.py`: the worker of the RelayVSR venv. It hands the
  video's frames to `stream.frames()` as a generator that reads stdin; the wire is defined at the
  top of the file.
- `jasna/restorer/relayvsr_common.py`: the checks of the `--relayvsr-*` paths, the pair of
  checkpoints of each factor and whether the checkout has weight streaming and the `--fast`
  settings.
- Tests: `tests/test_frame_upscale_modi.py`, `test_clip_upscale_writer.py`,
  `test_swiftvr_frame_worker.py`, `test_upscale_swiftvr.py`, `test_stream_upscale_writer.py`,
  `test_upscale_relayvsr.py`, `test_relayvsr_frame_worker.py`, `test_upscale_first_modi.py`
  (all CPU).

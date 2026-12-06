# Choosing Models

## Detection model

The detection model finds the mosaics in each frame.

- **`rfdetr-v6`** (default, included): fast and good for most videos. Use
  this one if you are not sure.
- **`rfdetr-v6-large`**: better detection, but slower. Can be better for 4K.
  It is a separate download. Take the file for your GPU and put it in
  `model_weights/`. Jasna finds it automatically.
  - NVIDIA:
    [rfdetr-v6-large.onnx](https://github.com/Kruk2/jasna/releases/download/0.1/rfdetr-v6-large.onnx)
  - AMD:
    [rfdetr-v6-large.pt](https://github.com/Kruk2/jasna/releases/download/0.1/rfdetr-v6-large.pt)
- **`rfdetr-vr-v1`** (included): best for VR180 videos.
- **`zelefans-vr-yolo-v2`** (separate download): another VR180 model.
- **Lada YOLO** models: can be better for 2D animation.

On AMD, RF-DETR is slower than on NVIDIA. If speed is more important than
detection quality, use `lada-yolo-v4`.

Each model uses its own best threshold. Lower **Detection Threshold** (in the
**Detection** tab, or `--detection-score-threshold`) if mosaics are missed;
raise it if normal areas get restored.

```bash
jasna --input input.mp4 --output output.mkv --detection-model rfdetr-v6
```

In the [Segment Editor](segments.md) you can choose another detection model
for each video.

## Restoration model

| | **BasicVSR++** (default) | **LTX** |
| --- | --- | --- |
| Speed | Fast | Much slower (minutes per minute of video) |
| Quality | Good | More detail, more natural |
| GPU | Every supported GPU | NVIDIA or supported AMD GPUs (Windows AMD LTX: beta) |
| Cost | Free | For supporters ([Supporting the project](../../README.md#supporting-the-project)) |

Use LTX for the videos or scenes you care about most. Before you choose it, run
**Trial mode** to see if your PC can run it and how long it takes. Pick it in the
**Model** tab, or:

```bash
jasna --input input.mp4 --output output.mkv --restoration-model-name ltx
```

*(+modi)* This fork loads BasicVSR++ weights that a trainer saved as a checkpoint
(upstream stops on them with `Weights only load failed ... HistoryBuffer`), with a
warning. To convert such a file into one that holds tensors only, see
[Appendix A](#appendix-a-converting-a-restoration-model-that-weights_onlytrue-cannot-load).

### What LTX needs

- **License**: a License code that includes LTX ($25 USD, also gives UNet 4x and SD 1.5, see
  [Supporting the project](../../README.md#supporting-the-project)). Without
  one, the app offers **Trial mode** instead (see below); the CLI stops with
  an error.
- **GPU**: NVIDIA RTX 30, 40 or 50-series. RTX 20-series should work, but
  only the RTX 2080 Ti was tested. GTX 16-series works, but very slowly.
  AMD Radeon RX 7000/9000 and Radeon AI PRO R9700 work on Linux; on Windows
  AMD is in **beta**. AMD integrated GPUs are untested. See the
  [AMD GPU table](../../README.md#what-you-need).
- **VRAM**: 6 GB minimum. More VRAM is faster: on smaller cards parts of the
  model are kept in system RAM.
- **System RAM**: 16 GB minimum (LTX uses about 10 GB).
- **Linux**: kernel 5.8 or newer (`uname -r` shows it). Older systems, such as
  some NAS systems, can't run LTX.
- **Disk**: the model is not bundled. Jasna asks before downloading it the
  first time you start an LTX job, and downloads only the model you picked:

  | Model | Download |
  | --- | ---: |
  | Standard Quality (default) | about 15 GB |
  | Fast mode | about 9 GB |
  | Basic, Good, High or Top Quality, or a previous model, on top | about 13 GB more each |

  If Hugging Face can't be reached (for example in China), Jasna uses
  hf-mirror.com automatically. If the download stops, start it again: it
  continues where it stopped. Download still fails? See
  [Downloading LTX yourself](#downloading-ltx-yourself).

LTX does not work with streaming. Denoising is
turned off with LTX, and of the secondary restorations only RTX Super Res works.
With **LTX only for big mosaics** (`--ltx-auto-split`), denoising works on
the smaller mosaics that BasicVSR++ restores.

Using ESET? If LTX won't start and the message names `ebehmonl.dll` or
`ebehmoni.dll`, add the Jasna folder to ESET's Deep Behavioral Inspection
exclusions. Add it again when you put a new Jasna version in a new folder.

### Pause and continue

LTX jobs and jobs with ranges save their progress as they go. Press **Ⅱ** to pause and **▶** to continue.
After closing Jasna, add the same video again with the same output and settings;
in the command line, run the same command again.

The last unfinished part may be restored again. If you changed the input or
settings, or updated Jasna, it asks before starting over (in the app, see
**Outdated Progress** in [the queue](gui.md#the-queue)). Changing only codec,
quality, color LUT or sharpening keeps the saved LTX work and redoes the rest.
BasicVSR++ jobs without ranges do not resume.

### Downloading LTX yourself

If the download in Jasna keeps failing, get the files in your browser from
[huggingface.co/Kruk2/ltx-restore](https://huggingface.co/Kruk2/ltx-restore/tree/0.13.0)
(or [hf-mirror.com](https://hf-mirror.com/Kruk2/ltx-restore/tree/0.13.0)).
For Jasna 0.12, use the `0.12.1` branch; for 0.11.3 or older, the `main` branch.
You need the file of the model you picked plus its VAE files (4 files for Basic Quality, 3 for the
others).

| You picked | Files |
| --- | --- |
| Basic Quality | `ltx-restore-alpha1-distill1-int8.safetensors.enc` |
| Basic Quality + Fast mode | `ltx-restore-alpha1-distill1-nvfp4.safetensors.enc` |
| Standard Quality | `ltx-restore-alpha2-distill2-int8.safetensors.enc` |
| Standard Quality + Fast mode | `ltx-restore-alpha2-distill2-nvfp4.safetensors.enc` |
| Good Quality | `ltx-restore-alpha2-distill4-int8.safetensors.enc` |
| Good Quality + Fast mode | `ltx-restore-alpha2-distill4-nvfp4.safetensors.enc` |
| Standard or Good Quality + Use previous LTX models | the same name with `alpha1` instead of `alpha2` |
| High Quality | `ltx-restore-alpha1-distill8-int8.safetensors.enc` |
| High Quality + Fast mode | `ltx-restore-alpha1-distill8-nvfp4.safetensors.enc` |
| Top Quality | `ltx-restore-alpha1-int8.safetensors.enc` |
| Top Quality + Fast mode | `ltx-restore-alpha1-nvfp4.safetensors.enc` |
| VAE, Basic Quality | `vae.safetensors.enc`, `vae-encoder-half.safetensors.enc` and `vae-decoder-max.safetensors.enc` |
| VAE, Standard, Good, High or Top Quality | `vae.safetensors.enc` and `vae-decoder-full.safetensors.enc` |

Picked another **LTX Encoder** or **LTX Decoder**? Get `vae-encoder-half`, `vae-encoder-max`
(Full is `vae.safetensors.enc`) or `vae-decoder-full`, `vae-decoder-half`, `vae-decoder-max`
(`.safetensors.enc`) to match.

Put them all in `model_weights/ltx-restore` inside your Jasna folder (create the
`ltx-restore` folder if it is missing). Keep the file names exactly as they are,
including `.enc`. Start the LTX job again; Jasna will not ask to download.

### LTX options

- **Model**: **Basic Quality**, **Standard Quality** (default, recommended), **Good Quality**, **High Quality** or
  **Top Quality**. Basic Quality is about 1.7x faster than Standard Quality and slightly softer. Good Quality has a bit more detail and is
  about 1.5x slower. High Quality has more detail and is about 2.5x slower. Top Quality is
  slightly better than High Quality and about 5x slower; it is rarely worth it. On an RTX 5090,
  Standard Quality takes about 1-2x the video's length. Basic and Top Quality show in the
  **Advanced** view. CLI: `--restoration-model-name ltx-basic` (Basic), `ltx` (Standard),
  `ltx-4step` (Good), `ltx-8step` (High) or `ltx-undistilled` (Top).
- **Fast mode** (RTX 50-series only): the LTX step is about 1.4x faster (a whole video about 10 % faster), slightly less detail,
  smaller download. CLI: `--ltx-fast`.
- **Use previous LTX models** (**Advanced** view): Standard and Good Quality use their models from
  Jasna 0.12. Turn it on if you prefer the old look; Jasna downloads them when you start. CLI:
  `--ltx-previous-models`.
- **Sharper large mosaics**: more detail on big mosaics (close-ups, 4K).
  Most videos have some, so a whole video can take up to about 3x longer. Needs about 9 GB of free VRAM, so 12 GB cards can use it (16 GB cards for
  Segment Editor ranges); otherwise Jasna restores them normally. CLI:
  `--ltx-large-canvas`.
- **LTX Overlap** (**Expert** view): frames shared between the chunks LTX
  restores, `17` by default. Fewer is faster when a mosaic stays on screen for
  more than 4 seconds; `33` is the older mode with more overlap. CLI:
  `--ltx-overlap 33`.
- **Seed** (**Expert** view): a different seed gives a slightly different result; the same seed
  gives the same result. CLI: `--ltx-seed 7`.
- **Trial mode**: runs LTX at full speed without the model or a license, so
  you can see how fast it is on your PC. The video is **not** restored.
  CLI: `--ltx-trial`.
- **LTX only for big mosaics**: big mosaics get LTX, the small ones the faster
  BasicVSR++. A mosaic is big when its longest side, at its biggest, is at least
  this share of the video height. 10% is a good start. Saves time on videos with
  many small mosaics. CLI: `--ltx-auto-split 10`.
- **LTX Encoder** and **LTX Decoder** (**Expert** view): leave them on **Auto**. **Max** is
  faster but a little softer. If Basic Quality looks too soft, set both to **Full**. Another
  choice is downloaded when you press Start. CLI: `--ltx-vae-encoder` and `--ltx-vae-decoder`.

To preview LTX, open the [Segment Editor](segments.md), select a range,
choose LTX and turn on **Restore preview**. The Video Player always uses
BasicVSR++.

### How long it takes

Time for **one hour of a typical 1080p video** (mosaics in about 6 of every 10 minutes) with the
Standard Quality model, the default:

| GPU | Default | Sharper large mosaics | Fast mode |
| --- | ---: | ---: | ---: |
| RTX 5090 | about 40 min | about 50 min | about 35 min |
| RTX 5080 | about 1 h 5 min | about 1 h 25 min | about 55 min |
| RTX 4080 | about 1 h 15 min | about 1 h 40 min | not available |
| RTX 3090 | about 1 h 45 min | about 2 h 15 min | not available |

- Videos where mosaics often come and go take longer. Good Quality is about 1.5x slower, High
  Quality about 2.5x and Top Quality about 5x. An RTX 4090 takes about 1.5x and an RTX 2080 Ti
  about 10x the RTX 5090 time.
- The first LTX run takes longer while Jasna prepares it for your GPU.
- Progress shows four steps. The time left gets accurate after the first one.
- LTX slows down when other apps use the GPU. Close games and browsers.
- **Windows**: LTX fails with "Access is denied" while Windhawk runs inside
  Jasna. Exit Windhawk or add `jasna.exe` to its excluded processes. Jasna
  warns about this when it starts.

### No restoration model

Pick **None** in the **Model** tab when you only want to improve the whole
video: frame generation, upscaling, a color LUT or sharpening. Jasna then
doesn't look for mosaics or restore them, so it loads no restoration model.

```bash
jasna --input input.mp4 --output output.mkv --restoration-model-name none --frame-generation 2x
```

Deinterlacing an interlaced video and 60 → 30 FPS count too. Turn on at least
one of those, or the job stops with "Nothing to do". Ranges and
streaming need a restoration model.

## Secondary restoration

Jasna restores each mosaic as a 256x256 picture. On big mosaics, close-ups and
4K video this can look blurry. A secondary model makes this picture bigger
(512x512 or 1024x1024) before it goes back into the frame, so the result is
sharper.

UNet 4x works on NVIDIA and supported AMD GPUs. RTX Super Res and Topaz TVAI
require NVIDIA.

- **UNet 4x** (for supporters): quality close to TVAI `iris-2`, and faster than
  TVAI. See
  [Supporting the project](../../README.md#supporting-the-project).
- **RTX Super Res** (free): very fast, nothing to install. Quality is
  OK. Some videos flicker, so test a short clip first.
  *(+modi)* `--rtx-strength` (0.0–1.0) dials every RTX pass back toward the
  unprocessed picture, and `--rtx-highbitrate` switches to the clean-source
  upscale models. Both are opt-in; a visual check on the 1080p test clip
  found no artifacts, but whether they look better depends on the source.
  See [cli.md](cli.md).
- **Topaz TVAI**: similar to UNet 4x, but very slow. Needs
  [Topaz Video](https://www.topazlabs.com/topaz-video), which is paid and
  Windows only. Use the `iris-2` model.

With LTX, only RTX Super Res works. *(+modi)* This fork runs it on every LTX
window, not only on large mosaics, and its deblur pass (`low` by default)
sharpens them in the compose pass (see
[changes_vs_upstream.md §3.3](changes_vs_upstream.md#33-sharpening-ltx-windows---secondary-restoration-rtx-super-res)). Example:
`jasna --input input.mp4 --output output.mkv --restoration-model-name ltx --secondary-restoration rtx-super-res`

*(+modi)* In this fork `swiftvr-inline`, `swiftvr-distill` and `relayvsr` also work with LTX without `--ltx-auto-split` (CLI only, see
[changes_vs_upstream.md §3.4](changes_vs_upstream.md#34-secondary-restorers-that-redraw-ltx-windows-swiftvr-inline--swiftvr-distill--relayvsr)).

*(+modi)* This fork adds two more secondary restorers for BasicVSR++, both CLI
only: **SwiftVR** (`swiftvr-inline`, a diffusion model you install yourself;
[swiftvr.md](swiftvr.md)) and the small in-process **SwiftVR distill**
(`swiftvr-distill`, 2x, no venv;
[swiftvr.md](swiftvr.md#swiftvr-distill---secondary-restoration-swiftvr-distill)).

```bash
jasna --input input.mp4 --output output.mkv --secondary-restoration unet-4x
```

For TVAI, set the environment variables `TVAI_MODEL_DATA_DIR` and
`TVAI_MODEL_DIR` to your Topaz Video model folders, like below. `--tvai-args`
changes other Topaz settings.

<img width="505" height="37" alt="Topaz Video environment variables" src="https://github.com/user-attachments/assets/e19ced9d-d549-4e85-b20f-888e42466f1d" />

### Speed and VRAM comparison

Time and VRAM for two 1080p videos:

| Secondary type           | Sample 1 1080p    | Sample 2 1080p    |
| ------------------------ | -----------------:| -----------------:|
| No secondary             | 22s / 10.0 GB VRAM | 11s / 10.7 GB VRAM |
| UNet 4x                  | 29s / 12.5 GB VRAM | 14s / 12.6 GB VRAM |
| RTX Super Res            | 25s / 11.7 GB VRAM | 13s / 11.4 GB VRAM |
| TVAI (2 workers, Iris-2) | 52s / 12.1 GB VRAM | 24s / 12.4 GB VRAM |

## Still-image restoration (SD 1.5)

For images, Jasna uses a different model: a trained Stable Diffusion 1.5
model. Add an image to the queue (or give it to the CLI) and Jasna uses this
model automatically:

```bash
jasna --input photo.png --output restored.png
```

- For supporters. One License code can include SD 1.5, UNet 4x and LTX. See
  [Supporting the project](../../README.md#supporting-the-project).
- Not included in the download. It is about **6.9 GB**. Jasna asks before it
  downloads it from
  [huggingface.co/Kruk2/sd-15-jav](https://huggingface.co/Kruk2/sd-15-jav).
- Needs about **7 GB of VRAM**, a bit more for big 4K images.

This model is experimental. Results change a lot from image to image, but some
are very good. Make a few versions and keep the best one:

```bash
jasna --input photo.png --output restored.png --sd15-variants 4
```

To try seeds one by one in the GUI, use
[Process images interactively](gui.md#images-one-by-one). All options
(`--sd15-steps`, `--sd15-strength`, `--sd15-seed`, ...) are in the
[CLI reference](cli.md#sd-15-image-restoration).

## Appendix A: Converting a restoration model that weights_only=True cannot load

*(+modi)* From torch 2.6, `torch.load` defaults to `weights_only=True` and refuses files that contain anything beyond allowed data such as tensors and dicts.
A BasicVSR++ restoration model saved as a raw training checkpoint contains the training log (mmengine's `HistoryBuffer`), so with this default it stops with:

```
Weights only load failed ... Unsupported global: GLOBAL mmengine.logging.history_buffer.HistoryBuffer
```

This fork reads a restoration model that `weights_only=True` refused once more with `weights_only=False`, with a warning (`jasna/models/basicvsrpp/inference.py`), so it can still read such a file.
Upstream reads with `weights_only=True` only, and placing such a file in an upstream release package makes the engine compilation fail with this error.
To use it with an upstream release package, or to avoid `weights_only=False` (which leaves room for arbitrary code execution), convert it into a file that holds only the weights inference needs, as follows.

### Which file

Two different files circulate under the name `lada_mosaic_restoration_model_generic_v1.2.pth`:

| | Size | sha256 (prefix) | weights_only=True |
| --- | --- | --- | --- |
| Standard (bundled with the Jasna release package) | 78,441,770 bytes | `d404152576ce64fb` | loads |
| Full (training checkpoint) | 287,493,811 bytes | `8c52ccb5cbbf60ae` | fails |

Only the full one needs converting.
To check any other `.pth` without executing it, run the command below.
An empty list `[]` means it loads with `weights_only=True` as is.

```bash
python -I -c "import torch,sys; print(torch.serialization.get_unsafe_globals_in_checkpoint(sys.argv[1]))" model.pth
```

### Requirements

- Run it with the python of the Jasna venv. Opening the full file imports mmengine and numpy 2.x, so without mmengine it stops with `No module named 'mmengine.logging'`.
- `-I` ignores `PYTHONPATH` and the user site-packages. If torch and friends were installed with `pip install --user`, drop `-I`.
- The input must be a training checkpoint (one with a `state_dict` inside). The standard file raises `KeyError: 'state_dict'`, but it never needs converting.
- The file is opened once with `weights_only=False`, so only convert files from a source you trust.
- It uses about 1 GB of memory.

### Converting

```bash
python -I -c "import torch,sys; sd=torch.load(sys.argv[1],map_location='cpu',weights_only=False)['state_dict']; torch.save({k:v for k,v in sd.items() if k.startswith(('generator.','generator_ema.'))}, sys.argv[2])" full.pth converted.pth
```

From the full file this produces 812 keys, about 78 MB (around 78,352,587 bytes).
It only drops the discriminator (`discriminator.`), the perceptual loss (`perceptual_loss.`), the training log and the optimizer state; the weight values are unchanged.
The output's hash and size vary slightly with the output file name.

Check that it loads with `weights_only=True`:

```bash
python -I -c "import torch,sys; print(len(torch.load(sys.argv[1],map_location='cpu',weights_only=True)))" converted.pth
# 812
```

Put the converted file in `model_weights/` and pass it with `--restoration-model-path`, or replace the original file with it.

### Caveats

- **Keep `generator_ema.`.** Jasna's inference uses the EMA weights (`generator_ema.`). A file with only `generator.` loads without an error and restores with the trained, non-EMA weights instead (upstream's behavior since v0.13.0); the result differs from the EMA weights'.
- **The full and standard files hold different weights.** Only the optical-flow part (SPyNet) matches; the other layers come from a different point in training. Converting does not give you the standard file, so record which one you used when comparing results.
- **Rebuild the TensorRT engines.** BasicVSR++ engines are looked up by the model file name only (`<file name>_sub_engines/`), and the weights are not checked. After swapping the standard file and the full (or converted) file under the same name, delete the matching `_sub_engines` folder in `model_weights/`. Otherwise restoration silently runs on engines built from the old weights. Replacing the full file with its converted version keeps the same weights, so no rebuild is needed.

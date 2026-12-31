# Using kukkiri's LTX weights (`+modi`)

[kukkiri](https://github.com/treehog2/kukkiri) publishes `kiyo-ltx-v1`, `kiyo-ltx-v1.1` and
`kiyo-ltx-v1.2`, LTX-2.5 weights fine-tuned to restore mosaics, as plaintext safetensors. This fork cannot read
the official release's LTX weights (they are encrypted), but jasna's LTX inference path is public
code, so these weights run under `--restoration-model-name ltx` once they are converted to
jasna's file layout. This page is the walkthrough.

The weights are not part of jasna. They are a derivative of LTX-2.x under the LTX-2.x Community
License; get them from their publisher ([License and distribution](#license-and-distribution)).

Everything here was run on Linux x86-64 (RTX 5080, 16 GB) and Windows (RTX 5060 Ti, 16 GB).
`kiyo-ltx-v1.2` was run on Linux and Windows; by a user's eye the Windows outputs are fine and on a par with the Linux ones ([Status](#status)).

## The three models

| | `kiyo-ltx-v1.2`, `kiyo-ltx-v1.1` | `kiyo-ltx-v1` |
| --- | --- | --- |
| Published as | The restore LoRA alone (`ltx-v1.2/`, `ltx-v1.1/`). kukkiri fuses it at load into an unchanged LTX-2.5 distilled INT8 transformer (`shared/ltx-2.5-22b-distilled/`) | An INT8 transformer with the restore LoRA fused in (`ltx-v1/`) |
| VAE and prompt embedding | The files of `ltx-v1/` | `ltx-v1/` |
| Conversion option | `--kiyo v1.2`, `--kiyo v1.1` | None (the default) |

`kiyo-ltx-v1.1` came out on 2026-12-14 with kukkiri v0.17.0, `kiyo-ltx-v1.2` on 2026-12-17 with v0.19.0.
kukkiri says that v1.1 invents fewer artifacts (hands, for example) on ambiguous mosaics than v1, and that v1.2 restores more stably and invents hands and fingers much less often. The one it recommends is v1.2.
On the two clips this fork compared by eye (480p and 1080p, 30 seconds each), the v1.1 outputs showed no large difference from v1.
v1.2 and v1.1 were compared on nine clips: most looked on a par, and some showed a difference ([Status](#status)).
How the result looks depends on the video, the seed and taste, so this page does not rank the models. Compare them on your own material.
The shared transformer is the base that kukkiri's versions from v1.1 on have in common.
The sampler settings (2 steps), the VAE and the prompt are the same for all three models, and so were speed and VRAM in jasna ([Status](#status)).

The download and conversion commands below are those for v1.2.
For `kiyo-ltx-v1.1`, read `v1.1` for `v1.2` in them (the folder and file name of the LoRA, and the value of `--kiyo`).
To convert `kiyo-ltx-v1`, leave `--kiyo v1.2` out of the command.

## Requirements

| | |
| --- | --- |
| GPU | An NVIDIA GPU that runs jasna's INT8 LTX path. Checked with 16 GB. Fast mode (section 4) needs an RTX 50 series GPU. |
| Disk | The download is 16.1 GB each for v1.2 and v1.1, and 14.8 GB for v1. v1.2 and v1.1 share every file but the LoRA (1.3 GB), so with one of them in place the other is 1.3 GB more (30.8 GB for all three). The converted transformer is 13.4 GB per model. The VAE is a hard link and costs nothing. The fast-mode file is another 7.7 GB; converting from the bf16 base (section 5) downloads another 43.3 GB. |
| jasna | A development install of this fork ([Linux](building_linux.md), [Windows](building_windows.md)). A built distribution (frozen build) cannot use these weights ([Known limits](#known-limits)). |

## 1. Download the weights

They are at <https://huggingface.co/treehog/kukkiri>, with no sign-in.
v1.2 takes four files from three folders there, into one folder here.

```bash
mkdir -p ~/kukkiri-ltx && cd ~/kukkiri-ltx
B=https://huggingface.co/treehog/kukkiri/resolve/main
curl -L -O $B/shared/ltx-2.5-22b-distilled/ltx-2.5-22b-distilled-transformer-int8.safetensors
curl -L -O $B/ltx-v1.2/kiyo-ltx-v1.2-lora.safetensors
curl -L -O $B/ltx-v1/kiyo-ltx-v1-vae.safetensors
curl -L -O $B/ltx-v1/kiyo-ltx-v1-prompt.safetensors
sha256sum *.safetensors
```

On Windows (PowerShell), as below. The Windows examples from here on keep the weights in
`D:\kukkiri-ltx`.

```powershell
New-Item -ItemType Directory -Force D:\kukkiri-ltx; cd D:\kukkiri-ltx
$B = "https://huggingface.co/treehog/kukkiri/resolve/main"
curl.exe -L -O "$B/shared/ltx-2.5-22b-distilled/ltx-2.5-22b-distilled-transformer-int8.safetensors"
curl.exe -L -O "$B/ltx-v1.2/kiyo-ltx-v1.2-lora.safetensors"
curl.exe -L -O "$B/ltx-v1/kiyo-ltx-v1-vae.safetensors"
curl.exe -L -O "$B/ltx-v1/kiyo-ltx-v1-prompt.safetensors"
Get-FileHash *.safetensors -Algorithm SHA256
```

Write `curl.exe`, not `curl` (in Windows PowerShell 5.1 `curl` is an alias of another command).
`Get-FileHash` prints the SHA-256 in upper case.

| File | Model | Size (bytes) | SHA-256 |
| --- | --- | --- | --- |
| `ltx-2.5-22b-distilled-transformer-int8.safetensors` | v1.2, v1.1 | 13,364,075,432 | `43e7d04bb8778f608971062a01217f75e638fe2b9f49505fbcd8e9f0986bfb09` |
| `kiyo-ltx-v1.2-lora.safetensors` | v1.2 | 1,308,756,368 | `78a98c2f09f7069ada663d5105ec0a8a6b6896d002cf65026b3e723efa3c23b4` |
| `kiyo-ltx-v1.1-lora.safetensors` | v1.1 | 1,308,756,368 | `607b75857810ce3fdcdf74947bb039f0ddcccbd72f9bfee5770e04e979795d57` |
| `kiyo-ltx-v1-vae.safetensors` | all | 1,452,269,922 | `685b06ee3d9b2039647698fc4ea33175112462fc374e2777312c907897dfce8d` |
| `kiyo-ltx-v1-prompt.safetensors` | all | 8,388,704 | `46f8652e075d12b501f6a21bda80e373dd956aa0f1ce897ca0c82ff7b21af511` |
| `kiyo-ltx-v1-transformer.safetensors` | v1 | 13,364,075,432 | `9712079e1b0ee20a9a47efbd0278cc4fb0eb7b88f9571e9d4d9fdfec70ccc94e` |

For `kiyo-ltx-v1`, take `kiyo-ltx-v1-transformer.safetensors` from `ltx-v1/` into the folder with the VAE and the prompt (it needs neither the shared transformer nor the LoRA of v1.1 or v1.2).
The files that differ between the models have different names, so one folder can hold them all.
Earlier versions of this page called the folder `~/kukkiri-ltx-v1` (`D:\kukkiri-ltx-v1`). If you already have v1 there, add the shared transformer and v1.2's LoRA to that folder and use it as it is. If you have v1.1, add only v1.2's LoRA.

`kiyo-ltx-v1-lora.safetensors` in `ltx-v1/` is needed only for [converting v1 from the bf16 base](#5-converting-from-the-bf16-base) and for [another LoRA strength](#another-lora-strength---lora-strength) with v1.

## 2. Convert

Run from the jasna checkout with jasna's venv.

```bash
.venv/bin/python scripts/ltx_lora_training/convert_kukkiri_ltx.py --kiyo v1.2 ~/kukkiri-ltx model_weights/ltx-kukkiri
```

Windows:

```powershell
.venv\Scripts\python scripts\ltx_lora_training\convert_kukkiri_ltx.py --kiyo v1.2 D:\kukkiri-ltx model_weights\ltx-kukkiri
```

The examples below write to `model_weights/ltx-kukkiri`.
To convert more than one model, give each its own output folder (`model_weights/ltx-kukkiri-v1.2`, for example).
The transformer has the same file name for all of them, so a second conversion into one folder overwrites the first.

The output folder gets three files, named like jasna's 2-step model (`--restoration-model-name ltx`).

| File | Contents |
| --- | --- |
| `ltx-restore-alpha2-distill2-int8.safetensors` | The converted transformer, with kukkiri's prompt embedding as `prompt_context` and the sampler settings as metadata |
| `vae.safetensors` | kukkiri's VAE: a hard link, or a copy where linking fails (on Windows, a copy of 1.5 GB when the weights and the output folder are on different drives) |
| `vae-decoder-full.safetensors` | An empty file. This VAE takes no tuned decoder, but the model folder needs the name |

For v1.1 and v1.2 the script dequantizes the shared transformer, adds the LoRA's 480 modules as `W + B·A` and quantizes the result (it prints `fused LoRA modules: 480, scale 1`).
That is the formula kukkiri fuses the two with at load.
Adding v1's LoRA to the shared transformer this way gave the published v1 transformer to within its INT8 rounding (a relative difference per layer of at most 0.043, 0.017 on average; what the LoRA adds is 0.09 on average).
The tensors the LoRA does not touch were bit-identical in the two transformers.

The script ends by printing the largest relative error the conversion adds to a layer's output.
About 0.014 is normal (for v1.2, 0.0143 on Linux and 0.0144 on Windows; for v1.1, 0.0143 on Linux and 0.0144 on Windows; for v1, 0.0142 on Linux and 0.0144 on Windows). It takes 15 to 19 seconds on an RTX 5080 and 40 seconds on an RTX 5060 Ti (v1).

### Another LoRA strength (`--lora-strength`)

`--lora-strength` is how strongly the restore LoRA is added (default 1.0).
It is kukkiri's `--ltx-strength`, for which kukkiri recommends 0.7 to 1.2.
kukkiri describes lower values as inventing less detail and restoring less firmly.

jasna fuses the LoRA when converting, so each strength is a conversion of its own, into its own folder.

```bash
.venv/bin/python scripts/ltx_lora_training/convert_kukkiri_ltx.py --kiyo v1.2 ~/kukkiri-ltx model_weights/ltx-kukkiri-s08 --lora-strength 0.8
```

Windows:

```powershell
.venv\Scripts\python scripts\ltx_lora_training\convert_kukkiri_ltx.py --kiyo v1.2 D:\kukkiri-ltx model_weights\ltx-kukkiri-s08 --lora-strength 0.8
```

v1's transformer already has the LoRA fused in, so v1 needs `kiyo-ltx-v1-lora.safetensors` too. The script adds only the difference to 1 (-0.2 for 0.8).
A file converted at a strength other than 1 says `LoRA strength 0.8` in the `weights_source` of the settings tag in the output.
The picture at strengths other than 1 has not been checked with jasna.

### Using a folder converted with `0.12.4+modi`

Upstream renamed the transformer file of the 2-step model from `alpha1` to `alpha2` in v0.13.0.
A folder converted with `0.12.4+modi` or older holds `ltx-restore-alpha1-distill2-*.safetensors`, which `0.13.0+modi` and later do not find as it is.
The contents are the same, so there is no need to convert again. Either of these works:

- **Rename the files.** Run this inside the folder:

  ```bash
  cd model_weights/ltx-kukkiri
  for f in ltx-restore-alpha1-distill2-*.safetensors; do mv "$f" "${f/alpha1/alpha2}"; done
  ```

  Windows (PowerShell):

  ```powershell
  cd model_weights\ltx-kukkiri
  Get-ChildItem ltx-restore-alpha1-distill2-*.safetensors | Rename-Item -NewName { $_.Name -replace 'alpha1','alpha2' }
  ```

- **Keep the names and read the folder as the model `ltx-v1`.** `--restoration-model-name ltx-v1` (`ltx-4step-v1` for the 4-step model) looks for the model under its `alpha1` file names (in the GUI, "Standard Quality v1" in the model list of the **Expert** view). Prefer this when a `0.12.4+modi` checkout uses the same folder. Upstream replaced the `--ltx-previous-models` option of `0.13.0+modi` with these model names in v0.13.1.

Without either, the CLI stops with the error `the LTX model in <folder> uses the file names of Jasna 0.12 ...`, which points to these two ways out.

## 3. Run

```bash
.venv/bin/python -m jasna --input in.mp4 --output out.mp4 \
    --restoration-model-name ltx --restoration-model-path model_weights/ltx-kukkiri
```

Windows:

```powershell
.venv\Scripts\python -m jasna --input in.mp4 --output out.mp4 `
    --restoration-model-name ltx --restoration-model-path model_weights\ltx-kukkiri
```

The other LTX options (`--ltx-large-canvas`, `--ltx-overlap`, `--ltx-seed`,
`--secondary-restoration rtx-super-res` and so on) work as usual. `--ltx-fast` needs the NVFP4 file
([Fast mode (NVFP4)](#4-fast-mode-nvfp4)).
The secondary restoration can also be `swiftvr-inline`, `swiftvr-distill` or `relayvsr`
(`--ltx-auto-split` is turned off when it is not given; see [changes_vs_upstream.md §3.4](changes_vs_upstream.md#34-secondary-restorers-that-redraw-ltx-windows-swiftvr-inline--swiftvr-distill--relayvsr), with measurements).

**Full speed needs the native block.**
The transformer blocks run either in the C++/CUDA native block or on the slower torch.compile path.
A log line `LTX native blocks off` means the run is on the torch.compile path.
On Windows a plain shell does not build the native block, so build it ahead of time with
[Section 6.5 of building_windows.md](building_windows.md#65-optional-build-the-native-ltx-block-ahead-of-time) (one to two minutes, once).
On Linux it is built on the first run when `nvcc`, a C++ compiler and ninja are present.
On an RTX 5060 Ti in fast mode, LTX took 41.4 s with the native block and 68.0 s on the torch.compile path for the bundled test clip.

### In the GUI

The GUI has no field for a model folder: it reads the LTX model from `model_weights/ltx-restore/`.
Convert into that folder, or put the three files there.

```bash
.venv/bin/python scripts/ltx_lora_training/convert_kukkiri_ltx.py --kiyo v1.2 ~/kukkiri-ltx model_weights/ltx-restore
```

Windows:

```powershell
.venv\Scripts\python scripts\ltx_lora_training\convert_kukkiri_ltx.py --kiyo v1.2 D:\kukkiri-ltx model_weights\ltx-restore
```

On Windows, if you have already converted into `model_weights\ltx-kukkiri`, a junction saves
converting again. Creating one needs no administrator rights.

```powershell
cmd /c mklink /J model_weights\ltx-restore model_weights\ltx-kukkiri
```

Remove it with `cmd /c rmdir model_weights\ltx-restore`: only the junction goes, the converted
files stay. If `model_weights\ltx-restore` already holds another model, rename that folder out of
the way first instead of deleting it.

Start the GUI from the jasna checkout (`.venv\Scripts\python -m jasna`, on Linux
`.venv/bin/python -m jasna`). The `model_weights` of the folder you start in comes first, so
starting elsewhere reads that folder's `model_weights` if it has one.

Pick "LTX (Standard Quality)" (the 2-step model) as the restoration model. The other LTX
qualities have no files here, so a run with them does not start; "fast" (NVFP4) starts once the
NVFP4 file is in the folder ([Fast mode (NVFP4)](#4-fast-mode-nvfp4)). Leave the VAE
encoder and decoder on "auto".

Before starting, check that "Trial mode (speed test)" is off. With no model files in
`model_weights/ltx-restore/` the GUI locks trial mode on, and that run is a speed test without
weights: its output is not restored, and the progress line ends in `(trial)`. A run on kukkiri's
weights shows no `(trial)`, and the `settings:` line of the log has `"weights_source":"kukkiri ..."`.

## 4. Fast mode (NVFP4)

`--ltx-fast` runs the transformer in NVFP4 (4-bit weights and activations) and needs an RTX 50
series GPU. `--quant nvfp4` writes that file, `ltx-restore-alpha2-distill2-nvfp4.safetensors`
(7.7 GB), beside the INT8 one; the two share the VAE files, so one folder serves both.

```bash
.venv/bin/python scripts/ltx_lora_training/convert_kukkiri_ltx.py --kiyo v1.2 ~/kukkiri-ltx model_weights/ltx-kukkiri --quant nvfp4
.venv/bin/python -m jasna --input in.mp4 --output out.mp4 \
    --restoration-model-name ltx --restoration-model-path model_weights/ltx-kukkiri --ltx-fast
```

Windows:

```powershell
.venv\Scripts\python scripts\ltx_lora_training\convert_kukkiri_ltx.py --kiyo v1.2 D:\kukkiri-ltx model_weights\ltx-kukkiri --quant nvfp4
.venv\Scripts\python -m jasna --input in.mp4 --output out.mp4 `
    --restoration-model-name ltx --restoration-model-path model_weights\ltx-kukkiri --ltx-fast
```

The error the script prints is about 0.10 here (0.1022 for v1, 0.0999 for v1.1, 0.0998 for v1.2): four bits round much more coarsely than
eight. Ten linears per block become NVFP4 (the attention projections and the feed-forward); the
gate projections are stored in bf16, as in upstream's NVFP4 files. The quantizer is the one the
runtime applies to activations (one scale per 16 inputs of a row, round to nearest); it is not
calibrated on data.

The first NVFP4 run on a GPU starts with jasna's speed test for that GPU and model (42 s on an
RTX 5060 Ti); later runs do not.

## 5. Converting from the bf16 base

The transformers kukkiri publishes are rounded to INT8, for every model. v1's is LTX-2.5's
distilled transformer with the restore LoRA fused in and then rounded; the shared transformer of
v1.1 and v1.2 is the same distilled transformer rounded as it is. Converting from the bf16 transformer and
the LoRA instead rounds the weights once, not twice.

| File | Size | From |
| --- | --- | --- |
| `ltx-2.5-22b-distilled-transformer-bf16.safetensors` | 42,018,190,584 bytes | <https://huggingface.co/Lightricks/LTX-2.5>, folder `diffusion_models/`. Needs a Hugging Face login that has accepted the license. Take the `distilled` file, not `dev` (same size). SHA-256 `31eb3cad89b9e54e99dd3baf286f70825ac4f6c660a70d9184d895be76d7bff4` |
| `kiyo-ltx-v1.2-lora.safetensors` | 1,308,756,368 bytes | The LoRA of v1.2 (for v1.1, `kiyo-ltx-v1.1-lora.safetensors`), one of the files of [section 1](#1-download-the-weights) |
| `kiyo-ltx-v1-lora.safetensors` | 1,308,756,832 bytes | The LoRA of v1, in kukkiri's `ltx-v1/` folder. SHA-256 `806ea78fcfdd09db0623f5f8f009606be472cb383c51359aa7d732308c3b10ce` |

Put the LoRA of the model you convert in the folder with kukkiri's other files and pass the base with `--base`. The VAE
and the prompt file are still read from that folder; kukkiri's transformer is not needed.

```bash
.venv/bin/python scripts/ltx_lora_training/convert_kukkiri_ltx.py --kiyo v1.2 ~/kukkiri-ltx model_weights/ltx-kukkiri \
    --base ~/ltx-2.5-22b-distilled-transformer-bf16.safetensors --quant nvfp4
```

Windows:

```powershell
.venv\Scripts\python scripts\ltx_lora_training\convert_kukkiri_ltx.py --kiyo v1.2 D:\kukkiri-ltx model_weights\ltx-kukkiri `
    --base D:\ltx-2.5-22b-distilled-transformer-bf16.safetensors --quant nvfp4
```

Run it once per `--quant`. The script reads only the video branch of the base (its audio branch
and connectors are skipped) and fuses the LoRA's 480 modules. The strength is the 1.0 that the
metadata of v1's LoRA gives, and 1 for the LoRAs of v1.1 and v1.2, which have no metadata; `--lora-strength`
multiplies it. When kukkiri's transformer is in the folder too, it also compares the two (for
v1.1 and v1.2, against the shared transformer with the LoRA added). This is what v1 prints:

```text
  fused LoRA modules: 480, scale 1
  against kukkiri kiyo-ltx-v1-transformer.safetensors: linears differ by at most 0.0332 (its INT8 rounding), 786 of 786 other tensors identical
```

A difference of that size is the rounding of kukkiri's INT8; a wrong base (the `dev` file) gives
a larger one and tensors that are not identical.

**For v1.1 and v1.2 this path has not been run on the real base** (only the tests, on small tensors, cover
it). The numbers below are those of v1.

What it buys is small. For INT8 the error per layer is 0.0145 either way (it is measured against
the weights the script quantizes); the outputs of the two INT8 files differ by 40.6 dB PSNR on a
20 s clip. For NVFP4 the 4-bit rounding (0.10) dwarfs the INT8 rounding it avoids (0.01 to 0.03).
The output's settings tag names the source either way, for example
`"weights_source":"LTX-2.5 ltx-2.5-22b-distilled-transformer-bf16.safetensors + kukkiri kiyo-ltx-v1-lora.safetensors (bf16 + LoRA -> NVFP4)"`.

## 6. Restoring the whole frame (`--ltx-full-frame`)

The ordinary LTX path restores only the mosaics the detector finds.
With `--ltx-full-frame` nothing is detected: every scene's whole frame goes to LTX at its own resolution, and every pixel is replaced by LTX's output.
The option is for videos with a treatment the detector does not find, such as a blur. It exists in the CLI only.
The idea is the one of kukkiri's `--full-frame`, but the window length, the way windows are joined and the seed are jasna's, so the output does not match kukkiri's pixel for pixel.

```bash
.venv/bin/python -m jasna --input in.mp4 --output out.mp4 \
    --restoration-model-name ltx --restoration-model-path model_weights/ltx-kukkiri --ltx-full-frame
```

Windows:

```powershell
.venv\Scripts\python -m jasna --input in.mp4 --output out.mp4 `
    --restoration-model-name ltx --restoration-model-path model_weights\ltx-kukkiri --ltx-full-frame
```

- **Every pixel is replaced by a generated one.** The untreated parts (faces, the background) are redrawn as well. The output is generated content, not the original content brought back.
- **Frame size**: the frame is not scaled. It is padded on the bottom and right to an LTX canvas: 1280x720 becomes 1280x736, 960x720 becomes 1024x736 and 640x480 becomes 768x480. The padding is cut off again, so the output has the resolution of the input.
- **Videos above 720p**: up to the 1280x736 canvas, a 16 GB GPU encodes and decodes a window in one pass. A larger video gets a warning and the job goes on. On a GPU whose VRAM does not hold a window in one pass, the encode and the decode run 16 frames at a time and fewer transformer blocks stay resident in VRAM. 1920x1080 ran to the end on a 16 GB GPU, at about 3 times the time per frame of 1280x720 (see the table below). Videos above 1920x1080 were not run.
- **Chunks that follow the free VRAM**: before a window is encoded or decoded, jasna reads the free GPU memory and chooses between one pass and chunks of 16 frames in time. A whole frame at 1280x720 takes 8.6 GiB for one window's decode, which leaves little room on a 16 GB card. If another program (a browser, for example) takes VRAM during the compose pass, the windows from then on are computed in chunks and the job goes on (see Known limits). If it stops even so, running the same command again does only the compose pass over, from the saved windows.
- **Scene cuts**: every scene is one track. No window crosses a cut, so no frame of the scene before is mixed in.
- **Videos above 30 fps**: as in the ordinary LTX path, a 59.94 fps video is thinned to 29.97 fps by default (the output is 29.97 fps as well).
- **Cannot be combined with**: a restoration model other than LTX, `--secondary-restoration`, `--ltx-large-canvas`, `--segments auto`, `--upscale-order before`, a VR video (two views side by side). Each stops with an error. `--segments` with ranges works.
- **`--ltx-auto-split`**: becomes `0` unless you pass it. A value above `0` is an error.
- **No detector.** A job that is LTX only does not load the detector, and the detection settings such as `--min-detection-duration` have no effect.
- **Speed test**: the first time jasna processes a long video (2090 frames or more), it runs an LTX speed test first. Whole-frame restoration keeps a record of its own per canvas size, so the test runs once for that size even when the ordinary runs have a record (26 seconds at 960x720). The record of the ordinary runs is not changed.
- **`--upscale` (after the restoration), `--frame-generation`, the diffusion VAE and `--ltx-trial`** are not refused together with it, but were not run. With `--ltx-fast` (NVFP4), 663 frames at 1280x720 ran to the end in 87 to 88 s on Windows (RTX 5080, 2026-12-31; denoise 3.53 s per window-step, all 48 blocks resident). It was not run on Linux.

**Time and VRAM** (Linux, RTX 5080 16 GB, INT8 `kiyo-ltx-v1.2`, 2026-12-20; the rows of 30,509 frames and of 1920x1080 are from 2026-12-30):

| Input | Canvas | Frames (windows) | Whole job | Encode (s / window) | Denoise (s / window-step) | Decode (s / window) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1280x720, 30 fps | 1280x736 | 663 (7) | 95 to 99 s | 1.78 | 4.33 | 2.66 |
| 1280x720, 30 fps | 1280x736 | 1296 (13) | 175 s | 1.78 | 4.35 | 2.63 |
| 1280x720, 59.94 fps (1529 frames thinned to 765) | 1280x736 | 765 (8) | 106 s | 1.77 | 4.31 | 2.62 |
| 960x720, 30 fps, 10 scene cuts | 1024x736 | 2869 (34) | 315 s (with the 26 s speed test) | 1.41 | 3.13 | 2.09 |
| 640x480, 24 fps | 768x480 | 359 (4) | 24 s | 0.69 | 1.20 | 1.04 |
| 1280x720, 30 fps, 17 minutes | 1280x736 | 30,509 (295) | 3,904 s | 1.77 | 4.36 | 2.64 |
| 1920x1080, 30 fps | 1920x1088 | 602 (6) | 250 s | 5.47 | 14.68 | 7.12 |
| 1920x1080, 30 fps, 17 minutes | 1920x1088 | 31,446 (303) | 13,066 s (with 100 s of speed test) | 5.51 | 15.00 | 7.14 |

Denoise on the 512 px canvas takes 0.82 s per window-step, so a whole 1280x720 frame takes about 5 times as long per window.
The whole card's peak VRAM (the value in jasna's log) was 13.8 to 15.5 GB, close to the card's total (15.5 GB).
38 to 41 of the 48 blocks were resident.
There was no out of memory error and no retried allocation.

In the two 1920x1080 rows every window was encoded and decoded 16 frames at a time, and 32 of the 48 blocks were resident.
The process's peak VRAM was 14.2 GiB and the whole card's 15.9 GiB.
In the run of 31,446 frames the GPU refused the memory of one window's encode once, and the job went on with 16 frames at a time.
A frame took 0.42 s, about 3.2 times the 0.13 s of the 17 minute video at 1280x720.

**Windows** (RTX 5080 16 GB, driver 621.47, INT8 `kiyo-ltx-v1.2`, 2026-12-31) ran 663 frames at 1280x720 and 602 frames at 1920x1080 as well.

| Input | Canvas | Frames (windows) | Whole job | Encode (s / window) | Denoise (s / window-step) | Decode (s / window) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1280x720 | 1280x736 | 663 (7) | 98 s | 1.71 | 4.28 | 2.68 |
| 1920x1080, 30 fps | 1920x1088 | 602 (6) | 267 to 271 s | 5.30 | 16.1 | 7.15 |

At 1280x720 the windows were encoded and decoded in one pass, and 41 to 43 of the 48 blocks were resident.
At 1920x1080 every window was encoded and decoded 16 frames at a time, and 35 blocks were resident.
The times per window were within 4% of the ones on Linux, except the denoise at 1920x1080.
The denoise at 1920x1080 took about 10% longer than on Linux (16.1 s against 14.7 s), and the cause is not known.
No run showed the large slowdown that spilling into shared GPU memory would cause.
The whole card's peak VRAM (the value in jasna's log) was 15.5 to 15.9 GiB, and some runs reached the card's total (15.9 GiB).
There was no out of memory error and no retried allocation.

## What the conversion does

kukkiri's transformer has the tensors of jasna's LTX model files (48 blocks and the top layers).
Five things differ; the converter and two runtime changes bridge them.

| | kukkiri | jasna (upstream's models) | Bridged by |
| --- | --- | --- | --- |
| Tensor names | `model.diffusion_model.transformer_blocks.N.*` | `blocks.N.*` | Renamed at conversion |
| INT8 layout | Plain INT8 with a scale per row | ConvRot W8A8 (INT8 of the weight rotated along its inputs by a Hadamard matrix) | Dequantized, rotated and quantized again at conversion |
| Prompt embedding | `video_encoding` in its own file | `prompt_context` inside the transformer file | Embedded at conversion |
| Frame rate of the temporal positions | 30 | 24 | Written as the `position_fps` metadata, read by the runtime |
| VAE | LTX-2.5's conv VAE (`CausalVideoAutoencoder`) | Diffusion VAE (`CausalDiffusionVAE`) | A conv decoder in the runtime |

The sampler settings are those of kukkiri's `ltx.py`: sigmas 1.0 / 0.725 / 0.0 (2 steps), no CFG,
no STG. jasna reads them from the model file's metadata, so the converter only writes them.

v1.1 and v1.2 add the fusing of the LoRA. The LoRA file holds `lora_A` and `lora_B` (rank 128, bf16) for ten
linears in each of the 48 blocks (the attention projections and the feed-forward), and no
metadata. The script dequantizes the weight of the shared transformer, adds `B·A` and quantizes
the sum as in the table above. The gate projections have no LoRA and stay those of the shared
transformer.

The three runtime changes leave the behaviour with upstream's model files as it was.

- **`position_fps`** (`jasna/ltx/sampler.py`, `jasna/ltx/transformer.py`): when the model file's metadata has `position_fps`, the temporal positions use that frame rate; without it they use upstream's 24. The key is this fork's own.
- **Settings tag** (`jasna/settings_tag.py`, `jasna/ltx/model_files.py`): the converted file sits under the file name of upstream's 2-step model, so the `weights` key of the settings tag in the output cannot tell it from upstream's weights. The converter writes where the file came from as the `converted_from` metadata; when the runtime finds it, the tag carries it as `weights_source` in place of `weights_release` (the name of upstream's release). Examples: `"weights_source":"kukkiri kiyo-ltx-v1-transformer.safetensors (plain int8 -> ConvRot int8)"` for v1, `"weights_source":"kukkiri ltx-2.5-22b-distilled-transformer-int8.safetensors + kiyo-ltx-v1.1-lora.safetensors (plain int8 + LoRA -> ConvRot int8)"` for v1.1 (for v1.2 the LoRA's name there is `kiyo-ltx-v1.2-lora.safetensors`).
- **Conv VAE** (`jasna/models/ltx_vae/conv_video_decoder.py`, `loader.py`): for a `CausalVideoAutoencoder` config the existing encoder is used, and the decoder is a convolutional one ported from ltx-core. It decodes a whole window in one pass when the free GPU memory holds that, and in time chunks when it does not (see Known limits). On GPUs that run it in bf16 (SM 8.0 and later) it is compiled with `torch.compile` for fixed shapes, as the encoder is. The first decode pays for the compile (a little over ten seconds on an RTX 5080); the result stays in torch's compile cache, so in later runs the first decode takes 2 to 3 s. GPUs that run it in fp32 (before SM 8.0) do not compile it. The decode in chunks is not compiled.

## Status

- **Whole-frame restoration (`--ltx-full-frame`)** (Linux, RTX 5080, 2026-12-20, v0.13.2 base, `kiyo-ltx-v1.2`): six clips at 480p and 720p (24 to 59.94 fps, 359 to 2869 frames) ran to the end with the expected frame counts. Time and VRAM are in the table of [section 6](#6-restoring-the-whole-frame---ltx-full-frame). `--segments` with ranges (one range and two ranges) ran to the end as well. The user compared nine outputs of the prototype that came before the product code with the outputs of kukkiri itself (Windows, `kiyo-ltx-v1.1`, `--full-frame`) by eye, and found them on the same level. The product code makes the same plan as the prototype, and in a pair of runs of one clip made one after the other every frame of the output matched bit for bit (the other pairs differed by a mean luma PSNR of 43.8 to 49.9 dB, the level at which repeated runs of the same code differ). With `kiyo-ltx-v1.1`, the prototype's outputs of two clips showed differences from kukkiri's own outputs by eye; the reason is still being looked into. Without the option, the outputs of three configurations that do not use LTX matched the ones from before the change bit for bit.
- **Whole-frame restoration (`--ltx-full-frame`) on Windows** (RTX 5080, driver 621.47, 2026-12-31, v0.13.2 base, `kiyo-ltx-v1.2`): two clips at 1280x720 (360 and 663 frames) and one at 1920x1080 (602 frames) ran to the end, and the frame counts and audio packet counts matched the input. The times are in [section 6](#6-restoring-the-whole-frame---ltx-full-frame). At 1920x1080 every window was encoded and decoded 16 frames at a time. `--segments` with a range and `--ltx-fast` ran to the end as well. The ordinary LTX jobs (the 512 px and the 768 px canvas) took the same encode, denoise and decode times as the code before the change for chunks, within 2%, and their outputs differed by a luma PSNR of 46.7 and 49.9 dB. The user checked the outputs by eye and found no problem, on the same level as Linux. It was not run on an RTX 5060 Ti.
- **Linux** (RTX 5080, 2026-12-17, v0.13.1 base, `kiyo-ltx-v1.2`): the conversion took 19 s with an error of 0.0143 for INT8 and 12 s with 0.0998 for NVFP4. The two clips and seven configurations of the v1.1 entry below completed with the input's frame count. Denoising (0.82 s per window-step at 512 px, 2.27 s at 768 px, 0.59 s with `--ltx-fast`) and decoding (0.74 s and 1.67 s per window) took as long as with v1.1. The peak VRAM of the whole card, as jasna logs it, was 13.7 to 14.2 GB for INT8 and 10.7 GB with `--ltx-fast`. Against v1.1's outputs the luma PSNR was 42.5 to 45.8 dB (two runs of v1.1 differ by 46.7 and 50.2 dB). The output's settings tag carries v1.2's `weights_source`.
- **v1.2 against v1.1** (Linux, RTX 5080, 2026-12-17): nine clips from 480p to 4K (20 to 34 s, 512 px, `--ltx-auto-split 0`) ran with both, and the restored areas were compared in numbers. These show how large the difference is and do not rank the picture quality. With v1.1 as 100, v1.2 gave 98 to 106 for texture, 98 to 112 for edge strength and 99 to 106 for flicker; another seed with v1.1 gave 100 to 102, 100 to 103 and 100 to 102. A user compared the nine outputs side by side without knowing which model was which (the two 59.94 fps clips at the default 29.97 fps) and found seven on a par; two showed a difference in the drawing of details or in how the texture changes over time. Each was seen with one seed only, so the difference between the models and the variation between seeds were not told apart.
- **Windows** (RTX 5060 Ti, 2026-12-17, v0.13.1 base, `kiyo-ltx-v1.2`): the conversion took 48 s with an error of 0.0144 for INT8 and 35 s with 0.1021 for NVFP4. The two clips and six configurations of the Windows entry of v1.1 (512 px, `--secondary-restoration relayvsr` and `--ltx-fast` on 480p; 512 px, 768 px (`--ltx-large-canvas`) and `--secondary-restoration rtx-super-res` on 1080p) completed with the input's frame count. Denoising (1.87 to 1.89 s per window-step at 512 px, 5.30 s at 768 px, 1.48 s with `--ltx-fast`) and decoding (1.80 to 1.86 s per window, 3.98 s at 768 px) took as long as with v1.1. The peak VRAM of the whole card was 10.6 to 14.4 GB. Against v1.1's outputs the luma PSNR was 42.4 to 45.7 dB. The output's settings tag carries v1.2's `weights_source`. By the user's eye the outputs are fine and on a par with the Linux ones (not ranked against v1.1).
- **Linux** (RTX 5080, 2026-12-14, v0.13.1 base, `kiyo-ltx-v1.1`): the conversion took 19 s with an error of 0.0143 for INT8 and 15 s with 0.0999 for NVFP4. A 480p 30 s video (890 frames) completed at 512 px, with `--ltx-auto-split 0`, with `--secondary-restoration relayvsr` and with `--ltx-fast`; a 1080p 30 s video (899 frames) at 512 px, at 768 px (`--ltx-large-canvas`) and with `--secondary-restoration rtx-super-res`. All seven runs gave the input's frame count (9 windows each). At 512 px denoising took 0.81 s per window-step and decoding 0.74 s per window (2.26 s and 1.65 s at 768 px; 0.59 s per window-step with `--ltx-fast`), as in the v1 runs of the same day. The peak VRAM of the whole card was at the same level too (13.7 to 14.4 GB for INT8, 10.5 GB with `--ltx-fast`). Against v1's output for the same video and settings the luma PSNR was 42.7 to 45.7 dB (two runs of v1 differ by 46 to 50 dB). A model converted with `--lora-strength 0.8` completed on the 480p video as well, 46.1 dB luma PSNR from the output at strength 1. A user compared the v1.1 outputs by eye with the v1 outputs of the same clips and saw no large difference on these two clips.
- **Windows** (RTX 5060 Ti, 2026-12-14, v0.13.1 base, `kiyo-ltx-v1.1`): the conversion took 36 s with an error of 0.0144 for INT8 and 26 s with 0.1023 for NVFP4. A 480p 30 s video (890 frames) completed at 512 px, with `--secondary-restoration relayvsr` and with `--ltx-fast`; a 1080p 30 s video (899 frames) at 512 px, at 768 px (`--ltx-large-canvas`) and with `--secondary-restoration rtx-super-res`. All six runs gave the input's frame count, in 81 to 171 s, with a peak VRAM of the whole card of 11.9 to 14.5 GB. The output's settings tag carries v1.1's `weights_source`. A user compared the outputs by eye with the v1 outputs of the same clips and found them on a par on this material.
- **Linux** (RTX 5080, 2026-11-27, v0.12.4 base): the bundled test clip (1080p, 30 fps, 10 s) and a 30 s 1080p clip whose crops exceed 512 px (899 frames, 9 windows) ran to the end with the input's frame count. The LTX part of the 30 s clip took 40 s on the default 512 px canvas (denoise 0.85 s per window-step, decode 0.99 s per window) and 102 s at 768 px with `--ltx-large-canvas` (2.37 s and 2.35 s). Peak VRAM was 13.3 GB in both. LTX keeps blocks resident in whatever VRAM is free (37 of 48 here), so that figure is not what the model needs.
- **No effect on upstream-format models**: a self-trained model (diffusion VAE) run under the same conditions with the code before and after this change gave bit-identical output.
- **Windows** (RTX 5060 Ti, 2026-11-27, v0.12.3 base): eight clips from 480p to 1080p and 24 to 59.94 fps (10 to 355 s) ran to the end with the input's frame count and duration. Denoising took about 2.05 s per step. By the user's eye it restored better than their own IC-LoRA model.
- **Windows** (RTX 5060 Ti, 2026-11-27, v0.12.4 base): the conversion gave an error of 0.0144 in 40 s. The bundled test clip ran to the end three ways (300 frames): at 512 px, at 768 px (`--ltx-large-canvas`) and with `--secondary-restoration rtx-super-res`. Denoising took 2.04 s per window-step at 512 px and 5.65 s at 768 px; decoding 2.43 s and 5.72 s per window. Peak VRAM of the whole card was 13.3 GB at 512 px and 15.5 GB at 768 px (about 2.5 GB of that is other applications). In the GUI, driven from the window, a 1080p video of 6242 frames (56 windows) with RTX Super Res took 541 s for the LTX part. The output's settings tag carries `weights_source`, and the result passed by the user's eye.
- **Windows** (RTX 5060 Ti, 2026-11-28): runs with `--secondary-restoration swiftvr-inline` / `swiftvr-distill` / `relayvsr` also finished at 512 px (two 30 s clips), and `swiftvr-distill` at 768 px too. The measurements are in [section 3.4 of changes_vs_upstream.md](changes_vs_upstream.md#34-secondary-restorers-that-redraw-ltx-windows-swiftvr-inline--swiftvr-distill--relayvsr).
- **Windows** (RTX 5060 Ti, 2026-12-02, NVFP4 and the bf16 base): `--ltx-fast` ran to the end on the bundled test clip and a 20 s 720p clip (602 frames, 21 windows), with files converted from kukkiri's INT8 transformer and from the bf16 base with the LoRA. Denoising took 1.67 to 1.72 s per window-step against 2.05 to 2.11 s for INT8, with all 48 blocks resident (34 to 36 for INT8) and a peak of 10.4 GB of VRAM (12.5 to 12.9 GB). The LTX part of the 20 s clip took 165 s against 187 to 191 s. Inside the restored regions the NVFP4 output is 33.8 dB PSNR (mean, lowest frame 29.1 dB) from the INT8 output. The user judged the NVFP4 output acceptable by eye, and could not tell the output of the files converted from INT8 from that of the files converted from the bf16 base. On Linux it ran in the measurement of 2026-12-03 (next item).
- **Linux** (RTX 5080, 2026-12-03, compiled conv decoder): a 1080p 59.94 fps video of 6242 frames (56 windows at 512 px) ran with `--ltx-fast` under the same conditions before and after the change. With the compile cache in place, decoding went from 0.99 s to 0.74 s per window, the compose stage from 66.4 s to 53.4 s and the LTX part from 177.6 s to 163.0 s. The first run without the cache adds the compile's 13.5 s or so to the compose stage, and its LTX part took 176.2 s. Peak VRAM stayed at 10.4 GB (it is reached in denoising), and the compose stage's own peak fell by 0.9 GB. Each side's output was bit-identical from run to run; between them the difference is 53.7 dB Y PSNR over whole frames (50.2 dB for the lowest frame), which the user judged by eye to be no problem.
- **Works with the diffusion VAE too**: the output of kukkiri's transformer also decodes with LTX-2.5's diffusion VAE. On the same clip the result is 45 dB PSNR from the conv decoder's, in the same time (measured before the conv decoder was compiled). Replacing `vae.safetensors` and `vae-decoder-full.safetensors` in the model folder with the diffusion VAE's files selects that path. Which looks better has not been compared.
- Tests: `tests/test_ltx_position_fps_modi.py`, `test_ltx_conv_vae_modi.py`, `test_convert_kukkiri_ltx_modi.py`, `test_settings_tag_modi.py`.

## Known limits

- **Not in a frozen build.** Only a development install reads plaintext model files.
- **The NVFP4 file is rounded to nearest, without calibration.** How upstream makes its NVFP4 files is not public, so the quality of `--ltx-fast` here says nothing about upstream's.
- **The conv decoder has no tiling.** It does not split a window in space, only in time. Before a decode it reads the free GPU memory: if the estimate for the whole window fits (85 B per pixel of one output frame), it decodes in one pass, and if not, layer by layer, 16 frames at a time. When the estimate for 16 frames does not fit either, it goes down to 8, 4 and 2 frames. When the GPU refuses the memory, it goes down the same steps and tries again. If 2 frames at a time are still too much, the job stops with an out of memory error.
  - The pixels match the one pass up to rounding. For a 1280x736 window (bf16) they were 58 to 59 dB and at most 2 of 255 from the uncompiled one pass; the compiled and the uncompiled one pass are 54.8 dB and at most 3 apart.
  - Peak memory (without the 0.8 GiB of weights) and time of the decode of a window of 121 frames (RTX 5080):

    | Canvas | One pass | 16 frames at a time | 8 frames at a time | 2 frames at a time |
    | --- | ---: | ---: | ---: | ---: |
    | 1280x736 | 8.6 GiB, 2.5 s | 3.0 GiB, 3.1 s | 2.5 GiB, 3.3 s | 2.0 GiB, 4.4 s |
    | 1920x1088 | does not fit a 16 GB GPU | 6.7 GiB, 7.0 s | 5.5 GiB, 7.4 s | 4.5 GiB, 10.2 s |

  - After a refusal, windows of the same size are decoded in chunks from the start until more memory is free than at that time.
  - Checked on Linux (RTX 5080). On a 16 GB GPU the 768 px canvas and the 1280x736 canvas had room for the one pass, and every window of the 1920x1088 canvas was decoded 16 frames at a time. On the 1280x736 canvas, when another process took 2.9 GiB of VRAM as the compose pass started, the one pass of the first window was refused, and the job went on at 16 frames at a time from that window and finished (13 windows, 3.2 s a window). GPUs smaller than 16 GB have not been checked.
  - On Windows (RTX 5080, 2026-12-31) the 768 px canvas and the 1280x736 canvas had room for the one pass of the encode and the decode as well, and every window of the 1920x1088 canvas was encoded and decoded 16 frames at a time. On the 1280x736 canvas, when another process took 2.9 GiB of VRAM as the compose pass started, the one pass was not refused and the time did not change (7 windows, 2.8 s a window). The whole card's free memory that jasna read before the decodes was 13.1 to 13.6 GiB, the same as in a run without the other process (run alone, that process raises the whole card's use by 2.9 GiB).
- **The encode of a window follows the free VRAM as well** (`jasna/models/ltx_vae/window_encode_modi.py`). Before an encode it reads the free GPU memory: if the estimate for the whole window fits (640 MiB plus 63 B per pixel of one input frame), it encodes in one pass, and if not, 16 frames at a time (the encoder looks only at earlier frames, so every layer carries the last 2 frames of the chunk before). When the GPU refuses the memory, it tries again with 16 and then 8 frames. This applies to every LTX job, but the estimates for a window of the 512 px and the 768 px canvas are 2.5 GiB and 4.8 GiB, so those are split only when less than that is free.
  - Peak memory (without the weights) and time of the encode of a window of 121 frames: at 1280x736, 6.4 GiB and 1.8 s in one pass, 2.3 GiB and 2.5 s at 16 frames at a time; at 1920x1088, 5.1 GiB and 5.5 s at 16 frames at a time (RTX 5080).
  - For a 1280x736 window, the latents of the encode at 16 frames at a time and of the compiled one pass differed by 0.005 on average (the latent's root mean square is 0.97). That difference comes from compiling: against the uncompiled one pass, the compiled one pass differed by 0.005 on average and the encode at 16 frames at a time by 0.0003.
  - The encoder of GPUs that run it in fp32, and devices other than CUDA, work as before.
- **The window is longer than in training.** kukkiri trains on 97-frame clips, jasna runs 121-frame windows. Stills showed no defects; the effect over time has not been examined.
- **A second quantization error.** The published weights are INT8 already, so the converted ones carry the rounding of both. [Converting from the bf16 base](#5-converting-from-the-bf16-base) avoids it.

## License and distribution

- `kiyo-ltx-v1`, `kiyo-ltx-v1.1`, `kiyo-ltx-v1.2` and the shared transformer are derivatives of LTX-2.x under the LTX-2.x Community License (the publisher's notices: [ltx-v1](https://huggingface.co/treehog/kukkiri/blob/main/ltx-v1/NOTICE.md), [ltx-v1.1](https://huggingface.co/treehog/kukkiri/blob/main/ltx-v1.1/NOTICE.md), [ltx-v1.2](https://huggingface.co/treehog/kukkiri/blob/main/ltx-v1.2/NOTICE.md), [shared/ltx-2.5-22b-distilled](https://huggingface.co/treehog/kukkiri/blob/main/shared/ltx-2.5-22b-distilled/NOTICE.md)). So are the converted files.
- Neither the weights nor the converted files are part of jasna's repository or distributions.
- The converter records the source file name and the license in the output's metadata.

# Using kukkiri's LTX weights (`+modi`)

[kukkiri](https://github.com/treehog2/kukkiri) publishes `kiyo-ltx-v1`, LTX-2.5 weights
fine-tuned to restore mosaics, as plaintext safetensors. This fork cannot read the official
release's LTX weights (they are encrypted), but jasna's LTX inference path is public code, so
these weights run under `--restoration-model-name ltx` once they are converted to jasna's file
layout. This page is the walkthrough.

The weights are not part of jasna. They are a derivative of LTX-2.x under the LTX-2.x Community
License; get them from their publisher ([License and distribution](#license-and-distribution)).

Everything here was run on Linux x86-64 (RTX 5080, 16 GB) and Windows (RTX 5060 Ti, 16 GB).

## Requirements

| | |
| --- | --- |
| GPU | An NVIDIA GPU that runs jasna's INT8 LTX path. Checked with 16 GB. Fast mode (section 4) needs an RTX 50 series GPU. |
| Disk | 14.8 GB for the download and 13.4 GB for the converted transformer. The VAE is a hard link and costs nothing. The fast-mode file is another 7.7 GB; converting from the bf16 base (section 5) downloads another 43.3 GB. |
| jasna | A development install of this fork ([Linux](building_linux.md), [Windows](building_windows.md)). A built distribution (frozen build) cannot use these weights ([Known limits](#known-limits)). |

## 1. Download the weights

They are in `ltx-v1/` of <https://huggingface.co/treehog/kukkiri>, with no sign-in.

```bash
mkdir -p ~/kukkiri-ltx-v1 && cd ~/kukkiri-ltx-v1
for n in transformer vae prompt; do
  curl -L -O https://huggingface.co/treehog/kukkiri/resolve/main/ltx-v1/kiyo-ltx-v1-$n.safetensors
done
sha256sum kiyo-ltx-v1-*.safetensors
```

On Windows (PowerShell), as below. The Windows examples from here on keep the weights in
`D:\kukkiri-ltx-v1`.

```powershell
New-Item -ItemType Directory -Force D:\kukkiri-ltx-v1; cd D:\kukkiri-ltx-v1
foreach ($n in "transformer", "vae", "prompt") {
    curl.exe -L -O "https://huggingface.co/treehog/kukkiri/resolve/main/ltx-v1/kiyo-ltx-v1-$n.safetensors"
}
Get-FileHash kiyo-ltx-v1-*.safetensors -Algorithm SHA256
```

Write `curl.exe`, not `curl` (in Windows PowerShell 5.1 `curl` is an alias of another command).
`Get-FileHash` prints the SHA-256 in upper case.

| File | Size (bytes) | SHA-256 |
| --- | --- | --- |
| `kiyo-ltx-v1-transformer.safetensors` | 13,364,075,432 | `9712079e1b0ee20a9a47efbd0278cc4fb0eb7b88f9571e9d4d9fdfec70ccc94e` |
| `kiyo-ltx-v1-vae.safetensors` | 1,452,269,922 | `685b06ee3d9b2039647698fc4ea33175112462fc374e2777312c907897dfce8d` |
| `kiyo-ltx-v1-prompt.safetensors` | 8,388,704 | `46f8652e075d12b501f6a21bda80e373dd956aa0f1ce897ca0c82ff7b21af511` |

`kiyo-ltx-v1-lora.safetensors` in the same folder is needed only for
[converting from the bf16 base](#5-converting-from-the-bf16-base).

## 2. Convert

Run from the jasna checkout with jasna's venv.

```bash
.venv/bin/python scripts/ltx_lora_training/convert_kukkiri_ltx.py ~/kukkiri-ltx-v1 model_weights/ltx-kukkiri
```

Windows:

```powershell
.venv\Scripts\python scripts\ltx_lora_training\convert_kukkiri_ltx.py D:\kukkiri-ltx-v1 model_weights\ltx-kukkiri
```

The output folder gets three files, named like jasna's 2-step model (`--restoration-model-name ltx`).

| File | Contents |
| --- | --- |
| `ltx-restore-alpha2-distill2-int8.safetensors` | The converted transformer, with kukkiri's prompt embedding as `prompt_context` and the sampler settings as metadata |
| `vae.safetensors` | kukkiri's VAE: a hard link, or a copy where linking fails (on Windows, a copy of 1.5 GB when the weights and the output folder are on different drives) |
| `vae-decoder-full.safetensors` | An empty file. This VAE takes no tuned decoder, but the model folder needs the name |

The script ends by printing the largest relative error the conversion adds to a layer's output.
About 0.014 is normal (0.0142 on Linux, 0.0144 on Windows). It takes 15 seconds on an RTX 5080 and 40 seconds on an RTX 5060 Ti.

### Using a folder converted with `0.12.4+modi`

Upstream renamed the transformer file of the 2-step model from `alpha1` to `alpha2` in v0.13.0.
A folder converted with `0.12.4+modi` or older holds `ltx-restore-alpha1-distill2-*.safetensors`, which `0.13.0+modi` does not find as it is.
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

- **Keep the names and pass `--ltx-previous-models`.** The option looks for the 2-step and 4-step models under their `alpha1` file names (in the GUI, the switch of the same name in the LTX settings). Prefer this when a `0.12.4+modi` checkout uses the same folder.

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
(not together with `--ltx-auto-split`; see [changes_vs_upstream.md §3.4](changes_vs_upstream.md#34-secondary-restorers-that-redraw-ltx-windows-swiftvr-inline--swiftvr-distill--relayvsr), with measurements).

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
.venv/bin/python scripts/ltx_lora_training/convert_kukkiri_ltx.py ~/kukkiri-ltx-v1 model_weights/ltx-restore
```

Windows:

```powershell
.venv\Scripts\python scripts\ltx_lora_training\convert_kukkiri_ltx.py D:\kukkiri-ltx-v1 model_weights\ltx-restore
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
.venv/bin/python scripts/ltx_lora_training/convert_kukkiri_ltx.py ~/kukkiri-ltx-v1 model_weights/ltx-kukkiri --quant nvfp4
.venv/bin/python -m jasna --input in.mp4 --output out.mp4 \
    --restoration-model-name ltx --restoration-model-path model_weights/ltx-kukkiri --ltx-fast
```

Windows:

```powershell
.venv\Scripts\python scripts\ltx_lora_training\convert_kukkiri_ltx.py D:\kukkiri-ltx-v1 model_weights\ltx-kukkiri --quant nvfp4
.venv\Scripts\python -m jasna --input in.mp4 --output out.mp4 `
    --restoration-model-name ltx --restoration-model-path model_weights\ltx-kukkiri --ltx-fast
```

The error the script prints is about 0.10 here (0.1022): four bits round much more coarsely than
eight. Ten linears per block become NVFP4 (the attention projections and the feed-forward); the
gate projections are stored in bf16, as in upstream's NVFP4 files. The quantizer is the one the
runtime applies to activations (one scale per 16 inputs of a row, round to nearest); it is not
calibrated on data.

The first NVFP4 run on a GPU starts with jasna's speed test for that GPU and model (42 s on an
RTX 5060 Ti); later runs do not.

## 5. Converting from the bf16 base

kukkiri's transformer is LTX-2.5's distilled transformer with kukkiri's restore LoRA fused in,
rounded to INT8. Converting from those two files instead rounds the weights once, not twice.

| File | Size | From |
| --- | --- | --- |
| `ltx-2.5-22b-distilled-transformer-bf16.safetensors` | 42,018,190,584 bytes | <https://huggingface.co/Lightricks/LTX-2.5>, folder `diffusion_models/`. Needs a Hugging Face login that has accepted the license. Take the `distilled` file, not `dev` (same size). SHA-256 `31eb3cad89b9e54e99dd3baf286f70825ac4f6c660a70d9184d895be76d7bff4` |
| `kiyo-ltx-v1-lora.safetensors` | 1,308,756,832 bytes | kukkiri's `ltx-v1/` folder, next to the other files. SHA-256 `806ea78fcfdd09db0623f5f8f009606be472cb383c51359aa7d732308c3b10ce` |

Put the LoRA in the folder with kukkiri's other files and pass the base with `--base`. The VAE
and the prompt file are still read from that folder; kukkiri's transformer is not needed.

```bash
.venv/bin/python scripts/ltx_lora_training/convert_kukkiri_ltx.py ~/kukkiri-ltx-v1 model_weights/ltx-kukkiri \
    --base ~/ltx-2.5-22b-distilled-transformer-bf16.safetensors --quant nvfp4
```

Windows:

```powershell
.venv\Scripts\python scripts\ltx_lora_training\convert_kukkiri_ltx.py D:\kukkiri-ltx-v1 model_weights\ltx-kukkiri `
    --base D:\ltx-2.5-22b-distilled-transformer-bf16.safetensors --quant nvfp4
```

Run it once per `--quant`. The script reads only the video branch of the base (its audio branch
and connectors are skipped) and fuses the LoRA's 480 modules at the strength its metadata gives
(1.0). When kukkiri's transformer is in the folder too, it also compares the two:

```text
  fused LoRA modules: 480, scale 1
  against kukkiri's published transformer: linears differ by at most 0.0332 (its INT8 rounding), 786 of 786 other tensors identical
```

A difference of that size is the rounding of kukkiri's INT8; a wrong base (the `dev` file) gives
a larger one and tensors that are not identical.

What it buys is small. For INT8 the error per layer is 0.0145 either way (it is measured against
the weights the script quantizes); the outputs of the two INT8 files differ by 40.6 dB PSNR on a
20 s clip. For NVFP4 the 4-bit rounding (0.10) dwarfs the INT8 rounding it avoids (0.01 to 0.03).
The output's settings tag names the source either way, for example
`"weights_source":"LTX-2.5 ltx-2.5-22b-distilled-transformer-bf16.safetensors + kukkiri kiyo-ltx-v1-lora.safetensors (bf16 + LoRA -> NVFP4)"`.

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

The three runtime changes leave the behaviour with upstream's model files as it was.

- **`position_fps`** (`jasna/ltx/sampler.py`, `jasna/ltx/transformer.py`): when the model file's metadata has `position_fps`, the temporal positions use that frame rate; without it they use upstream's 24. The key is this fork's own.
- **Settings tag** (`jasna/settings_tag.py`, `jasna/ltx/model_files.py`): the converted file sits under the file name of upstream's 2-step model, so the `weights` key of the settings tag in the output cannot tell it from upstream's weights. The converter writes where the file came from as the `converted_from` metadata; when the runtime finds it, the tag carries it as `weights_source` in place of `weights_release` (the name of upstream's release). Example: `"weights_source":"kukkiri kiyo-ltx-v1-transformer.safetensors (plain int8 -> ConvRot int8)"`.
- **Conv VAE** (`jasna/models/ltx_vae/conv_video_decoder.py`, `loader.py`): for a `CausalVideoAutoencoder` config the existing encoder is used, and the decoder is a convolutional one ported from ltx-core. It decodes a whole window in one pass. On GPUs that run it in bf16 (SM 8.0 and later) it is compiled with `torch.compile` for fixed shapes, as the encoder is. The first decode pays for the compile (a little over ten seconds on an RTX 5080); the result stays in torch's compile cache, so in later runs the first decode takes 2 to 3 s. GPUs that run it in fp32 (before SM 8.0) do not compile it.

## Status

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
- **The conv decoder does not split a window.** It has neither the tiling nor the retry after an out-of-memory error that the diffusion decoder has. A 16 GB GPU had room for the 768 px canvas; smaller GPUs have not been checked.
- **The window is longer than in training.** kukkiri trains on 97-frame clips, jasna runs 121-frame windows. Stills showed no defects; the effect over time has not been examined.
- **A second quantization error.** The published weights are INT8 already, so the converted ones carry the rounding of both. [Converting from the bf16 base](#5-converting-from-the-bf16-base) avoids it.

## License and distribution

- `kiyo-ltx-v1` is a derivative of LTX-2.x under the [LTX-2.x Community License](https://huggingface.co/treehog/kukkiri/blob/main/ltx-v1/NOTICE.md). So are the converted files.
- Neither the weights nor the converted files are part of jasna's repository or distributions.
- The converter records the source file name and the license in the output's metadata.

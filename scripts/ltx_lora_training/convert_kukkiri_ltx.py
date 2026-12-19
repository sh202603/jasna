# SPDX-FileCopyrightText: sh202603 and contributors
# SPDX-License-Identifier: AGPL-3.0-only

"""Convert kukkiri's kiyo-ltx files into a model folder jasna's LTX restoration loads (+modi).

kukkiri (https://github.com/treehog2/kukkiri) publishes LTX-2.5 22B video-only transformers
fine-tuned to restore mosaics (https://huggingface.co/treehog/kukkiri). ``--kiyo`` picks the one
to convert:

  v1     (default) folder ``ltx-v1``: one transformer with the restore LoRA already fused in
  v1.1   folder ``ltx-v1.1``: the restore LoRA alone. kukkiri fuses it at load into the unchanged
         LTX-2.5 distilled transformer it publishes once for all later versions
         (``shared/ltx-2.5-22b-distilled``); this script fuses it the same way, ``W + B @ A``.
         The VAE and the prompt embedding are those of ``ltx-v1``.
  v1.2   folder ``ltx-v1.2``: another restore LoRA, published and fused like v1.1's

The tensors are those of jasna's LTX model files, in another INT8 layout: plain per-row int8
(``<name>.weight`` + ``<name>.weight_scale``). The script quantizes them into a layout jasna runs:

  --quant int8   (default) ConvRot W8A8, what jasna's INT8 path runs: ``<name>.qdata`` +
                 ``<name>.scales``, the weight rotated along its inputs by a block regular
                 Hadamard matrix (``convert_ltx_to_jasna.quantize_convrot``)
  --quant nvfp4  NVFP4 W4A4 for ``--ltx-fast`` (RTX 50 series): ``<name>.weight`` packed E2M1 +
                 ``<name>.weight_scale`` + ``<name>.weight_scale_2``
                 (``convert_ltx_to_jasna.quantize_nvfp4``); the gate projections become bf16

The weights come from one of two sources:

  default        kukkiri's published INT8 transformer, dequantized (v1.1 and v1.2: the shared INT8
                 transformer, dequantized, with the LoRA fused in). The result carries the
                 rounding of both quantizations.
  --base FILE    what that transformer was made from: LTX-2.5's
                 ``ltx-2.5-22b-distilled-transformer-bf16.safetensors`` (42 GB, from
                 https://huggingface.co/Lightricks/LTX-2.5) with kukkiri's restore LoRA
                 (``kiyo-ltx-v1-lora.safetensors`` / ``kiyo-ltx-v1.1-lora.safetensors`` in the
                 source folder) fused in. Rounded once. When kukkiri's INT8 transformer is in
                 the source folder too, the script checks the fused weights against it.

``--lora-strength`` (default 1.0) is how strongly the restore LoRA is added, kukkiri's
``--ltx-strength``. v1's transformer has it fused in at 1.0, so another value adds the difference
from ``kiyo-ltx-v1-lora.safetensors``.

Written into the output folder, under the file names of jasna's 2-step model
(``--restoration-model-name ltx``; the two precisions have different transformer names, so both
can sit in one folder, but each kiyo version needs its own folder):

  transformer   the quantized transformer, with kukkiri's prompt embedding as ``prompt_context``
                and its sampler settings (sigmas, no STG, positions at 30 fps) as metadata
  VAE           kukkiri's VAE (LTX-2.5's conv VAE), hard-linked or copied
  decoder       an empty file: the conv VAE takes no fine-tuned decoder, the bundle needs the name

The converted files are derivatives of LTX-2.x under the LTX-2.x Community License, like their
sources; they are not part of jasna and must not be redistributed with it.

Run with jasna's venv from the jasna checkout (the guide is docs/en/ltx_kukkiri.md):

  .venv/bin/python scripts/ltx_lora_training/convert_kukkiri_ltx.py <folder with kiyo-ltx-v1-*.safetensors> <output folder>
  .venv/bin/python scripts/ltx_lora_training/convert_kukkiri_ltx.py --kiyo v1.2 <folder with the v1.2 files> <output folder>
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

sys.path.insert(0, str(Path(__file__).resolve().parent))
from convert_ltx_to_jasna import (  # noqa: E402
    DROP_SUBSTRINGS,
    NVFP4_NAMES,
    dequantize_nvfp4,
    nvfp4_scale_shape,
    quantize_convrot,
    quantize_nvfp4,
)
from st_writer import StreamingSafetensorsWriter  # noqa: E402

from jasna.ltx import transformer as T  # noqa: E402
from jasna.ltx.model_files import CONVERTED_FROM_KEY, bundle_names  # noqa: E402

SOURCE_PREFIX = "model.diffusion_model."
SOURCE_FILES = {name: f"kiyo-ltx-v1-{name}.safetensors" for name in ("transformer", "vae", "prompt")}
LORA_FILE = "kiyo-ltx-v1-lora.safetensors"
SHARED_TRANSFORMER = "ltx-2.5-22b-distilled-transformer-int8.safetensors"  # kukkiri's shared/ltx-2.5-22b-distilled/
KIYO_VERSIONS = {
    # transformer: kukkiri's INT8 file; fused: whether the restore LoRA is already in it
    "v1": {"transformer": SOURCE_FILES["transformer"], "lora": LORA_FILE, "fused": True},
    "v1.1": {"transformer": SHARED_TRANSFORMER, "lora": "kiyo-ltx-v1.1-lora.safetensors", "fused": False},
    "v1.2": {"transformer": SHARED_TRANSFORMER, "lora": "kiyo-ltx-v1.2-lora.safetensors", "fused": False},
}
MODEL_SLOT = "distilled2"  # --restoration-model-name ltx
SIGMAS = [1.0, 0.725, 0.0]  # kukkiri/ltx.py: 2 Euler steps, no CFG, no STG
POSITION_FPS = 30.0  # kukkiri/ltx.py FPS; read by jasna.ltx.sampler.position_fps
PROBE_ROWS = 64
QUANT_LABELS = {"int8": "ConvRot int8", "nvfp4": "NVFP4"}


def target_name(source: str) -> str:
    """kukkiri's tensor name -> jasna's (``transformer_blocks.N`` -> ``blocks.N``, prefix dropped)."""
    name = source.removeprefix(SOURCE_PREFIX)
    if name.startswith("transformer_blocks."):
        name = "blocks." + name.removeprefix("transformer_blocks.")
    return name


def _linear_name(source: str) -> str | None:
    """``attn1.to_q`` for the weight of a block's linear, else None."""
    name = target_name(source)
    if not (name.startswith("blocks.") and name.endswith(".weight")):
        return None
    return name.removesuffix(".weight").split(".", 2)[-1]


def tensor_plan(
    source_shapes: dict[str, tuple[int, ...]], quant: str = "int8", quantized: set[str] | None = None
) -> list[tuple[str, str, torch.dtype, tuple[int, ...]]]:
    """(target name, source name, dtype, shape) of every output tensor, in file order. A weight
    in ``quantized`` (default: every weight with a ``.weight_scale`` beside it) becomes ``.qdata``
    + ``.scales`` (``int8``), or ``.weight`` + ``.weight_scale`` + ``.weight_scale_2`` (``nvfp4``;
    a linear outside ``NVFP4_NAMES`` becomes a bf16 ``.weight``); the rest is stored in bf16."""
    if quantized is None:
        quantized = {name.removesuffix("_scale") for name in source_shapes if name.endswith(".weight_scale")}
    out = []
    for source, shape in source_shapes.items():
        name = target_name(source)
        if source.endswith(".weight_scale"):
            continue  # consumed with its weight
        if source in quantized and quant == "int8":
            stem = name.removesuffix(".weight")
            out.append((stem + ".qdata", source, torch.int8, shape))
            out.append((stem + ".scales", source + "_scale", torch.float32, shape[:1]))
        elif source in quantized and _linear_name(source) in NVFP4_NAMES:
            out.append((name, source, torch.uint8, (shape[0], shape[1] // 2)))
            out.append((name + "_scale", source + "_scale", torch.float8_e4m3fn, nvfp4_scale_shape(shape)))
            out.append((name + "_scale_2", source + "_scale", torch.float32, ()))
        else:
            out.append((name, source, torch.bfloat16, shape))
    return out


def dequantize(weight: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Plain int8 rows and their per-row scales -> the fp32 weight."""
    return weight.float() * scale.float()[:, None]


def _output_error(weight: torch.Tensor, converted: torch.Tensor, rotated: bool, generator: torch.Generator) -> float:
    """Relative error of a converted layer's output against the source layer's, on random inputs;
    ``converted`` is the fp32 weight the converted layer decodes to (``rotated``: it reads
    ConvRot-rotated inputs)."""
    probe = torch.randn(PROBE_ROWS, weight.shape[1], device=weight.device, generator=generator)
    expected = probe @ weight.t()
    actual = (T.rotate(probe) if rotated else probe) @ converted.t()
    return float((actual - expected).norm() / expected.norm())


def requantization_error(
    weight: torch.Tensor, qdata: torch.Tensor, scales: torch.Tensor, generator: torch.Generator
) -> float:
    """Relative error of the ConvRot layer's output against the source layer's, on random inputs."""
    return _output_error(weight, dequantize(qdata.to(weight.device), scales.to(weight.device)), True, generator)


class Lora:
    """kukkiri's restore LoRA: ``delta`` is the update of one linear, ``scale * B @ A`` in fp32.
    kiyo-ltx-v1's file states alpha, rank and strength (128 / 128 / 1.0); kiyo-ltx-v1.1's and v1.2's have no
    metadata, and kukkiri adds its ``B @ A`` as it is, so the scale is 1 without them.
    ``strength`` multiplies it (kukkiri's ``--ltx-strength``)."""

    def __init__(self, path: Path, strength: float = 1.0) -> None:
        self.name = path.name
        self.file = safe_open(str(path), framework="pt")
        metadata = self.file.metadata() or {}
        self.scale = 1.0
        if "alpha" in metadata and "rank" in metadata:
            self.scale = float(metadata["alpha"]) / float(metadata["rank"])
        self.scale *= float(metadata.get("strength", 1.0)) * strength
        self.keys = set(self.file.keys())
        self.modules = sum(key.endswith(".lora_A.weight") for key in self.keys)
        self.fused = 0

    def delta(self, name: str, device: torch.device) -> torch.Tensor | None:
        """The update of the source weight ``name``, or None for a weight the LoRA does not cover."""
        stem = name.removeprefix("model.").removesuffix(".weight")
        down, up = f"{stem}.lora_A.weight", f"{stem}.lora_B.weight"
        if down not in self.keys:
            return None
        self.fused += 1
        return self.scale * (self.file.get_tensor(up).to(device).float() @ self.file.get_tensor(down).to(device).float())

    def check_all_fused(self) -> None:
        if self.fused != self.modules:
            raise SystemExit(f"fused {self.fused} of the LoRA's {self.modules} modules: it does not fit this base")


class Int8Source:
    """A transformer kukkiri publishes: plain per-row int8 linears, the rest bf16 / fp32. With
    ``lora`` (kiyo-ltx-v1.1 and v1.2: the shared LTX-2.5 transformer and the restore LoRA) the update is
    added to the dequantized weight, which is how kukkiri fuses the pair at load. ``strength`` is
    how much of the LoRA to add: for kiyo-ltx-v1, whose transformer already holds it once, the
    difference to the wanted strength."""

    def __init__(self, path: Path, lora: Path | None = None, strength: float = 1.0) -> None:
        self.file = safe_open(str(path), framework="pt")
        self.shapes = {name: tuple(self.file.get_slice(name).get_shape()) for name in self.file.offset_keys()}
        self.quantized = {name.removesuffix("_scale") for name in self.shapes if name.endswith(".weight_scale")}
        self.lora = Lora(lora, strength) if lora is not None else None
        self.label = "plain int8 + LoRA" if self.lora else "plain int8"
        self.origin = f"kukkiri {path.name}" + (f" + {self.lora.name}" if self.lora else "")

    def weight(self, name: str, device: torch.device) -> torch.Tensor:
        """The fp32 weight of a linear in ``quantized``, with the LoRA's update when it has one."""
        weight = dequantize(self.file.get_tensor(name).to(device), self.file.get_tensor(name + "_scale").to(device))
        delta = self.lora.delta(name, device) if self.lora else None
        return weight if delta is None else weight + delta

    def tensor(self, name: str) -> torch.Tensor:
        return self.file.get_tensor(name)


class BaseLoraSource:
    """What kukkiri's transformer was made from: LTX-2.5's distilled bf16 transformer (the whole
    audio-video checkpoint; only its video branch is read) with kukkiri's restore LoRA fused into
    the linears it covers, ``W + strength * alpha / rank * B @ A`` in fp32."""

    label = "bf16 + LoRA"

    def __init__(self, base: Path, lora: Path, strength: float = 1.0) -> None:
        self.file = safe_open(str(base), framework="pt")
        self.lora = Lora(lora, strength)
        self.shapes = {
            name: tuple(self.file.get_slice(name).get_shape())
            for name in self.file.offset_keys()
            if name.startswith(SOURCE_PREFIX) and not any(part in name for part in DROP_SUBSTRINGS)
        }
        self.quantized = {name for name in self.shapes if _linear_name(name) in T.LINEAR_NAMES}
        self.origin = f"LTX-2.5 {base.name} + kukkiri {lora.name}"

    def weight(self, name: str, device: torch.device) -> torch.Tensor:
        """The fp32 weight of a linear in ``quantized``, with the LoRA's update when it has one."""
        weight = self.file.get_tensor(name).to(device=device, dtype=torch.float32)
        delta = self.lora.delta(name, device)
        return weight if delta is None else weight + delta

    def tensor(self, name: str) -> torch.Tensor:
        return self.file.get_tensor(name)


def convert_transformer(
    source: Path | Int8Source | BaseLoraSource,
    prompt: Path,
    target: Path,
    device: torch.device,
    quant: str = "int8",
    reference: Int8Source | None = None,
) -> float:
    """Writes ``target``; returns the worst relative output error quantizing a layer adds (for the
    published INT8 source, its second quantization). ``reference`` is kukkiri's INT8 transformer
    (v1.1 and v1.2: with the LoRA fused in) beside a bf16 + LoRA source: the fused weights are compared
    with it."""
    if isinstance(source, Path):
        source = Int8Source(source)
    with safe_open(str(prompt), framework="pt") as file:
        context = file.get_tensor("video_encoding").to(torch.bfloat16)
    if reference is not None:
        published = {name for name in reference.shapes if not name.endswith(".weight_scale")}
        if published != set(source.shapes):
            raise SystemExit("the base's video tensors are not those of kukkiri's transformer")
    worst, worst_reference, same, compared = 0.0, 0.0, 0, 0
    generator = torch.Generator(device=device).manual_seed(0)
    entries = tensor_plan(source.shapes, quant, source.quantized)
    writer = StreamingSafetensorsWriter(
        target,
        [(name, dtype, shape) for name, _source, dtype, shape in entries]
        + [("prompt_context", torch.bfloat16, tuple(context.shape))],
        metadata={
            "sigmas": json.dumps(SIGMAS),
            "stg_scale": "0.0",
            "position_fps": json.dumps(POSITION_FPS),
            CONVERTED_FROM_KEY: f"{source.origin} ({source.label} -> {QUANT_LABELS[quant]})",
            "license": "LTX-2.x Community License (a derivative of LTX-2.x; see the source file's metadata)",
        },
    )
    try:
        pending: list[torch.Tensor] = []  # the scales that follow the weight just written
        for index, (name, source_name, dtype, _shape) in enumerate(entries):
            if pending:
                writer.add(name, pending.pop(0))
            elif source_name in source.quantized:
                weight = source.weight(source_name, device)
                if reference is not None:
                    theirs = reference.weight(source_name, device)
                    worst_reference = max(worst_reference, float((weight - theirs).norm() / theirs.norm()))
                if dtype == torch.int8:
                    qdata, scales = quantize_convrot(weight, device)
                    worst = max(worst, requantization_error(weight, qdata, scales, generator))
                    writer.add(name, qdata)
                    pending = [scales]
                elif dtype == torch.uint8:
                    packed, block_scales, tensor_scale = quantize_nvfp4(weight, device)
                    decoded = dequantize_nvfp4(packed.to(device), block_scales.to(device), tensor_scale.to(device))
                    worst = max(worst, _output_error(weight, decoded, False, generator))
                    writer.add(name, packed)
                    pending = [block_scales, tensor_scale]
                else:  # a linear the NVFP4 layout keeps in bf16
                    writer.add(name, weight.to(torch.bfloat16))
            else:
                tensor = source.tensor(source_name).to(torch.bfloat16)
                if reference is not None:
                    compared += 1
                    same += int(torch.equal(tensor, reference.tensor(source_name).to(torch.bfloat16)))
                writer.add(name, tensor)
            if index % 200 == 0:
                print(f"  {index}/{len(entries)} tensors", flush=True)
        writer.add("prompt_context", context)
    except BaseException:
        writer.out.close()
        writer.tmp.unlink(missing_ok=True)
        raise
    writer.close()
    lora = getattr(source, "lora", None)
    if lora is not None:
        lora.check_all_fused()
        print(f"  fused LoRA modules: {lora.fused}, scale {lora.scale:g}")
    if reference is not None:
        print(
            f"  against {reference.origin}: linears differ by at most {worst_reference:.4f} "
            f"(its INT8 rounding), {same} of {compared} other tensors identical"
        )
    return worst


def link(source: Path, target: Path) -> None:
    if target.exists() and os.path.samefile(source, target):
        return
    target.unlink(missing_ok=True)
    try:
        os.link(source, target)
    except OSError:
        shutil.copyfile(source, target)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source", type=Path,
                        help="folder with kukkiri's files: kiyo-ltx-v1-*.safetensors, and for --kiyo v1.1 "
                             f"and v1.2 also {SHARED_TRANSFORMER} and the version's LoRA, e.g. "
                             f"{KIYO_VERSIONS['v1.2']['lora']}")
    parser.add_argument("output", type=Path, help="model folder to write, for --restoration-model-path")
    parser.add_argument("--quant", choices=tuple(QUANT_LABELS), default="int8",
                        help="int8: ConvRot W8A8 (default); nvfp4: NVFP4 W4A4, the file --ltx-fast reads")
    parser.add_argument("--kiyo", choices=tuple(KIYO_VERSIONS), default="v1",
                        help="kukkiri's model to convert: v1 (default; its transformer has the restore LoRA "
                             "fused in), v1.1 or v1.2 (the LoRA alone, fused here into the shared LTX-2.5 transformer)")
    parser.add_argument("--base", type=Path, default=None,
                        help="LTX-2.5's ltx-2.5-22b-distilled-transformer-bf16.safetensors: quantize it with "
                             "kukkiri's LoRA (the model's kiyo-ltx-*-lora.safetensors in the source folder) "
                             "fused in, instead of kukkiri's INT8 transformer, so the weights are rounded once")
    parser.add_argument("--lora-strength", type=float, default=1.0,
                        help="how strongly the restore LoRA applies (default 1.0; kukkiri's --ltx-strength, "
                             "which recommends 0.7 to 1.2). --kiyo v1 needs kiyo-ltx-v1-lora.safetensors "
                             "for any other value than 1")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    kiyo = KIYO_VERSIONS[args.kiyo]
    sources = {name: args.source / file for name, file in SOURCE_FILES.items()}
    sources["transformer"] = args.source / kiyo["transformer"]
    lora = args.source / kiyo["lora"]
    # What kukkiri's INT8 transformer still needs fused in: v1's holds the LoRA once already.
    missing_strength = args.lora_strength - (1.0 if kiyo["fused"] else 0.0)
    published_lora = lora if missing_strength else None
    needed = [sources["vae"], sources["prompt"]]
    needed += [args.base, lora] if args.base else [sources["transformer"]] + ([lora] if published_lora else [])
    missing = [str(path) for path in needed if not path.is_file()]
    if missing:
        raise SystemExit(f"missing: {', '.join(missing)}")
    args.output.mkdir(parents=True, exist_ok=True)
    # The conv VAE is the full encoder and decoder; name the files for those.
    transformer_name, vae_name, decoder_name = bundle_names(
        MODEL_SLOT, fast=args.quant == "nvfp4", encoder="full", decoder="full"
    )

    reference = None
    if args.base:
        source: Int8Source | BaseLoraSource = BaseLoraSource(args.base, lora, args.lora_strength)
        if sources["transformer"].is_file():
            reference = Int8Source(sources["transformer"], published_lora, missing_strength)
    else:
        source = Int8Source(sources["transformer"], published_lora, missing_strength)
    if args.lora_strength != 1.0:
        source.origin += f", LoRA strength {args.lora_strength:g}"
    print(f"transformer: kiyo-ltx-{args.kiyo}, {source.label} -> {QUANT_LABELS[args.quant]}")
    worst = convert_transformer(
        source, sources["prompt"], args.output / transformer_name, torch.device(args.device), args.quant, reference
    )
    print(f"  worst relative output error added by quantizing a layer: {worst:.4f}")
    link(sources["vae"], args.output / vae_name)
    save_file({}, str(args.output / decoder_name))
    for path in sorted(args.output.iterdir()):
        print(f"  {path.name}: {path.stat().st_size / 1e9:.3f} GB")
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()

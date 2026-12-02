"""+modi: the converter from kukkiri's plain INT8 transformer to jasna's ConvRot layout."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from jasna.ltx import sampler
from jasna.ltx.model_files import LtxModelFiles
from jasna.ltx import transformer as T

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "ltx_lora_training"))
import convert_kukkiri_ltx as convert  # noqa: E402


def test_target_names() -> None:
    prefix = convert.SOURCE_PREFIX
    assert convert.target_name(prefix + "transformer_blocks.7.attn1.to_q.weight") == "blocks.7.attn1.to_q.weight"
    assert convert.target_name(prefix + "patchify_proj.bias") == "patchify_proj.bias"


def test_tensor_plan_turns_scaled_weights_into_qdata_and_scales() -> None:
    prefix = convert.SOURCE_PREFIX + "transformer_blocks.0.attn1.to_q."
    plan = convert.tensor_plan(
        {
            prefix + "bias": (4,),
            prefix + "weight": (4, 256),
            prefix + "weight_scale": (4,),
            convert.SOURCE_PREFIX + "scale_shift_table": (2, 8),
        }
    )

    assert [(name, dtype, shape) for name, _source, dtype, shape in plan] == [
        ("blocks.0.attn1.to_q.bias", torch.bfloat16, (4,)),
        ("blocks.0.attn1.to_q.qdata", torch.int8, (4, 256)),
        ("blocks.0.attn1.to_q.scales", torch.float32, (4,)),
        ("scale_shift_table", torch.bfloat16, (2, 8)),
    ]


def test_nvfp4_tensor_plan_keeps_the_gate_projection_in_bf16() -> None:
    block = convert.SOURCE_PREFIX + "transformer_blocks.0."
    plan = convert.tensor_plan(
        {
            block + "attn1.to_q.weight": (4096, 4096),
            block + "attn1.to_q.weight_scale": (4096,),
            block + "ff.net.2.weight": (200, 16384),
            block + "ff.net.2.weight_scale": (200,),
            block + "attn1.to_gate_logits.weight": (32, 4096),
            block + "attn1.to_gate_logits.weight_scale": (32,),
        },
        "nvfp4",
    )

    assert [(name, dtype, shape) for name, _source, dtype, shape in plan] == [
        ("blocks.0.attn1.to_q.weight", torch.uint8, (4096, 2048)),
        ("blocks.0.attn1.to_q.weight_scale", torch.float8_e4m3fn, (4096, 256)),
        ("blocks.0.attn1.to_q.weight_scale_2", torch.float32, ()),
        ("blocks.0.ff.net.2.weight", torch.uint8, (200, 8192)),
        ("blocks.0.ff.net.2.weight_scale", torch.float8_e4m3fn, (256, 1024)),  # rows padded to a 128 tile
        ("blocks.0.ff.net.2.weight_scale_2", torch.float32, ()),
        ("blocks.0.attn1.to_gate_logits.weight", torch.bfloat16, (32, 4096)),
    ]


def test_nvfp4_plan_matches_jasnas_recorded_layout() -> None:
    from jasna.ltx import trial_shapes as S

    block = convert.SOURCE_PREFIX + "transformer_blocks.0."
    source = {}
    for name, (dtype, shape) in S.TRANSFORMER["int8"]["block"].items():
        if name.endswith(".qdata"):
            source[block + name.removesuffix(".qdata") + ".weight"] = tuple(shape)
        elif name.endswith(".scales"):
            source[block + name.removesuffix(".scales") + ".weight_scale"] = tuple(shape)
        else:
            source[block + name] = tuple(shape)

    planned = {
        name.removeprefix("blocks.0."): (st_dtype(dtype), tuple(shape))
        for name, _source, dtype, shape in convert.tensor_plan(source, "nvfp4")
    }

    assert planned == {name: (dtype, tuple(shape)) for name, (dtype, shape) in S.TRANSFORMER["nvfp4"]["block"].items()}


def st_dtype(dtype: torch.dtype) -> str:
    return {torch.uint8: "U8", torch.float8_e4m3fn: "F8_E4M3", torch.float32: "F32", torch.bfloat16: "BF16"}[dtype]


def test_nvfp4_quantizer_round_trips_through_its_decoder() -> None:
    torch.manual_seed(0)
    weight = torch.randn(130, 80) * 0.02  # neither dimension fills whole scale tiles
    weight[3] = 0.0  # an all-zero row keeps a zero block scale

    packed, block_scales, tensor_scale = convert.quantize_nvfp4(weight, torch.device("cpu"))
    decoded = convert.dequantize_nvfp4(packed, block_scales, tensor_scale)

    assert packed.dtype == torch.uint8 and packed.shape == (130, 40)
    assert block_scales.dtype == torch.float8_e4m3fn and block_scales.shape == convert.nvfp4_scale_shape((130, 80))
    assert tensor_scale.dtype == torch.float32 and tensor_scale.shape == ()
    assert torch.equal(decoded[3], torch.zeros(80))
    assert float((decoded - weight).norm() / weight.norm()) < 0.12
    # What it decodes to is a fixed point: quantizing it again changes nothing.
    again = convert.dequantize_nvfp4(*convert.quantize_nvfp4(decoded, torch.device("cpu")))
    assert float((again - decoded).norm() / decoded.norm()) < 0.02


def test_nvfp4_conversion_writes_the_fast_layout(tmp_path: Path) -> None:
    torch.manual_seed(0)
    block = convert.SOURCE_PREFIX + "transformer_blocks.0.attn1."
    weight = torch.randint(-127, 128, (4, 256), dtype=torch.int8)
    gate = torch.randint(-127, 128, (2, 256), dtype=torch.int8)
    scale, gate_scale = torch.rand(4) * 0.01 + 0.001, torch.rand(2) * 0.01 + 0.001
    source, prompt, target = tmp_path / "t.safetensors", tmp_path / "p.safetensors", tmp_path / "out.safetensors"
    save_file(
        {
            block + "to_q.weight": weight, block + "to_q.weight_scale": scale,
            block + "to_gate_logits.weight": gate, block + "to_gate_logits.weight_scale": gate_scale,
        },
        str(source),
    )
    save_file({"video_encoding": torch.randn(1, 3, 8)}, str(prompt))

    worst = convert.convert_transformer(source, prompt, target, torch.device("cpu"), "nvfp4")

    assert 0.0 < worst < 0.2
    with safe_open(str(target), framework="pt") as file:
        metadata = file.metadata()
        tensors = {name: file.get_tensor(name) for name in file.keys()}
    assert set(tensors) == {
        "blocks.0.attn1.to_q.weight", "blocks.0.attn1.to_q.weight_scale", "blocks.0.attn1.to_q.weight_scale_2",
        "blocks.0.attn1.to_gate_logits.weight", "prompt_context",
    }
    assert metadata[convert.CONVERTED_FROM_KEY].endswith("(plain int8 -> NVFP4)")
    assert sampler.position_fps(metadata) == 30.0
    assert tensors["blocks.0.attn1.to_gate_logits.weight"].dtype == torch.bfloat16
    assert torch.equal(
        tensors["blocks.0.attn1.to_gate_logits.weight"], convert.dequantize(gate, gate_scale).to(torch.bfloat16)
    )
    decoded = convert.dequantize_nvfp4(
        tensors["blocks.0.attn1.to_q.weight"], tensors["blocks.0.attn1.to_q.weight_scale"],
        tensors["blocks.0.attn1.to_q.weight_scale_2"],
    )
    expected = convert.dequantize(weight, scale)
    assert float((decoded - expected).norm() / expected.norm()) < 0.12


def test_converted_layer_matches_the_plain_int8_layer(tmp_path: Path) -> None:
    torch.manual_seed(0)
    prefix = convert.SOURCE_PREFIX + "transformer_blocks.0.attn1.to_q."
    weight = torch.randint(-127, 128, (4, 256), dtype=torch.int8)
    scale = torch.rand(4) * 0.01 + 0.001
    bias = torch.randn(4).to(torch.bfloat16)
    source, prompt, target = tmp_path / "t.safetensors", tmp_path / "p.safetensors", tmp_path / "out.safetensors"
    save_file({prefix + "weight": weight, prefix + "weight_scale": scale, prefix + "bias": bias}, str(source))
    save_file({"video_encoding": torch.randn(1, 3, 8)}, str(prompt))

    worst = convert.convert_transformer(source, prompt, target, torch.device("cpu"))

    assert worst < 0.05
    assert not target.with_name(target.name + ".tmp").exists()
    with safe_open(str(target), framework="pt") as file:
        metadata = file.metadata()
        tensors = {name: file.get_tensor(name) for name in file.keys()}
    assert set(tensors) == {
        "blocks.0.attn1.to_q.qdata", "blocks.0.attn1.to_q.scales", "blocks.0.attn1.to_q.bias", "prompt_context",
    }
    assert json.loads(metadata["sigmas"]) == convert.SIGMAS
    assert float(json.loads(metadata["stg_scale"])) == 0.0
    assert sampler.position_fps(metadata) == 30.0
    assert LtxModelFiles(target, target, target).transformer_source == (
        "kukkiri kiyo-ltx-v1-transformer.safetensors (plain int8 -> ConvRot int8)"
    )
    assert tensors["blocks.0.attn1.to_q.qdata"].dtype == torch.int8
    assert tensors["prompt_context"].dtype == torch.bfloat16
    assert torch.equal(tensors["blocks.0.attn1.to_q.bias"], bias)

    probe = torch.randn(16, 256)
    expected = probe @ convert.dequantize(weight, scale).t()
    qdata, scales = tensors["blocks.0.attn1.to_q.qdata"], tensors["blocks.0.attn1.to_q.scales"]
    actual = T.rotate(probe) @ convert.dequantize(qdata, scales).t()
    assert float((actual - expected).norm() / expected.norm()) < 0.05


def _write_base_and_lora(tmp_path: Path) -> tuple[Path, Path, dict[str, torch.Tensor]]:
    torch.manual_seed(0)
    block = convert.SOURCE_PREFIX + "transformer_blocks.0."
    base = {
        block + "attn1.to_q.weight": (torch.randn(4, 256) * 0.02).to(torch.bfloat16),
        block + "attn1.to_q.bias": torch.randn(4).to(torch.bfloat16),
        block + "attn1.to_gate_logits.weight": (torch.randn(2, 256) * 0.02).to(torch.bfloat16),
        block + "scale_shift_table": torch.randn(9, 8),
        block + "audio_attn1.to_q.weight": torch.randn(4, 256).to(torch.bfloat16),
        convert.SOURCE_PREFIX + "video_embeddings_connector.learnable_registers": torch.randn(4, 8),
        "vae.decoder.weight": torch.randn(3),
    }
    lora = {
        "diffusion_model.transformer_blocks.0.attn1.to_q.lora_A.weight": (torch.randn(2, 256) * 0.05).to(torch.bfloat16),
        "diffusion_model.transformer_blocks.0.attn1.to_q.lora_B.weight": (torch.randn(4, 2) * 0.05).to(torch.bfloat16),
    }
    base_path, lora_path = tmp_path / "base.safetensors", tmp_path / "lora.safetensors"
    save_file(base, str(base_path))
    save_file(lora, str(lora_path), metadata={"alpha": "4", "rank": "2", "strength": "1.0"})
    save_file({"video_encoding": torch.randn(1, 3, 8)}, str(tmp_path / "p.safetensors"))
    return base_path, lora_path, {**base, **lora}


def test_base_and_lora_source_fuses_the_lora_and_reads_only_the_video_branch(tmp_path: Path) -> None:
    base_path, lora_path, tensors = _write_base_and_lora(tmp_path)
    block = convert.SOURCE_PREFIX + "transformer_blocks.0."

    source = convert.BaseLoraSource(base_path, lora_path)

    assert set(source.shapes) == {
        block + "attn1.to_q.weight", block + "attn1.to_q.bias", block + "attn1.to_gate_logits.weight",
        block + "scale_shift_table",
    }
    assert source.quantized == {block + "attn1.to_q.weight", block + "attn1.to_gate_logits.weight"}
    up = tensors["diffusion_model.transformer_blocks.0.attn1.to_q.lora_B.weight"].float()
    down = tensors["diffusion_model.transformer_blocks.0.attn1.to_q.lora_A.weight"].float()
    expected = tensors[block + "attn1.to_q.weight"].float() + 2.0 * (up @ down)  # alpha / rank = 2
    assert torch.allclose(source.weight(block + "attn1.to_q.weight", torch.device("cpu")), expected)
    assert torch.equal(
        source.weight(block + "attn1.to_gate_logits.weight", torch.device("cpu")),
        tensors[block + "attn1.to_gate_logits.weight"].float(),
    )
    source.check_all_fused()


def test_base_and_lora_conversion_to_both_layouts(tmp_path: Path) -> None:
    base_path, lora_path, tensors = _write_base_and_lora(tmp_path)
    block = convert.SOURCE_PREFIX + "transformer_blocks.0."
    fused = convert.BaseLoraSource(base_path, lora_path).weight(block + "attn1.to_q.weight", torch.device("cpu"))

    outputs = {}
    for quant in ("int8", "nvfp4"):
        target = tmp_path / f"{quant}.safetensors"
        convert.convert_transformer(
            convert.BaseLoraSource(base_path, lora_path), tmp_path / "p.safetensors", target, torch.device("cpu"), quant
        )
        with safe_open(str(target), framework="pt") as file:
            outputs[quant] = ({name: file.get_tensor(name) for name in file.keys()}, file.metadata())

    int8, metadata = outputs["int8"]
    assert metadata[convert.CONVERTED_FROM_KEY] == (
        "LTX-2.5 base.safetensors + kukkiri lora.safetensors (bf16 + LoRA -> ConvRot int8)"
    )
    assert set(int8) == {
        "blocks.0.attn1.to_q.qdata", "blocks.0.attn1.to_q.scales", "blocks.0.attn1.to_q.bias",
        "blocks.0.attn1.to_gate_logits.qdata", "blocks.0.attn1.to_gate_logits.scales",
        "blocks.0.scale_shift_table", "prompt_context",
    }
    assert int8["blocks.0.scale_shift_table"].dtype == torch.bfloat16
    decoded = T.rotate(convert.dequantize(int8["blocks.0.attn1.to_q.qdata"], int8["blocks.0.attn1.to_q.scales"]))
    assert float((decoded - fused).norm() / fused.norm()) < 0.02

    nvfp4, metadata = outputs["nvfp4"]
    assert metadata[convert.CONVERTED_FROM_KEY].endswith("(bf16 + LoRA -> NVFP4)")
    assert torch.equal(nvfp4["blocks.0.attn1.to_gate_logits.weight"], tensors[block + "attn1.to_gate_logits.weight"])
    decoded = convert.dequantize_nvfp4(
        nvfp4["blocks.0.attn1.to_q.weight"], nvfp4["blocks.0.attn1.to_q.weight_scale"],
        nvfp4["blocks.0.attn1.to_q.weight_scale_2"],
    )
    assert float((decoded - fused).norm() / fused.norm()) < 0.12

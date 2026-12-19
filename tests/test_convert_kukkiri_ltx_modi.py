# SPDX-FileCopyrightText: sh202603 and contributors
# SPDX-License-Identifier: AGPL-3.0-only

"""+modi: the converter from kukkiri's plain INT8 transformer to jasna's ConvRot layout."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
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
    for name, (_dtype, shape) in S.TRANSFORMER["int8"]["block"].items():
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
        "kukkiri t.safetensors (plain int8 -> ConvRot int8)"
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
    source.lora.check_all_fused()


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


def _write_shared_int8_and_lora(
    tmp_path: Path, metadata: dict[str, str] | None = None, kiyo: str = "v1.1"
) -> tuple[Path, Path, dict]:
    """The pair of kiyo-ltx-v1.1 and later: the shared plain int8 transformer and a restore LoRA."""
    torch.manual_seed(0)
    block = convert.SOURCE_PREFIX + "transformer_blocks.0."
    shared = {
        block + "attn1.to_q.weight": torch.randint(-127, 128, (4, 256), dtype=torch.int8),
        block + "attn1.to_q.weight_scale": torch.rand(4) * 0.01 + 0.001,
        block + "attn1.to_q.bias": torch.randn(4).to(torch.bfloat16),
        block + "attn1.to_gate_logits.weight": torch.randint(-127, 128, (2, 256), dtype=torch.int8),
        block + "attn1.to_gate_logits.weight_scale": torch.rand(2) * 0.01 + 0.001,
    }
    lora = {
        "diffusion_model.transformer_blocks.0.attn1.to_q.lora_A.weight": (torch.randn(2, 256) * 0.05).to(torch.bfloat16),
        "diffusion_model.transformer_blocks.0.attn1.to_q.lora_B.weight": (torch.randn(4, 2) * 0.05).to(torch.bfloat16),
    }
    shared_path, lora_path = tmp_path / convert.SHARED_TRANSFORMER, tmp_path / convert.KIYO_VERSIONS[kiyo]["lora"]
    save_file(shared, str(shared_path))
    save_file(lora, str(lora_path), metadata=metadata)
    save_file({"video_encoding": torch.randn(1, 3, 8)}, str(tmp_path / convert.SOURCE_FILES["prompt"]))
    return shared_path, lora_path, {**shared, **lora}


def test_a_lora_without_metadata_is_added_as_it_is(tmp_path: Path) -> None:
    _shared, lora_path, _tensors = _write_shared_int8_and_lora(tmp_path)

    assert convert.Lora(lora_path).scale == 1.0


def test_a_loras_stated_alpha_rank_and_strength_scale_it(tmp_path: Path) -> None:
    _shared, lora_path, _tensors = _write_shared_int8_and_lora(tmp_path, {"alpha": "4", "rank": "2", "strength": "0.5"})

    assert convert.Lora(lora_path).scale == 1.0  # 4 / 2 * 0.5


def test_the_shared_int8_transformer_gets_the_lora_on_its_dequantized_weight(tmp_path: Path) -> None:
    shared_path, lora_path, tensors = _write_shared_int8_and_lora(tmp_path)
    block = convert.SOURCE_PREFIX + "transformer_blocks.0."

    source = convert.Int8Source(shared_path, lora_path)

    base = convert.dequantize(tensors[block + "attn1.to_q.weight"], tensors[block + "attn1.to_q.weight_scale"])
    up = tensors["diffusion_model.transformer_blocks.0.attn1.to_q.lora_B.weight"].float()
    down = tensors["diffusion_model.transformer_blocks.0.attn1.to_q.lora_A.weight"].float()
    assert torch.allclose(source.weight(block + "attn1.to_q.weight", torch.device("cpu")), base + up @ down)
    assert torch.equal(  # a linear the LoRA does not cover
        source.weight(block + "attn1.to_gate_logits.weight", torch.device("cpu")),
        convert.dequantize(
            tensors[block + "attn1.to_gate_logits.weight"], tensors[block + "attn1.to_gate_logits.weight_scale"]
        ),
    )
    source.lora.check_all_fused()


def test_a_lora_that_does_not_fit_the_transformer_stops_the_conversion(tmp_path: Path) -> None:
    shared_path, lora_path, _tensors = _write_shared_int8_and_lora(tmp_path)
    other = tmp_path / "other.safetensors"
    save_file(
        {
            "diffusion_model.transformer_blocks.9.attn1.to_q.lora_A.weight": torch.zeros(2, 256),
            "diffusion_model.transformer_blocks.9.attn1.to_q.lora_B.weight": torch.zeros(4, 2),
        },
        str(other),
    )

    with pytest.raises(SystemExit, match="fused 0 of the LoRA's 1 modules"):
        convert.convert_transformer(
            convert.Int8Source(shared_path, other), tmp_path / convert.SOURCE_FILES["prompt"],
            tmp_path / "out.safetensors", torch.device("cpu"),
        )


@pytest.mark.parametrize("kiyo", ["v1.1", "v1.2"])
def test_a_lora_only_version_converts_from_the_command_line(tmp_path: Path, monkeypatch, capsys, kiyo: str) -> None:
    shared_path, lora_path, tensors = _write_shared_int8_and_lora(tmp_path, kiyo=kiyo)
    assert lora_path.name == f"kiyo-ltx-{kiyo}-lora.safetensors"
    save_file({"decoder.weight": torch.zeros(1)}, str(tmp_path / convert.SOURCE_FILES["vae"]))
    output = tmp_path / "out"
    monkeypatch.setattr(sys, "argv", ["convert_kukkiri_ltx.py", "--kiyo", kiyo, "--device", "cpu", str(tmp_path), str(output)])

    convert.main()

    assert f"kiyo-ltx-{kiyo}, plain int8 + LoRA -> ConvRot int8" in capsys.readouterr().out
    transformer_name, vae_name, decoder_name = convert.bundle_names(
        convert.MODEL_SLOT, fast=False, encoder="full", decoder="full"
    )
    assert {path.name for path in output.iterdir()} == {transformer_name, vae_name, decoder_name}
    with safe_open(str(output / transformer_name), framework="pt") as file:
        metadata = file.metadata()
        qdata, scales = file.get_tensor("blocks.0.attn1.to_q.qdata"), file.get_tensor("blocks.0.attn1.to_q.scales")
    assert metadata[convert.CONVERTED_FROM_KEY] == (
        f"kukkiri {shared_path.name} + {lora_path.name} (plain int8 + LoRA -> ConvRot int8)"
    )
    block = convert.SOURCE_PREFIX + "transformer_blocks.0."
    fused = convert.Int8Source(shared_path, lora_path).weight(block + "attn1.to_q.weight", torch.device("cpu"))
    decoded = T.rotate(convert.dequantize(qdata, scales))
    assert float((decoded - fused).norm() / fused.norm()) < 0.02


@pytest.mark.parametrize("kiyo", ["v1.1", "v1.2"])
def test_a_lora_only_version_names_its_own_missing_files(tmp_path: Path, monkeypatch, kiyo: str) -> None:
    monkeypatch.setattr(sys, "argv", ["convert_kukkiri_ltx.py", "--kiyo", kiyo, str(tmp_path), str(tmp_path / "out")])

    with pytest.raises(SystemExit) as stopped:
        convert.main()

    message = str(stopped.value)
    assert convert.SHARED_TRANSFORMER in message and f"kiyo-ltx-{kiyo}-lora.safetensors" in message
    assert "kiyo-ltx-v1-transformer.safetensors" not in message


def test_lora_strength_scales_what_is_added_to_the_shared_transformer(tmp_path: Path) -> None:
    shared_path, lora_path, tensors = _write_shared_int8_and_lora(tmp_path)
    name = convert.SOURCE_PREFIX + "transformer_blocks.0.attn1.to_q.weight"

    plain = convert.Int8Source(shared_path).weight(name, torch.device("cpu"))
    full = convert.Int8Source(shared_path, lora_path).weight(name, torch.device("cpu"))
    weaker = convert.Int8Source(shared_path, lora_path, 0.75).weight(name, torch.device("cpu"))

    assert torch.allclose(weaker - plain, 0.75 * (full - plain), atol=1e-6)


def test_v11_writes_a_lora_strength_other_than_one_into_the_origin(tmp_path: Path, monkeypatch) -> None:
    shared_path, lora_path, _tensors = _write_shared_int8_and_lora(tmp_path)
    save_file({"decoder.weight": torch.zeros(1)}, str(tmp_path / convert.SOURCE_FILES["vae"]))
    output = tmp_path / "out"
    monkeypatch.setattr(sys, "argv", [
        "convert_kukkiri_ltx.py", "--kiyo", "v1.1", "--lora-strength", "0.8", "--device", "cpu", str(tmp_path), str(output),
    ])

    convert.main()

    transformer_name = convert.bundle_names(convert.MODEL_SLOT, fast=False, encoder="full", decoder="full")[0]
    with safe_open(str(output / transformer_name), framework="pt") as file:
        assert file.metadata()[convert.CONVERTED_FROM_KEY] == (
            f"kukkiri {shared_path.name} + {lora_path.name}, LoRA strength 0.8 (plain int8 + LoRA -> ConvRot int8)"
        )


def test_v1_adds_only_the_difference_to_a_lora_strength_other_than_one(tmp_path: Path, monkeypatch, capsys) -> None:
    """kiyo-ltx-v1's transformer holds the LoRA once, so strength 0.8 takes 0.2 of it away."""
    shared_path, lora_path, _tensors = _write_shared_int8_and_lora(tmp_path)
    shared_path.rename(tmp_path / convert.SOURCE_FILES["transformer"])
    lora_path.rename(tmp_path / convert.LORA_FILE)
    save_file({"decoder.weight": torch.zeros(1)}, str(tmp_path / convert.SOURCE_FILES["vae"]))
    monkeypatch.setattr(sys, "argv", [
        "convert_kukkiri_ltx.py", "--lora-strength", "0.8", "--device", "cpu", str(tmp_path), str(tmp_path / "out"),
    ])

    convert.main()

    assert "fused LoRA modules: 1, scale -0.2" in capsys.readouterr().out


def test_v1_at_another_lora_strength_asks_for_its_lora_file(tmp_path: Path, monkeypatch) -> None:
    _write_shared_int8_and_lora(tmp_path)[0].rename(tmp_path / convert.SOURCE_FILES["transformer"])
    save_file({"decoder.weight": torch.zeros(1)}, str(tmp_path / convert.SOURCE_FILES["vae"]))
    monkeypatch.setattr(sys, "argv", ["convert_kukkiri_ltx.py", "--lora-strength", "0.8", str(tmp_path), str(tmp_path / "out")])

    with pytest.raises(SystemExit, match=convert.LORA_FILE):
        convert.main()

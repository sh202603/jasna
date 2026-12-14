# SPDX-FileCopyrightText: Lada Authors
# SPDX-License-Identifier: AGPL-3.0

import logging
import pickle
import re
import warnings

import torch

from jasna.models.basicvsrpp.basicvsrpp_gan import BasicVSRPlusPlusGanNet

warnings.filterwarnings(
    "ignore",
    message="The given buffer is not writable, and PyTorch does not support non-writable tensors",
    module="torch",
)

logger = logging.getLogger(__name__)

_INFERENCE_GENERATOR_PREFIXES = ("generator_ema.", "generator.")


def inference_generator_state(checkpoint: dict) -> dict[str, torch.Tensor]:
    """The generator weights a restoration checkpoint is run with: its EMA generator's, or the
    trained generator's when it has no EMA copy. Accepts a nested ``state_dict`` and
    ``module.``-prefixed (DataParallel) keys."""
    state = checkpoint.get("state_dict", checkpoint)
    state = {re.sub(r"^module\.", "", key): value for key, value in state.items()}
    for prefix in _INFERENCE_GENERATOR_PREFIXES:
        weights = {key.removeprefix(prefix): value for key, value in state.items() if key.startswith(prefix)}
        if weights:
            return weights
    raise ValueError("The checkpoint holds no BasicVSR++ generator weights")


TRAINER_CHECKPOINT_PACKAGE = "mmengine==0.10.7"
"""What reads the log buffers of a trainer-saved checkpoint. Not a dependency since upstream v0.13.1,
whose network no longer imports mmengine: a setup that loads such checkpoints installs it itself."""


def _load_checkpoint(checkpoint_path: str) -> dict:
    """+modi: a checkpoint written by the Lada / mmengine trainer (the original Lada releases, a
    fine-tune of your own) carries the trainer's log buffers beside the weights, which the
    weights-only loader refuses. Such a file is loaded the way mmengine did; upstream's
    republished weights hold tensors only and never take this path. The buffers are mmengine
    objects, so reading them needs that package installed."""
    try:
        return torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    except pickle.UnpicklingError:
        logger.warning(
            "%s holds more than tensors (a checkpoint saved by the trainer); loading it without the "
            "weights-only check. Only do this with checkpoints you trust.",
            checkpoint_path,
        )
    try:
        return torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    except ModuleNotFoundError as missing:
        raise ValueError(
            f"{checkpoint_path} was saved by the trainer and holds objects of the '{missing.name}' module, "
            f"which is not installed. Install it into this environment (uv pip install {TRAINER_CHECKPOINT_PACKAGE}), "
            "or convert the checkpoint to a weights-only file (docs/en/models.md, Appendix A)."
        ) from missing


def load_model(checkpoint_path: str, device: torch.device, fp16: bool) -> BasicVSRPlusPlusGanNet:
    """The BasicVSR++ restoration network of a Lada GAN checkpoint, in eval mode on ``device``."""
    generator = BasicVSRPlusPlusGanNet(mid_channels=64, num_blocks=15)
    checkpoint = _load_checkpoint(checkpoint_path)
    generator.load_state_dict(inference_generator_state(checkpoint))
    generator = generator.to(device).eval()
    return generator.half() if fp16 else generator

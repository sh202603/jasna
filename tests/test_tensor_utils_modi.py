"""+modi: the recompile limit of ``tensor_utils.compile_static``."""
import torch

from jasna import tensor_utils
from jasna.ltx import windows


def test_the_recompile_limit_holds_every_lone_window_length_of_the_torch_path(monkeypatch, torch_config):
    """An LTX run without the native block compiles ``transformer.linear`` about 13 times a window
    length; upstream's 64 fails the run once tracks use all five lengths (65 graphs)."""
    torch_config(torch._dynamo.config, cache_size_limit=8, fail_on_recompile_limit_hit=False)
    monkeypatch.setattr(tensor_utils, "compiles", lambda device, dtype: True)
    monkeypatch.setattr(torch, "compile", lambda fn, **kwargs: fn)

    tensor_utils.compile_static(lambda x: x, mode="default", device=torch.device("cpu"), dtype=torch.bfloat16)

    # both canvases (512 and 768), with room to spare
    assert torch._dynamo.config.cache_size_limit >= 13 * len(windows.LONE_WINDOW_LENGTHS) * 2
    assert torch._dynamo.config.fail_on_recompile_limit_hit is True


def test_a_higher_limit_set_elsewhere_is_kept(monkeypatch, torch_config):
    torch_config(torch._dynamo.config, cache_size_limit=4096)
    monkeypatch.setattr(tensor_utils, "compiles", lambda device, dtype: True)
    monkeypatch.setattr(torch, "compile", lambda fn, **kwargs: fn)

    tensor_utils.compile_static(lambda x: x, mode="default", device=torch.device("cpu"), dtype=torch.bfloat16)

    assert torch._dynamo.config.cache_size_limit == 4096

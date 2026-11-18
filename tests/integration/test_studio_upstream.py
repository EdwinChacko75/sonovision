"""Opt-in numerical map/gradient/geometry parity with exact pinned upstream sources."""

import hashlib
import importlib
import os
from pathlib import Path

import numpy as np
import pytest
import torch

from sonovision.recon.studio_core import SOURCE_HASHES, StudioField, frame_points_m, studio_render_maps


@pytest.mark.external
@pytest.mark.parametrize("depth", [4, 8])
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
def test_pinned_upstream_model_encoder_all_maps_and_raw_gradients(monkeypatch, depth, device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    root = os.environ.get("SONOVISION_STUDIO_ROOT")
    if root is None:
        pytest.skip("Set SONOVISION_STUDIO_ROOT and optional upstream dependency PYTHONPATH")
    for filename, digest in SOURCE_HASHES.items():
        assert hashlib.sha256((Path(root) / filename).read_bytes()).hexdigest() == digest
    monkeypatch.syspath_prepend(str(Path(root) / "src"))
    utils = importlib.import_module("ultranerf.nerf_utils")
    model = importlib.import_module("ultranerf.model")
    rendering = importlib.import_module("ultranerf.rendering")
    ours = StudioField(depth=depth, width=16, multires=3).to(device)
    upstream = model.NeRF(D=depth, W=16, input_ch=21, output_ch=5).to(device)
    upstream.load_state_dict({k: v for k, v in ours.state_dict().items() if k != "frequencies"})
    points = torch.randn(20, 3, device=device) * 0.1
    encode, _ = utils.get_embedder(3, torch.device(device))
    torch.testing.assert_close(ours.encode(points), encode(points), rtol=0, atol=0)
    torch.testing.assert_close(ours(points), upstream(encode(points)), rtol=0, atol=0)
    a = torch.randn(9, 12, 5, requires_grad=True, device=device)
    b = a.detach().clone().requires_grad_()
    torch.manual_seed(12)
    expected = rendering.render_method_3(a)
    torch.manual_seed(12)
    actual = studio_render_maps(b)
    assert expected.keys() == actual.keys()
    for key in expected:
        torch.testing.assert_close(actual[key], expected[key], rtol=1e-6, atol=1e-6, msg=key)
    actual["intensity_map"].square().sum().backward()
    expected["intensity_map"].square().sum().backward()
    torch.testing.assert_close(b.grad, a.grad, rtol=1e-5, atol=1e-6)
    # Independent upstream centred-probe ray equations, arbitrary rotated world pose.
    angle = 0.4
    raw = torch.eye(4)
    raw[:3, :3] = torch.tensor([[np.cos(angle), -np.sin(angle), 0], [np.sin(angle), np.cos(angle), 0], [0, 0, 1]])
    raw[:3, 3] = torch.tensor([0.01, -0.02, 0.03])
    origins, directions = utils.get_rays_us_linear(12, 9, 0.001, 0.002, raw)
    expected_points = origins[:, None] + directions[:, None] * torch.linspace(0, 0.022, 12)[None, :, None]
    canonical = raw.clone()
    canonical[:3, 3] -= raw[:3, 0] * 0.0045
    canonical[:3, 3] *= 1000
    torch.testing.assert_close(frame_points_m(canonical, (12, 9), (2, 1)), expected_points, rtol=1e-6, atol=1e-8)

import copy

import pytest

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

import docc.pytorch
from docc.qant import register_docc_plugin

register_docc_plugin()


def _run_bf16(model, example_input):
    """Run a bf16 copy of model through docc and eagerly; return (docc result, bf16 reference)."""
    model = model.to(torch.bfloat16).eval()
    model_ref = copy.deepcopy(model)
    example_input = example_input.to(torch.bfloat16)

    program = torch.compile(
        model, backend="docc", options={"target": "qant", "category": "server"}
    )
    with torch.no_grad():
        res = program(example_input)
        ref = model_ref(example_input)

    assert res.dtype == torch.bfloat16
    assert res.shape == ref.shape
    return res, ref


def _assert_close_bf16(res, ref):
    # docc accumulates and rounds intermediates differently from eager bf16, which
    # shows up as up to ~2 bf16 ulps of the output scale; allow 4 ulps.
    atol = 4 * torch.finfo(torch.bfloat16).eps * ref.float().abs().max().item()
    torch.testing.assert_close(res, ref, rtol=1.6e-2, atol=atol)


def test_inference_fp32():
    class LinearNet(nn.Module):
        def __init__(self, in_features=4, out_features=2):
            super().__init__()
            self.linear = nn.Linear(in_features, out_features, bias=False)

        def forward(self, x: torch.Tensor):
            return self.linear(x)

    model = LinearNet()
    model.eval()
    model_ref = LinearNet()
    model_ref.eval()
    model_ref.load_state_dict(model.state_dict())

    program = torch.compile(
        model, backend="docc", options={"target": "qant", "category": "server"}
    )

    example_input = torch.randn(2, 4)

    # Force dynamo (inference) backend
    with torch.no_grad():
        res = program(example_input)
        ref = model_ref(example_input)

    assert res.shape == (2, 2)
    assert torch.allclose(res, ref, atol=2e-2)


def test_chained_linear_fp32():
    class LinearNet(nn.Module):
        def __init__(self, in_features=4, out_features=2):
            super().__init__()
            self.linear1 = nn.Linear(in_features, in_features, bias=False)
            self.linear2 = nn.Linear(in_features, out_features, bias=False)

        def forward(self, x: torch.Tensor):
            l1 = self.linear1(x)
            return self.linear2(l1)

    model = LinearNet()
    model.eval()
    model_ref = LinearNet()
    model_ref.eval()
    model_ref.load_state_dict(model.state_dict())

    program = torch.compile(
        model, backend="docc", options={"target": "qant", "category": "server"}
    )

    example_input = torch.randn(2, 4)

    # Force dynamo (inference) backend
    with torch.no_grad():
        res = program(example_input)
        ref = model_ref(example_input)

    assert res.shape == (2, 2)
    assert torch.allclose(res, ref, atol=1e-2)


def test_inference_bf16():
    class LinearNet(nn.Module):
        def __init__(self, in_features=4, out_features=2):
            super().__init__()
            self.linear = nn.Linear(
                in_features, out_features, bias=False, dtype=torch.bfloat16
            )

        def forward(self, x: torch.Tensor):
            return self.linear(x)

    model = LinearNet().to(torch.bfloat16)
    model.eval()
    model_ref = LinearNet().to(torch.bfloat16)
    model_ref.eval()
    model_ref.load_state_dict(model.state_dict())

    program = torch.compile(
        model, backend="docc", options={"target": "qant", "category": "server"}
    )

    example_input = torch.randn(2, 4, dtype=torch.bfloat16)

    # Force dynamo (inference) backend
    with torch.no_grad():
        res = program(example_input)
        ref = model_ref(example_input)

    assert res.shape == (2, 2)
    _assert_close_bf16(res, ref)


def test_single_nobias_compile():
    class SingleConv2dNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = nn.Conv2d(3, 16, kernel_size=3, bias=False)

        def forward(self, x: torch.Tensor):
            return self.conv(x)

    model = SingleConv2dNet()
    model_ref = SingleConv2dNet()
    model_ref.load_state_dict(model.state_dict())
    example_input = torch.randn(1, 3, 32, 32)

    program = torch.compile(
        model, backend="docc", options={"target": "qant", "category": "server"}
    )
    with torch.no_grad():
        res = program(example_input)
        res_ref = model_ref(example_input)
    assert torch.allclose(res, res_ref, atol=2e-2)


def test_maxpool2d_compile():
    class MaxPoolNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        def forward(self, x: torch.Tensor):
            return self.pool(x)

    model = MaxPoolNet()
    model.eval()
    model_ref = MaxPoolNet()
    model_ref.eval()
    example_input = torch.randn(1, 1, 4, 4)

    program = torch.compile(
        model, backend="docc", options={"target": "qant", "category": "server"}
    )
    with torch.no_grad():
        res = program(example_input)
        res_ref = model_ref(example_input)
    assert torch.allclose(res, res_ref, atol=1e-2)


def test_maxpool2d_batched_compile():
    class MaxPoolNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        def forward(self, x: torch.Tensor):
            return self.pool(x)

    model = MaxPoolNet()
    model.eval()
    model_ref = MaxPoolNet()
    model_ref.eval()
    example_input = torch.randn(4, 2, 6, 6)

    program = torch.compile(
        model, backend="docc", options={"target": "qant", "category": "server"}
    )
    with torch.no_grad():
        res = program(example_input)
        res_ref = model_ref(example_input)
    assert res.shape == (4, 2, 3, 3)
    assert torch.allclose(res, res_ref, atol=1e-2)


def test_relu2d():
    class ReluNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.act = nn.ReLU()

        def forward(self, x: torch.Tensor):
            return self.act(x)

    model = ReluNet()
    model.eval()
    example_input = torch.tensor(
        [
            [[[-5, 0, -1], [-2, -3, -3]]],
            [[[0, 0, 0], [0, 0, 0]]],
            [[[1, 2, 3], [0.5, 0.25, 5]]],
            [[[3, -1, 0], [0.5, -0.25, -5]]],
        ]
    )

    program = torch.compile(
        model, backend="docc", options={"target": "qant", "category": "server"}
    )
    with torch.no_grad():
        res = program(example_input)

    assert torch.allclose(res, example_input.relu(), atol=1e-2)


def test_batchnorm2d():
    class BN2dCompile(nn.Module):
        def __init__(self):
            super().__init__()
            self.bn = nn.BatchNorm2d(2)

        def forward(self, x: torch.Tensor):
            return self.bn(x)

    model = BN2dCompile()
    model.eval()

    # Explicitly set batchnorm parameters for predictable math:
    #   output = (input - running_mean) / sqrt(running_var + eps) * weight + bias
    with torch.no_grad():
        model.bn.weight.copy_(torch.tensor([2.0, 0.5]))  # per-channel scale
        model.bn.bias.copy_(torch.tensor([1.0, -1.0]))  # per-channel shift
        model.bn.running_mean.copy_(torch.tensor([0.0, 4.0]))  # per-channel mean
        model.bn.running_var.copy_(torch.tensor([1.0, 4.0]))  # per-channel var

    model_ref = BN2dCompile()
    model_ref.eval()
    model_ref.load_state_dict(model.state_dict())

    # Shape: (batch=2, channels=2, h=2, w=2)
    # Channel 0: weight=2, bias=1, mean=0, var=1  => out = (x - 0)/sqrt(1+eps) * 2 + 1 ≈ 2*x + 1
    # Channel 1: weight=0.5, bias=-1, mean=4, var=4 => out = (x - 4)/sqrt(4+eps) * 0.5 - 1 ≈ 0.25*(x - 4) - 1
    example_input = torch.tensor(
        [
            [
                [[0.0, 1.0], [2.0, -1.0]],  # batch 0, channel 0
                [[4.0, 8.0], [0.0, 6.0]],  # batch 0, channel 1
            ],
            [
                [[3.0, -2.0], [0.5, 4.0]],  # batch 1, channel 0
                [[10.0, 2.0], [4.0, -4.0]],  # batch 1, channel 1
            ],
        ]
    )

    program = torch.compile(
        model, backend="docc", options={"target": "qant", "category": "server"}
    )
    with torch.no_grad():
        res = program(example_input)
        ref = model_ref(example_input)

    print("Input:\n", example_input)
    print("Result (docc):\n", res)
    print("Result (ref):\n", ref)

    assert torch.allclose(res, ref, atol=1e-2)


def test_linear_bias_bf16():
    torch.manual_seed(0)
    res, ref = _run_bf16(nn.Linear(64, 32), torch.randn(8, 64))
    _assert_close_bf16(res, ref)


def test_chained_linear_bf16():
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 10))
    res, ref = _run_bf16(model, torch.randn(8, 64))
    _assert_close_bf16(res, ref)


def test_conv2d_bf16():
    torch.manual_seed(0)
    res, ref = _run_bf16(
        nn.Conv2d(3, 16, kernel_size=3, padding=1), torch.randn(2, 3, 16, 16)
    )
    _assert_close_bf16(res, ref)


def test_conv2d_nobias_bf16():
    torch.manual_seed(0)
    res, ref = _run_bf16(
        nn.Conv2d(3, 16, kernel_size=3, bias=False), torch.randn(1, 3, 32, 32)
    )
    _assert_close_bf16(res, ref)


def test_maxpool2d_bf16():
    torch.manual_seed(0)
    res, ref = _run_bf16(nn.MaxPool2d(kernel_size=2, stride=2), torch.randn(4, 2, 6, 6))
    torch.testing.assert_close(res, ref, rtol=0, atol=0)


def test_relu2d_bf16():
    torch.manual_seed(0)
    res, ref = _run_bf16(nn.ReLU(), torch.randn(4, 3, 5, 5))
    torch.testing.assert_close(res, ref, rtol=0, atol=0)


def test_batchnorm2d_bf16():
    torch.manual_seed(0)
    model = nn.BatchNorm2d(8)
    with torch.no_grad():
        model.weight.uniform_(0.5, 2.0)
        model.bias.uniform_(-1.0, 1.0)
        model.running_mean.uniform_(-1.0, 1.0)
        model.running_var.uniform_(0.5, 2.0)
    res, ref = _run_bf16(model, torch.randn(2, 8, 6, 6))
    _assert_close_bf16(res, ref)


def test_adaptive_avgpool2d_bf16():
    # ResNet's classifier head: AdaptiveAvgPool2d((1, 1)) lowers to aten.mean.dim
    torch.manual_seed(0)
    model = nn.Sequential(nn.AdaptiveAvgPool2d((1, 1)), nn.Flatten())
    res, ref = _run_bf16(model, torch.randn(2, 16, 7, 7))
    _assert_close_bf16(res, ref)


def test_conv_block_bf16():
    torch.manual_seed(0)
    model = nn.Sequential(
        nn.Conv2d(3, 16, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(16),
        nn.ReLU(),
        nn.MaxPool2d(kernel_size=2, stride=2),
    )
    res, ref = _run_bf16(model, torch.randn(2, 3, 16, 16))
    _assert_close_bf16(res, ref)


def test_resnet_basic_block_bf16():
    from torchvision.models.resnet import BasicBlock

    torch.manual_seed(0)
    res, ref = _run_bf16(BasicBlock(16, 16), torch.randn(2, 16, 8, 8))
    _assert_close_bf16(res, ref)

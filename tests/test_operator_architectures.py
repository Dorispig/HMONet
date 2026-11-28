"""Regression tests for operator architectures."""

import torch
from src.models.model import MeshONet2D, MeshONet3D
from src.models.pi_meshonet import ModifiedMLP, PIMeshONet2D, PIMeshONet3D


class TestMeshONet2DArchitecture:
    def test_default_uses_shared_fusion_and_coordinate_heads(self):
        model = MeshONet2D(5, 4)
        assert hasattr(model, "branch_fusion")
        assert (len(model.coefficient_heads)) == (2)

        boundary = torch.randn(2, 14, 2)
        logical = torch.rand(2, 7, 2)
        outputs = model(*boundary.unbind(-1), *logical.unbind(-1))
        assert (tuple(torch.cat(outputs, dim=-1).shape)) == (2, 7, 2)
        torch.cat(outputs, dim=-1).square().mean().backward()
        assert all(parameter.grad is not None for parameter in model.parameters())

    def test_legacy_mode_preserves_original_state_dict_layout(self):
        model = MeshONet2D(5, 4, shared_branch_fusion_enabled=False)
        keys = model.state_dict()
        assert any(key.startswith("branch_mlp_x.") for key in keys)
        assert any(key.startswith("branch_mlp_y.") for key in keys)
        assert not any(key.startswith("branch_fusion.") for key in keys)
        assert not any(key.startswith("coefficient_heads.") for key in keys)


class TestMeshONet3DArchitecture:
    def test_default_32_cubed_parameter_count_and_gradients(self):
        model = MeshONet3D(32, 32, 32)
        assert (sum(p.numel() for p in model.parameters())) == (1266787)
        assert hasattr(model, "branch_fusion")
        assert (len(model.coefficient_heads)) == (3)

        boundary = torch.randn(2, model.boundary_point_count, 3)
        logical = torch.rand(2, 7, 3)
        outputs = model(*boundary.unbind(-1), *logical.unbind(-1))
        assert (tuple(torch.cat(outputs, dim=-1).shape)) == (2, 7, 3)
        torch.cat(outputs, dim=-1).square().mean().backward()
        assert all(parameter.grad is not None for parameter in model.parameters())

    def test_legacy_mode_has_original_state_dict_layout(self):
        model = MeshONet3D(
            4,
            3,
            5,
            shared_branch_fusion_enabled=False,
        )
        assert not any(key.startswith("branch_fusion.") for key in model.state_dict())
        assert not any(
            key.startswith("coefficient_heads.") for key in model.state_dict()
        )


SMALL = dict(
    branch_dim=5,
    adjust_hidden_dim=7,
    branch_hidden_dim=8,
    trunk_hidden_dim=8,
    adjust_hidden_layer_num=1,
    branch_hidden_layer_num=2,
    trunk_hidden_layer_num=2,
    output_dim=6,
)


class TestPIMeshONetArchitecture:
    def test_default_2d_parameter_count_matches_compact_scale(self):
        model = PIMeshONet2D(21, 20)
        parameter_count = sum(parameter.numel() for parameter in model.parameters())
        assert (parameter_count) == (117570)

    def test_modified_mlp_uses_paper_gate_equation(self):
        torch.manual_seed(3)
        layer = ModifiedMLP(2, 4, 2, 3).double()
        inputs = torch.randn(5, 2, dtype=torch.float64)
        u = torch.tanh(layer.feature_u(inputs))
        v = torch.tanh(layer.feature_v(inputs))
        hidden = torch.tanh(layer.initial_hidden(inputs))
        for gate_layer in layer.gates:
            gate = torch.tanh(gate_layer(hidden))
            hidden = (1.0 - gate) * u + gate * v
        expected = layer.output(hidden)
        torch.testing.assert_close(layer(inputs), expected)

    def test_2d_and_3d_shapes_and_gradients(self):
        cases = (
            (PIMeshONet2D, (4, 3), 2, 6),
            (PIMeshONet3D, (3, 3, 3), 3, 9),
        )
        for cls, shape, dimension, trunk_dim in cases:
            model = cls(*shape, trunk_dim=trunk_dim, **SMALL)
            boundary = torch.randn(2, model.boundary_point_count, dimension)
            logical = torch.rand(2, 11, dimension)
            outputs = model(*boundary.unbind(-1), *logical.unbind(-1))
            assert (len(outputs)) == (dimension)
            assert (tuple(outputs[0].shape)) == (2, 11, 1)
            torch.cat(outputs, -1).square().mean().backward()
            assert all(parameter.grad is not None for parameter in model.parameters())

    def test_single_geometry_evaluation_shape(self):
        model = PIMeshONet2D(4, 3, trunk_dim=6, **SMALL)
        boundary = torch.randn(model.boundary_point_count, 2)
        logical = torch.rand(13, 2)
        outputs = model(*boundary.unbind(-1), *logical.unbind(-1))
        assert (tuple(outputs[0].shape)) == (13, 1)

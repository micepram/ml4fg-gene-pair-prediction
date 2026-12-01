import copy
from types import SimpleNamespace
import unittest

import torch
from torch_geometric.nn import SGConv

from gpu.model import make_batch
from .model import SharedPositionGraph, build_model
from .train import core_fingerprint, jobs, key


class ProtocolTest(unittest.TestCase):
    def test_shared_graph_matches_offset_graph_with_gradients(self):
        torch.manual_seed(5)
        n, h, b = 5, 4, 3
        edges = torch.tensor([[0, 1, 0, 2, 3, 1], [1, 0, 2, 3, 0, 4]])
        weights = torch.tensor([0.9, 0.4, 0.7, 0.6, 0.8, 0.5])
        original = SGConv(h, h)
        shared = SharedPositionGraph(copy.deepcopy(original), edges, weights, n)
        base = torch.randn(n, h, requires_grad=True)
        base_ref = base.detach().clone().requires_grad_()
        offset = torch.cat([edges + i * n for i in range(b)], dim=1)
        ref = original(base_ref.repeat(b, 1), offset, weights.repeat(b))
        result = shared(base.repeat(b, 1), edges, weights)
        torch.testing.assert_close(result, ref)
        coeff = torch.randn_like(result)
        (result * coeff).sum().backward()
        (ref * coeff).sum().backward()
        torch.testing.assert_close(base.grad, base_ref.grad)
        for actual, expected in zip(shared.lin.parameters(), original.lin.parameters()):
            torch.testing.assert_close(actual.grad, expected.grad, atol=2e-6, rtol=1e-5)

    def test_models_share_backbone_and_test_prediction_is_invariant(self):
        edges = torch.tensor([[0, 1, 2, 3], [1, 2, 3, 0]])
        genes, targets = list("abcdef"), list("abc")
        data = SimpleNamespace(genes=genes, targets=targets, ce=edges, cw=torch.ones(4),
                               ge=edges[:, :2], gw=torch.ones(2),
                               priors={"depmap": torch.arange(9).reshape(3, 3).float()})
        hashes = []
        for prior, aggregation in (("native", "sum"), ("depmap", "attention")):
            torch.manual_seed(17)
            model = build_model(data, prior, aggregation, hidden=8).eval()
            hashes.append(core_fingerprint(model))
            control = torch.ones((2, len(genes)))
            with torch.no_grad():
                pred = model(make_batch(control, [[0, 1], [2]], "cpu"))
                perm = model(make_batch(control, [[2], [1, 0]], "cpu"))
                solo = model(make_batch(control[:1], [[0, 1]], "cpu"))
            torch.testing.assert_close(pred, perm.flip(0), atol=2e-6, rtol=1e-5)
            torch.testing.assert_close(pred[:1], solo, atol=2e-6, rtol=1e-5)
        self.assertEqual(*hashes)

    def test_grid_is_complete_and_unique(self):
        grid = list(jobs())
        self.assertEqual(len(grid), 60)
        self.assertEqual(len({key(j) for j in grid}), 60)


if __name__ == "__main__":
    torch.set_num_threads(2)
    unittest.main()

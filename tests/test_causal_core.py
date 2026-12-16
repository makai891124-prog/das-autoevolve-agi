"""End-to-end prefix checks against the sibling das-tensegrity-os implementation."""
from pathlib import Path
import sys
import unittest

import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from das_autoevolve.contracts import AGIGenomeSpec
from das_autoevolve.evolvable_core import EvolvedDASTensegrityAGICore, OrthogonalTTTAdapter
from das_autoevolve.heldout_v2 import anchor_split, evaluate_heldout_v2


def make_core():
    spec = AGIGenomeSpec(
        genome_id="causality", dim=32, depth=3, num_heads=2, num_struts=3, top_k=2,
        strut_hidden=8, metabolic_skip_ratio=.88, engram_buckets=32, engram_order=3,
        use_walsh_spectral_filter=True, enable_test_time_plasticity=True,
        levy_directional_gate=True, anchor_subspace_rank=6, ttt_adapt_steps=2,
    )
    return EvolvedDASTensegrityAGICore(spec, vocab_size=37)

CUTS = (1, 2, 3, 4, 31, 32, 33, 63, 64, 65)


@torch.no_grad()
def check_prefix(forward, vocabulary, device="cpu", tol=2e-5):
    seq = torch.randint(vocabulary, (2, 67), device=device)
    ref = forward(seq)
    largest = 0.
    for cut in CUTS:
        changed = seq.clone()
        changed[:, cut:] = (changed[:, cut:] + 11) % vocabulary
        changed[1] = (changed[1] + 3) % vocabulary
        expected = ref[:1, :cut]
        for got in (forward(changed)[:1, :cut], forward(seq[:1, :cut])):
            torch.testing.assert_close(got, expected, atol=tol, rtol=0)
            largest = max(largest, (got - expected).abs().max().item())
    print("prefix max absolute error", device, largest)


class PrefixCore(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(73)

    def exercise_model(self, device):
        net = make_core().to(device).eval()
        check_prefix(lambda x: net(x)[0], 37, device, tol=1e-4)
        seq = torch.randint(37, (3, 66), device=device)
        with torch.no_grad():
            net.ttt_adapter.calibrate_anchor_subspace(net.extract_hidden(seq), 6)
        net.engram_cam.gate_bi.requires_grad_(False)
        net.continual_adapt_on_stream(seq[:, :-1], seq[:, 1:])
        self.assertFalse(net.engram_cam.gate_bi.requires_grad)
        self.assertTrue(net.ttt_adapter.active)
        self.assertEqual(net.ttt_adapter.anchor_samples_orth.shape, (198, 32))
        check_prefix(lambda x: net(x, use_ttt=True)[0], 37, device, tol=1e-4)
        net.train()
        net.zero_grad(set_to_none=True)
        _, loss = net(seq[:, :-1], seq[:, 1:], use_ttt=True)
        loss.backward()
        self.assertIsNotNone(net.blocks[0].f_seq.gate_proj.weight.grad)
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in net.parameters() if p.grad is not None))

    def test_full_core(self):
        self.exercise_model("cpu")

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_full_cuda(self):
        self.exercise_model("cuda")

    @torch.no_grad()
    def test_evolved_moe_extreme_suffix(self):
        layer = make_core().blocks[0].g_moe
        x = torch.randn(1, 16, 16)
        x[:, 8:] = x[:, 7:8].clone()
        y = x.clone()
        y[:, 8:] = 100 * torch.randn_like(y[:, 8:])
        torch.testing.assert_close(layer(x)[:, :8], layer(y)[:, :8], rtol=0, atol=1e-6)

    def test_directional_prefix(self):
        adapter = OrthogonalTTTAdapter(8, 2, 1)
        adapter.active = adapter.levy_directional = True
        adapter.anchor_Q = torch.eye(8)[:, 1:2]
        adapter.episode_dir = torch.eye(8)[:, :1]
        adapter.episode_anchor_dir_max = torch.tensor(.2)
        adapter.fast_bias.fill_(1)
        x = torch.zeros(1, 2, 8)
        x[0, 1, 0] = 1
        positive = adapter.forward_delta_logits(x)
        negative = adapter.forward_delta_logits(-x)
        self.assertEqual(positive[0, 0].abs().max().item(), 0.)
        self.assertTrue(torch.equal(positive[0, 0], negative[0, 0]))
        self.assertGreater((positive[0, 1] - negative[0, 1]).min().item(), .99)

    def test_variable_window_calibration(self):
        adapter = OrthogonalTTTAdapter(8, 2)
        adapter.levy_directional = adapter.active = True
        adapter.fast_bias.fill_(1)
        for t in (1, 7, 64, 128):
            h = torch.randn(2, t, 8)
            adapter.calibrate_anchor_subspace(h, 2)
            adapter.calibrate_episode_levy_direction(torch.randn(2, 5, 8))
            residuals = adapter.project_orthogonal(h)
            ref = torch.stack([residuals[:, :i+1].mean(1) for i in range(t)], dim=1)
            ref = F.normalize(ref, dim=-1).reshape(-1, 8)
            torch.testing.assert_close(adapter.anchor_samples_orth, ref)
            self.assertEqual(adapter.forward_delta_logits(h).count_nonzero().item(), 0)
        adapter.calibrate_anchor_subspace(h.flatten(0, 1), 2)
        self.assertEqual(adapter.anchor_samples_orth.shape, (256, 8))

    def test_v2_no_overlap_or_mutation(self):
        for t in CUTS:
            cal, held = anchor_split(t, 3, 2)
            self.assertLess(cal[-1][1], held[0][0])
        model = make_core().train()
        ids = torch.randint(37, (120,))
        state = {k: v.clone() for k, v in model.state_dict().items()}
        episodes = [ids[36:72], ids[72:]]
        result = evaluate_heldout_v2(model, ids[:36], episodes, length=4, calibration=3, evaluation=4)
        self.assertEqual(len(result["episodes"]), 2)
        self.assertGreaterEqual(result["worst_forgetting"], result["mean_forgetting"])
        self.assertTrue(model.training)
        self.assertFalse(model.ttt_adapter.active)
        for key, value in model.state_dict().items():
            self.assertTrue(torch.equal(value, state[key]))
        with self.assertRaises(ValueError):
            evaluate_heldout_v2(model, ids[:15], episodes, length=4, calibration=3, evaluation=4)


if __name__ == "__main__":
    unittest.main()

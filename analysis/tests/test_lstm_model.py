"""Model configuration, training, and checkpoint loading contracts."""

from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "train_inference_scripts"))

import lstm_forecaster
from model import TerraLSTM


def checkpoint_config(horizon=3):
    return {
        "hidden_size": 8,
        "num_layers": 2,
        "dropout": 0.4,
        "sector_emb_dim": 3,
        "county_emb_dim": 4,
        "year_emb_dim": 2,
        "input_size": 7,
        "forecast_horizon": horizon,
        "seq_len": 5,
        "n_sectors": 3,
        "n_counties": 4,
        "n_years": 12,
        "n_classes": 4,
    }


def model_inputs(config, device="cpu"):
    return (
        torch.tensor([0, 1], device=device),
        torch.tensor([1, 2], device=device),
        torch.tensor([2, config["n_years"] - 1], device=device),
        torch.ones(2, config["seq_len"], config["input_size"], device=device),
    )


class TerraLSTMTests(unittest.TestCase):
    def test_configuration_controls_output_shape(self):
        for horizon in (1, 3, 5):
            with self.subTest(horizon=horizon):
                config = checkpoint_config(horizon)
                model = TerraLSTM(config).eval()
                with torch.no_grad():
                    logits = model(*model_inputs(config))
                self.assertEqual(logits.shape, (2, horizon, config["n_classes"]))
                self.assertTrue(torch.isfinite(logits).all())

    def test_year_indices_are_clamped_to_available_embeddings(self):
        config = checkpoint_config()
        model = TerraLSTM(config).eval()
        county, sector, _, features = model_inputs(config)
        with torch.no_grad():
            boundary = model(
                county, sector, torch.full((2,), config["n_years"] - 1), features
            )
            beyond_boundary = model(
                county, sector, torch.full((2,), config["n_years"] + 20), features
            )
        torch.testing.assert_close(boundary, beyond_boundary, rtol=0, atol=0)

    def test_training_updates_parameters(self):
        config = checkpoint_config()
        model = TerraLSTM(config).train()
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        original = model.input_proj.weight.detach().clone()
        targets = torch.tensor([[0, 1, 2], [1, 2, 3]])
        logits = model(*model_inputs(config))
        loss = torch.nn.functional.cross_entropy(
            logits.reshape(-1, config["n_classes"]), targets.reshape(-1)
        )
        loss.backward()
        for name, parameter in model.named_parameters():
            with self.subTest(parameter=name):
                self.assertIsNotNone(parameter.grad)
                self.assertTrue(torch.isfinite(parameter.grad).all())
        optimizer.step()
        self.assertFalse(torch.equal(original, model.input_proj.weight))

    def test_forecaster_loads_shared_model_from_checkpoint(self):
        config = checkpoint_config()
        original = TerraLSTM(config).eval()
        checkpoint = {"config": config, "model_state": original.state_dict()}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.pt"
            torch.save(checkpoint, path)
            with (
                patch.object(lstm_forecaster, "_model", None),
                patch.object(lstm_forecaster, "_pkg", None),
            ):
                loaded, package = lstm_forecaster._load(path)
                self.assertIsInstance(loaded, TerraLSTM)
                self.assertFalse(loaded.training)
                self.assertEqual(package["config"], config)
                self.assertEqual(list(loaded.state_dict()), list(original.state_dict()))
                with torch.no_grad():
                    torch.testing.assert_close(
                        loaded(*model_inputs(config)),
                        original(*model_inputs(config)),
                        rtol=0,
                        atol=0,
                    )

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is unavailable")
    def test_cuda_forward_keeps_year_indices_on_input_device(self):
        config = checkpoint_config()
        model = TerraLSTM(config).to("cuda").eval()
        with torch.no_grad():
            logits = model(*model_inputs(config, "cuda"))
        self.assertEqual(logits.device.type, "cuda")
        self.assertEqual(logits.shape, (2, config["forecast_horizon"], 4))


if __name__ == "__main__":
    unittest.main()

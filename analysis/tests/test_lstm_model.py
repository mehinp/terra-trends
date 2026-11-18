"""Model configuration, training, and checkpoint loading contracts."""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from terra_trends.pipeline import forecasting, training
from terra_trends.models.model import TerraLSTM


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

    def test_year_embedding_can_be_disabled(self):
        config = checkpoint_config() | {"year_emb_dim": 0}
        model = TerraLSTM(config).eval()
        self.assertIsNone(model.year_emb)
        county, sector, _, features = model_inputs(config)
        with torch.no_grad():
            early = model(county, sector, torch.zeros(2, dtype=torch.long), features)
            late = model(county, sector, torch.full((2,), 99), features)
        torch.testing.assert_close(early, late, rtol=0, atol=0)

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
                gradient = parameter.grad
                self.assertIsNotNone(gradient)
                assert gradient is not None
                self.assertTrue(torch.isfinite(gradient).all())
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
                patch.object(forecasting, "_model", None),
                patch.object(forecasting, "_pkg", None),
                patch.object(forecasting, "_model_path", None),
            ):
                loaded, package = forecasting._load(path)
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

    @unittest.skipUnless(torch.backends.mps.is_available(), "MPS is unavailable")
    def test_mps_forward_keeps_year_indices_on_input_device(self):
        config = checkpoint_config()
        model = TerraLSTM(config).to("mps").eval()
        with torch.no_grad():
            logits = model(*model_inputs(config, "mps"))
        self.assertEqual(logits.device.type, "mps")
        self.assertEqual(logits.shape, (2, config["forecast_horizon"], 4))


class SelectDeviceTests(unittest.TestCase):
    def select(self, cuda, mps, override=None):
        env = {"TERRA_DEVICE": override} if override else {}
        with (
            patch.dict("os.environ", env, clear=True),
            patch.object(torch.cuda, "is_available", return_value=cuda),
            patch.object(torch.backends.mps, "is_available", return_value=mps),
        ):
            return training.select_device().type

    def test_prefers_cuda_then_mps_then_cpu(self):
        self.assertEqual(self.select(cuda=True, mps=True), "cuda")
        self.assertEqual(self.select(cuda=False, mps=True), "mps")
        self.assertEqual(self.select(cuda=False, mps=False), "cpu")

    def test_env_override_wins(self):
        self.assertEqual(self.select(cuda=True, mps=True, override="cpu"), "cpu")


class CheckpointCacheTests(unittest.TestCase):
    def setUp(self):
        for name in ("_model", "_pkg", "_model_path"):
            self.enterContext(patch.object(forecasting, name, None))
        directory = self.enterContext(tempfile.TemporaryDirectory())
        self.directory = Path(directory)
        self.config = checkpoint_config()

    def save_checkpoint(self, filename, weight):
        model = TerraLSTM(self.config)
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.fill_(weight)
        path = self.directory / filename
        torch.save({"config": self.config, "model_state": model.state_dict()}, path)
        return path, model

    def test_equivalent_paths_reuse_model_without_loading_again(self):
        path, _ = self.save_checkpoint("model.pt", 0.1)
        model, package = forecasting._load(path)
        equivalent_path = path.parent / ".." / path.parent.name / path.name
        with patch.object(forecasting.torch, "load") as load:
            cached_model, cached_package = forecasting._load(str(equivalent_path))
        load.assert_not_called()
        self.assertIs(cached_model, model)
        self.assertIs(cached_package, package)

    def test_switching_paths_loads_requested_weights(self):
        first_path, _ = self.save_checkpoint("first.pt", 0.1)
        second_path, expected = self.save_checkpoint("second.pt", 0.2)
        first_model, first_package = forecasting._load(first_path)
        second_model, second_package = forecasting._load(second_path)
        self.assertIsNot(second_model, first_model)
        self.assertIsNot(second_package, first_package)
        self.assertEqual(forecasting._model_path, second_path.resolve())
        for name, tensor in expected.state_dict().items():
            torch.testing.assert_close(
                second_model.state_dict()[name], tensor, rtol=0, atol=0
            )
        reloaded_model, _ = forecasting._load(first_path)
        torch.testing.assert_close(
            reloaded_model.input_proj.weight,
            first_model.input_proj.weight,
            rtol=0,
            atol=0,
        )

    def test_failed_load_preserves_previous_cache(self):
        path, _ = self.save_checkpoint("valid.pt", 0.1)
        model, package = forecasting._load(path)
        invalid_path = self.directory / "invalid.pt"
        torch.save({"config": self.config, "model_state": {}}, invalid_path)
        for failed_path, error in (
            (self.directory / "missing.pt", FileNotFoundError),
            (invalid_path, RuntimeError),
        ):
            with self.subTest(path=failed_path):
                with self.assertRaises(error):
                    forecasting._load(failed_path)
                self.assertEqual(forecasting._model_path, path.resolve())
                cached_model, cached_package = forecasting._load(path)
                self.assertIs(cached_model, model)
                self.assertIs(cached_package, package)


if __name__ == "__main__":
    unittest.main()

"""Shared LSTM architecture for training and checkpoint-based forecasting."""

import torch
from torch import nn


class TerraLSTM(nn.Module):
    """Build the model using the existing checkpoint configuration keys."""

    def __init__(self, config: dict):
        super().__init__()
        self.sector_emb = nn.Embedding(config["n_sectors"], config["sector_emb_dim"])
        self.county_emb = nn.Embedding(config["n_counties"], config["county_emb_dim"])
        # Calendar-year embeddings cannot generalize to years never seen in
        # training, so new checkpoints set year_emb_dim to 0 and omit them.
        self.year_emb = (
            nn.Embedding(config["n_years"], config["year_emb_dim"])
            if config["year_emb_dim"] > 0
            else None
        )

        projection_input = (
            config["input_size"]
            + config["sector_emb_dim"]
            + config["county_emb_dim"]
            + config["year_emb_dim"]
        )
        self.input_proj = nn.Linear(projection_input, config["hidden_size"])
        self.lstm = nn.LSTM(
            input_size=config["hidden_size"],
            hidden_size=config["hidden_size"],
            num_layers=config["num_layers"],
            dropout=config["dropout"],
            batch_first=True,
        )
        self.dropout = nn.Dropout(config["dropout"])
        self.heads = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(config["hidden_size"], 64),
                    nn.ReLU(),
                    nn.Dropout(0.2),
                    nn.Linear(64, config["n_classes"]),
                )
                for _ in range(config["forecast_horizon"])
            ]
        )

    def encode(self, county_idx, sector_idx, year_idx, x_seq):
        """Final LSTM hidden state for each sample (the input to the heads)."""
        batch_size, sequence_length, _ = x_seq.shape
        sector_embedding = (
            self.sector_emb(sector_idx)
            .unsqueeze(1)
            .expand(batch_size, sequence_length, -1)
        )
        county_embedding = (
            self.county_emb(county_idx)
            .unsqueeze(1)
            .expand(batch_size, sequence_length, -1)
        )
        parts = [x_seq, sector_embedding, county_embedding]
        if self.year_emb is not None:
            year_range = year_idx.unsqueeze(1) + torch.arange(
                sequence_length, device=x_seq.device
            ).unsqueeze(0)
            year_range = year_range.clamp(0, self.year_emb.num_embeddings - 1)
            parts.append(self.year_emb(year_range))

        features = torch.cat(parts, dim=-1)
        features = torch.relu(self.input_proj(features))
        output, _ = self.lstm(features)
        return self.dropout(output[:, -1, :])

    def forward(self, county_idx, sector_idx, year_idx, x_seq):
        last = self.encode(county_idx, sector_idx, year_idx, x_seq)
        logits = [head(last) for head in self.heads]
        return torch.stack(logits, dim=1)

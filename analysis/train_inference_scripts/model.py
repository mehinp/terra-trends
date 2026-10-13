"""Shared LSTM architecture for training and checkpoint-based forecasting."""

import torch
from torch import nn


class TerraLSTM(nn.Module):
    """Build the model using the existing checkpoint configuration keys."""

    def __init__(self, config: dict):
        super().__init__()
        self.sector_emb = nn.Embedding(config["n_sectors"], config["sector_emb_dim"])
        self.county_emb = nn.Embedding(config["n_counties"], config["county_emb_dim"])
        self.year_emb = nn.Embedding(config["n_years"], config["year_emb_dim"])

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

    def forward(self, county_idx, sector_idx, year_idx, x_seq):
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
        year_range = year_idx.unsqueeze(1) + torch.arange(
            sequence_length, device=x_seq.device
        ).unsqueeze(0)
        year_range = year_range.clamp(0, self.year_emb.num_embeddings - 1)
        year_embedding = self.year_emb(year_range)

        features = torch.cat(
            [x_seq, sector_embedding, county_embedding, year_embedding], dim=-1
        )
        features = torch.relu(self.input_proj(features))
        output, _ = self.lstm(features)
        last = self.dropout(output[:, -1, :])
        logits = [head(last) for head in self.heads]
        return torch.stack(logits, dim=1)

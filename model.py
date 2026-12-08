
import numpy as np
import torch
import torch.nn as nn
from pathlib import Path


class TemperatureLSTM(nn.Module):
    def __init__(self):
        super().__init__()

        self.lstm = nn.LSTM(
            input_size=1,
            hidden_size=64,
            num_layers=2,
            batch_first=True,
            dropout=0.2
        )

        self.fc = nn.Linear(64, 7)

    def forward(self, x):
        output, (hidden, cell) = self.lstm(x)
        last_output = output[:, -1, :]
        return self.fc(last_output)


class Model:
    def __init__(self):
        self.device = torch.device("cpu")

        weights_path = (
            Path(__file__).parent
            / "best_temperature_model.pth"
        )

        checkpoint = torch.load(
            weights_path,
            map_location=self.device,
            weights_only=True
        )

        self.mean_temp = checkpoint["mean_temp"]
        self.std_temp = checkpoint["std_temp"]

        self.network = TemperatureLSTM().to(self.device)

        self.network.load_state_dict(
            checkpoint["model_state_dict"]
        )

        self.network.eval()

    def predict(self, x_test: np.ndarray) -> np.ndarray:
        x_test = np.asarray(x_test, dtype=np.float32)

        x_normalized = (
            x_test - self.mean_temp
        ) / self.std_temp

        x_tensor = torch.tensor(
            x_normalized,
            dtype=torch.float32
        ).unsqueeze(-1)

        with torch.no_grad():
            predictions = self.network(x_tensor).numpy()

        predictions = (
            predictions * self.std_temp + self.mean_temp
        )

        return predictions.astype(np.float32)

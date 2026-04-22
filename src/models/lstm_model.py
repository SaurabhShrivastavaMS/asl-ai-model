import torch
import torch.nn as nn


class ASLLSTM(nn.Module):

    def __init__(
        self,
        input_size=189,
        hidden_size=128,
        num_layers=2,
        num_classes=6
    ):
        super().__init__()

        # LSTM layers
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=0.2
        )

        # Classifier head
        self.fc1 = nn.Linear(hidden_size, 32)
        self.relu = nn.ReLU()

        self.fc2 = nn.Linear(32, num_classes)


    def forward(self, x):

        # x shape:
        # (batch_size, 30, 189)

        lstm_out, (hidden, cell) = self.lstm(x)

        # Use final hidden state
        x = hidden[-1]

        x = self.fc1(x)
        x = self.relu(x)

        x = self.fc2(x)

        return x
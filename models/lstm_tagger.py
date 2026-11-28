# First Candidate Model - Bidirectional LSTM tagger

import pandas as pd
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from neural_tagger import DEVICE, NeuralTagger


class BiLSTMTagger(NeuralTagger):

    def __init__(self, dataset: pd.DataFrame, excluded_fold: int = -1, embedding_dim: int = 100, hidden_dim: int = 256,
                 dropout_p: float = 0.4, lstm_layers: int = 2, **training_params):
        """training_params are passed to NeuralTagger (learning_rate, weight_decay, batch_size, warmup_steps, clip_norm, seed)"""
        super().__init__(dataset, excluded_fold, **training_params)
        self.model = BiLSTM(self.vocab.length(), self.vocab.tag_count(), embedding_dim, hidden_dim, dropout_p, lstm_layers).to(DEVICE)


class BiLSTM(nn.Module):

    def __init__(self, num_terms: int, num_tags: int, embedding_dim: int, hidden_dim: int, dropout_p: int = 0.5, lstm_layers: int = 2):
        super().__init__()
        self.embedding = nn.Embedding(num_terms, embedding_dim)
        self.dropout = nn.Dropout(dropout_p)
        self.lstm = nn.LSTM(embedding_dim, hidden_dim, num_layers=lstm_layers, bidirectional=True,
                            dropout=dropout_p if lstm_layers > 1 else 0.0, batch_first=True) # only applies between layers
        self.out = nn.Linear(2 * hidden_dim, num_tags)

    def forward(self, x: torch.tensor, lengths: torch.tensor):
        # 1. embed the input IDs
        embedded = self.embedding(x)
        # 2. dropout and prepare input for LSTM layer
        lstm_in = pack_padded_sequence(self.dropout(embedded), lengths, batch_first=True, enforce_sorted=False)
        # 3. run LSTM layer, unpack and dropout
        packed_lstm_out, _ = self.lstm(lstm_in)
        padded_lstm_out, _ = pad_packed_sequence(packed_lstm_out, batch_first=True, total_length=x.size(1))
        lstm_out = self.dropout(padded_lstm_out)
        # 4. run linear to get output tag probabilities
        network_out = self.out(lstm_out)
        return network_out

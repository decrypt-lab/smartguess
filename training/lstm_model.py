"""
training/lstm_model.py
Definición del modelo LSTM carácter a carácter para generación de contraseñas.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class PasswordLSTM(nn.Module):
    """
    LSTM carácter a carácter para generación de contraseñas.

    Arquitectura:
        Embedding(95+2, embed_dim)
        → LSTM(embed_dim, hidden_dim, num_layers, dropout)
        → Dropout
        → Linear(hidden_dim, 95+2)

    Vocabulary (97 tokens):
        índices 0–94  → 95 caracteres ASCII imprimibles (0x20–0x7E)
        índice  95    → BOS (begin-of-sequence)
        índice  96    → EOS (end-of-sequence)
    """

    CHARSET: list[str] = [chr(i) for i in range(0x20, 0x7F)]   # 95 chars
    VOCAB_SIZE: int    = len(CHARSET)                           # 95
    BOS_ID: int        = VOCAB_SIZE       # 95
    EOS_ID: int        = VOCAB_SIZE + 1   # 96
    PAD_ID: int        = EOS_ID           # reutilizamos EOS como padding

    # Mapas char ↔ índice
    char2idx: dict[str, int] = {c: i for i, c in enumerate(CHARSET)}
    idx2char: dict[int, str] = {i: c for i, c in enumerate(CHARSET)}

    def __init__(
        self,
        embed_dim:   int = 128,
        hidden_dim:  int = 256,
        num_layers:  int = 2,
        dropout:     float = 0.3,
    ) -> None:
        super().__init__()
        total_vocab = self.VOCAB_SIZE + 2   # + BOS + EOS

        self.embed   = nn.Embedding(total_vocab, embed_dim, padding_idx=self.PAD_ID)
        self.lstm    = nn.LSTM(
            embed_dim, hidden_dim, num_layers,
            batch_first=True, dropout=dropout if num_layers > 1 else 0.0,
        )
        self.dropout = nn.Dropout(dropout)
        self.fc      = nn.Linear(hidden_dim, total_vocab)

        self._hidden_dim  = hidden_dim
        self._num_layers  = num_layers

    def forward(
        self,
        x: torch.Tensor,
        hidden: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        """
        Args:
            x:      (batch, seq_len) — índices de tokens
            hidden: estado LSTM inicial; None = zeros

        Returns:
            logits: (batch, seq_len, vocab_size)
            hidden: nuevo estado LSTM
        """
        emb    = self.embed(x)                      # (B, T, E)
        out, hidden = self.lstm(emb, hidden)        # (B, T, H)
        logits = self.fc(self.dropout(out))         # (B, T, V)
        return logits, hidden

    @classmethod
    def encode(cls, password: str) -> list[int]:
        """Convierte contraseña en lista de índices (con BOS y EOS)."""
        return [cls.BOS_ID] + [cls.char2idx[c] for c in password if c in cls.char2idx] + [cls.EOS_ID]

    @classmethod
    def decode(cls, indices: list[int]) -> str:
        """Convierte lista de índices en contraseña (excluye BOS/EOS)."""
        return "".join(cls.idx2char[i] for i in indices if i in cls.idx2char)

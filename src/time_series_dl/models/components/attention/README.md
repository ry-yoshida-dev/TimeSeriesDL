# attention

## Overview

Building blocks of the attention-based models: multi-head attention around a pluggable attention mechanism (full,
ProbSparse, auto-correlation or Fourier-enhanced), and the token and position embeddings of the values.

## Components

| Component | Description |
| --------- | ----------- |
| [attention_mechanism.py](./attention_mechanism.py) | `AttentionMechanism`: mixing of the values within each head. |
| [attention_mechanisms/](./attention_mechanisms/README.md) | Implementations of `AttentionMechanism`. |
| [fourier_mode_selection.py](./fourier_mode_selection.py) | `FourierModeSelection`: random or lowest frequencies of the Fourier mechanisms. |
| [multi_head_attention.py](./multi_head_attention.py) | `MultiHeadAttention`: head projections around a mechanism. |
| [positional_encoding.py](./positional_encoding.py) | `SinusoidalPositionalEncoding`: fixed position encoding of the Transformer. |
| [value_embedding.py](./value_embedding.py) | `ValueEmbedding`: convolutional token embedding with position encoding. |

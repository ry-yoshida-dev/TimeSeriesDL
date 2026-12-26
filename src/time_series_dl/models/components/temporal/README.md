# temporal

## Overview

Operations along the time axis of a feature sequence, shared by several model families.

## Components

| Component | Description |
| --------- | ----------- |
| [pooling.py](./pooling.py) | `TemporalPooling`: mean, max, last step or flattening of a feature sequence. |
| [linear.py](./linear.py) | `TemporalLinear`: linear map along time, shared or individual per channel. |
| [decomposition.py](./decomposition.py) | `SeriesDecomposition`: moving-average trend and seasonal remainder. |

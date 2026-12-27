# mask_samplers

## Overview

Implementations of `MaskSampler`, which draws the values that masked modeling hides.

## Components

| Component | Description |
| --------- | ----------- |
| [geometric.py](./geometric.py) | `GeometricMaskSampler`: hidden segments of geometric length in each channel (TST, SimMTM). |
| [patch.py](./patch.py) | `PatchMaskSampler`: a fixed fraction of the non-overlapping patches of each channel (PatchTST). |

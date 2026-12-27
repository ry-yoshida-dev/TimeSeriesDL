# masked_modeling

## Overview

Building blocks of masked-modeling pretraining (TST, PatchTST, SimMTM): the random masks of hidden values and the
decoder that reconstructs values from encoder features.

## Components

| Component | Description |
| --------- | ----------- |
| [mask_sampler.py](./mask_sampler.py) | `MaskSampler`: draws the hidden values of a batch. |
| [masking_method.py](./masking_method.py) | `MaskingMethod`: the mask samplers by config value. |
| [masking_config.py](./masking_config.py) | `MaskingConfig`: a masking method and its parameters as written in a config section. |
| [mask_samplers/](./mask_samplers/README.md) | Samplers of geometric-segment and patch masks. |
| [sequence_decoder.py](./sequence_decoder.py) | `SequenceDecoder`: feature sequence linearly mapped back to the values. |

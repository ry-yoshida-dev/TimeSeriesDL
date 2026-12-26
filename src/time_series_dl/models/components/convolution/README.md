# convolution

## Overview

Length-keeping 1D convolutions of the convolutional classifiers.

## Components

| Component | Description |
| --------- | ----------- |
| [same_length.py](./same_length.py) | `SameLengthConvolution`: 1D convolution that keeps the length, also for even kernels. |
| [block.py](./block.py) | `ConvolutionBlock`: length-keeping convolution, batch normalization and optional ReLU. |

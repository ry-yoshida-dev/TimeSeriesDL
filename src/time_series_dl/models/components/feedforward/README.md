# feedforward

## Overview

Fully connected layers and their activations, shared by the MLP models and the feed-forward networks of other
families.

## Components

| Component | Description |
| --------- | ----------- |
| [activation.py](./activation.py) | `Activation`: ReLU, GELU, SiLU or tanh. |
| [multilayer_perceptron.py](./multilayer_perceptron.py) | `MultilayerPerceptron`: fully connected layers over the last dimension. |

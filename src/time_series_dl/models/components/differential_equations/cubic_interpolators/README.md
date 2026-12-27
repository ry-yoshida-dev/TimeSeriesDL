# cubic_interpolators

## Overview

Implementations of `CubicInterpolator`, which fit the control paths of neural controlled differential equations.

## Components

| Component | Description |
| --------- | ----------- |
| [natural.py](./natural.py) | `NaturalCubicInterpolator`: natural cubic spline, twice continuously differentiable. |
| [hermite.py](./hermite.py) | `HermiteCubicInterpolator`: Hermite cubic with backward differences, causal. |

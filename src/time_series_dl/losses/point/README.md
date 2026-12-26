# point

## Overview

Point losses (MSE, MAE, Huber, log-cosh, Charbonnier, MAPE, sMAPE, MSLE, pinball) of regression, imputation, anomaly
detection and point forecasts.

## Components

| Component | Description |
| --------- | ----------- |
| [method.py](./method.py) | `PointLossMethod`: the point losses by config value. |
| [config.py](./config.py) | `PointLossConfig`: a point loss and its parameters as written in a config section. |

# config

## Overview

Ready-made YAML sections with every parameter at its default (the paper's settings where the model's README gives
them). Each file builds its settings class through DictConfigHandler or DataclassInitializer; copy a section into an
application config and edit it, or leave a parameter out to keep its default.

## Components

| Component | Description |
| --------- | ----------- |
| [models/](./models) | One `ModelSettings` section per `ModelArchitecture` value, grouped by the families of [models/architectures](../models/architectures/README.md). |
| [tasks/](./tasks) | One settings section per task, at the path of the task's package under [tasks](../tasks/README.md), with a reference model. |

## Examples

```python
from importlib.resources import files

from dictconfig_handler import DictConfigHandler
from omegaconf import OmegaConf

from time_series_dl.tasks.forecasting import ForecasterSettings

preset = files("time_series_dl") / "config" / "tasks" / "forecasting.yaml"
config = OmegaConf.create({"forecaster": OmegaConf.create(preset.read_text())})
forecaster = DictConfigHandler(config).build_dataclass(ForecasterSettings, "forecaster").build()
```

```yaml
model:
  architecture: patch_tst
  parameters:
    patch_length: 16
    stride: 8
window:
  input_length: 336
  horizon: 96
objective:
  method: quantile
  parameters:
    quantiles: [0.1, 0.5, 0.9]
scaling:
  method: robust
  parameters:
    lower_percentile: 10.0
    upper_percentile: 90.0
```

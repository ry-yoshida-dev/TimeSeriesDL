# native

## Overview

Native scoring: models that build an `AnomalyScoringNetwork`, such as the Anomaly Transformer, DCdetector, TranAD
and USAD, train with their own objective and score with their own criterion.

## Components

| Component | Description |
| --------- | ----------- |
| [anomaly_scoring_step_builder.py](./anomaly_scoring_step_builder.py) | `NativeScoringStepBuilder`: builds the model's anomaly scoring network. |

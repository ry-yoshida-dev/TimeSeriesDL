# protocols

## Overview

Structural types that tasks require of model parameters: one builder method per kind of network. A model supports a
task exactly when it has the builder, so the type checker rejects unsupported combinations.

## Components

| Component | Description |
| --------- | ----------- |
| [forecast_network_builder.py](./forecast_network_builder.py) | `ForecastNetworkBuilder`: builds a `ForecastNetwork`. |
| [covariate_forecast_network_builder.py](./covariate_forecast_network_builder.py) | `CovariateForecastNetworkBuilder`: also builds a `CovariateForecastNetwork` that reads covariates natively. |
| [reconstruction_network_builder.py](./reconstruction_network_builder.py) | `ReconstructionNetworkBuilder`: builds a `ReconstructionNetwork`. |
| [masked_reconstruction_network_builder.py](./masked_reconstruction_network_builder.py) | `MaskedReconstructionNetworkBuilder`: builds a `MaskedReconstructionNetwork`, for imputation. |
| [pretraining_network_builder.py](./pretraining_network_builder.py) | `PretrainingNetworkBuilder`: builds a `PretrainingNetwork`, for representation learning. |
| [sequence_encoder_builder.py](./sequence_encoder_builder.py) | `SequenceEncoderBuilder`: builds a `SequenceEncoder` that pretraining methods wrap. |
| [anomaly_scoring_network_builder.py](./anomaly_scoring_network_builder.py) | `AnomalyScoringNetworkBuilder`: builds an `AnomalyScoringNetwork`, for anomaly detection. |
| [irregular_summary_network_builder.py](./irregular_summary_network_builder.py) | `IrregularSummaryNetworkBuilder`: builds an `IrregularSummaryNetwork`. |
| [irregular_interpolation_network_builder.py](./irregular_interpolation_network_builder.py) | `IrregularInterpolationNetworkBuilder`: builds an `IrregularInterpolationNetwork`. |
| [generative_forecast_network_builder.py](./generative_forecast_network_builder.py) | `GenerativeForecastNetworkBuilder`: builds a `GenerativeForecastNetwork`. |
| [published_weights_parameters.py](./published_weights_parameters.py) | `PublishedWeightsParameters`: names published pretrained weights and can drop them before a checkpoint is restored. |
| [zero_shot_forecast_network_builder.py](./zero_shot_forecast_network_builder.py) | `ZeroShotForecastNetworkBuilder`: forecasts with its published weights without training. |
| [sequence_generation_network_builder.py](./sequence_generation_network_builder.py) | `SequenceGenerationNetworkBuilder`: builds a `SequenceGenerationNetwork`, for generation. |
| [summary_network_builder.py](./summary_network_builder.py) | `SummaryNetworkBuilder`: builds a `SummaryNetwork`. |

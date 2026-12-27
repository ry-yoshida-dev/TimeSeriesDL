# TimeSeriesDL

## Overview

TimeSeriesDL (`time_series_dl`) puts 89 deep learning models for time series behind one PyTorch interface per task.
Each task is built from a settings dataclass whose fields are the sections of a YAML config: the model is an
architecture with its parameters, and losses, objectives, scalings and scoring methods are each a method with its
parameters, so models are swapped by changing one value, and a model that does not support the task is rejected
when the settings are created. Training (optimizer, schedule, early
stopping, device) and saving to files that load without pickle are shared by every task. Losses come from
[DeepLearningLoss](https://github.com/ry-yoshida-dev/DeepLearningLoss): a point loss (MSE, MAE, Huber, log-cosh,
Charbonnier, pinball, MAPE, sMAPE, MSLE) trains the tasks that predict values, and a classification loss
(cross-entropy, focal, generalized cross-entropy, hinge, Poly-1) trains classification. Presets of every model and
task with all parameters at their defaults are in [src/time_series_dl/config/](src/time_series_dl/config/README.md).

| Task | Interface | Input → output | Models |
| ---- | --------- | -------------- | ------ |
| Forecasting | `Forecaster` | series → point, quantile, parametric, multivariate low-rank Gaussian or sample-path forecasts of the next horizon, with conformal intervals | 71 |
| Classification | `SequenceClassifier` | (N, L, C) sequences → class | 46 |
| Regression | `SequenceRegressor` | (N, L, C) sequences → one or more values | 46 |
| Imputation | `Imputer` | sequences with NaN → filled sequences | 46 |
| Anomaly detection | `AnomalyDetector` | series → anomaly score of every time step | 70 |
| Irregular classification | `IrregularSequenceClassifier` | irregularly sampled sequences → class | 4 |
| Irregular regression | `IrregularSequenceRegressor` | irregularly sampled sequences → one or more values | 4 |
| Irregular interpolation | `IrregularInterpolator` | irregularly sampled sequences → values at query times | 2 |
| Generation | `SequenceGenerator` | sequences → synthetic sequences, with fidelity and usefulness metrics | 2 |
| Representation learning | `RepresentationLearner` | unlabeled sequences → pretrained encoder and representations | 4 |

The models span linear and MLP forecasters (DLinear, RLinear, FITS, SparseTSF, CycleNet, TSMixer, TiDE, TimeMixer,
TimeMixer++, FreTS, Koopa, N-BEATS, N-HiTS), recurrent networks (LSTM/GRU, SegRNN, DeepAR, xLSTM, xLSTMTime,
minGRU/minLSTM, LSTNet), convolutional networks and classifiers (FCN, ResNet, InceptionTime, LITE, TCN, TimesNet,
MICN, ModernTCN, ROCKET, MiniRocket, MultiRocket), Transformers (Transformer, Informer, Autoformer, FEDformer,
Pyraformer, ETSformer, Non-stationary Transformer, Crossformer, PatchTST, iTransformer, TimeXer, TST, ConvTran,
Temporal Fusion Transformer), state space models (HiPPO-RNN, LMU, S4, S4D, S5, LRU, Mamba, Mamba-2, S-Mamba, FiLM)
graph neural networks over the channels (MTGNN, Graph WaveNet, AGCRN, StemGNN, FourierGNN), imputation models that read the
missing-value mask (SAITS, BRITS, GRU-D), anomaly detectors with their own objectives (Anomaly Transformer,
DCdetector, TranAD, USAD), self-supervised pretraining (TS2Vec, TS-TCC, SimMTM, masked
reconstruction) whose encoders transfer to the other tasks, continuous-time models of irregularly sampled
sequences (mTAN, Neural CDE, ODE-RNN, Latent ODE), and generators of synthetic sequences (TimeGAN, Diffusion-TS). Foundation models (Chronos,
Chronos-Bolt, TimesFM, Moirai, MOMENT, Timer, TTM) load their published weights to forecast zero-shot or to be
fine-tuned. Generative forecasters (TimeGrad, CSDI, Chronos, Moirai) draw sample paths, and conformal prediction calibrates the intervals of any forecaster. Forecasts
accept known-future and static covariates with every forecasting model. Which model supports which task is listed in
[src/time_series_dl/models/](src/time_series_dl/models/README.md). Classification and regression metrics are the
types of [ClassReg](https://github.com/ry-yoshida-dev/ClassReg), and scaling comes from
[DataScaler](https://github.com/ry-yoshida-dev/DataScaler).

## Installation

```bash
uv sync
```

The foundation models download their published weights from the Hugging Face Hub through an optional extra:

```bash
uv sync --extra pretrained  # or: pip install "time-series-dl[pretrained]"
```

## Usage

Forecast the next 24 steps of channel 0 from the last 96 steps, with prediction intervals:

```python
from time_series_dl import TrainingSettings
from time_series_dl.models import ModelArchitecture, ModelSettings
from time_series_dl.tasks.forecasting import (
    ForecasterSettings,
    ForecastObjectiveConfig,
    ForecastObjectiveMethod,
    ForecastWindowSettings,
)

forecaster = ForecasterSettings(
    model=ModelSettings(ModelArchitecture.PATCH_TST),
    window=ForecastWindowSettings(input_length=96, horizon=24),
    objective=ForecastObjectiveConfig(ForecastObjectiveMethod.QUANTILE, {"quantiles": [0.1, 0.5, 0.9]}),
    target_channels=(0,),
    training=TrainingSettings(max_epochs=50),
).build()
forecaster.fit(train_series, validation_series)  # arrays of shape (length, channels)
prediction = forecaster.forecast(recent_series)
print(prediction.point, prediction.get_quantile(0.9))
print(forecaster.evaluate(test_series).mae)
```

The same settings build from a YAML section, such as a preset of
[src/time_series_dl/config/](src/time_series_dl/config/README.md), through
[DictConfigHandler](https://github.com/ry-yoshida-dev/DictConfigHandler) or DataclassInitializer; built parameters
become settings with `ModelSettings.from_parameters`:

```python
from dictconfig_handler import DictConfigHandler
from omegaconf import OmegaConf

from time_series_dl.models import ModelSettings, PatchTSTParameters

config = OmegaConf.load("forecaster.yaml")  # {forecaster: {model: {architecture: patch_tst}, window: ...}}
forecaster = DictConfigHandler(config).build_dataclass(ForecasterSettings, "forecaster").build()
model = ModelSettings.from_parameters(PatchTSTParameters(patch_length=24, stride=12))
```

Add known-future covariates (calendar features, planned promotions) and static features of each series; the known
covariates passed to `forecast` extend `horizon` steps past the series. TiDE, DeepAR and the Temporal Fusion
Transformer read them natively, and every other forecasting model through a generic adapter:

```python
import numpy as np

from time_series_dl.models import ModelArchitecture, ModelSettings
from time_series_dl.tasks.forecasting import (
    CalendarFeatureExtractor,
    ForecasterSettings,
    ForecastWindowSettings,
    SeriesCovariates,
)

known = np.concatenate([CalendarFeatureExtractor().compute(timestamps), promotions], axis=1)  # (length + 24, 5)
forecaster = ForecasterSettings(
    model=ModelSettings(ModelArchitecture.TIDE), window=ForecastWindowSettings(input_length=96, horizon=24)
).build()
forecaster.fit(sales, covariates=SeriesCovariates(known=known[:-24], static_categories=np.array([store_id])))
prediction = forecaster.forecast(sales, SeriesCovariates(known=known, static_categories=np.array([store_id])))
```

Draw sample paths with a diffusion model, measure them by CRPS, and calibrate 90% intervals on held-out series with
conformal prediction:

```python
from time_series_dl.models import ModelArchitecture, ModelSettings
from time_series_dl.tasks.forecasting import (
    ConformalSettings,
    ForecasterSettings,
    ForecastObjectiveConfig,
    ForecastObjectiveMethod,
    ForecastWindowSettings,
)

forecaster = ForecasterSettings(
    model=ModelSettings(ModelArchitecture.CSDI),
    window=ForecastWindowSettings(input_length=96, horizon=24),
    objective=ForecastObjectiveConfig(ForecastObjectiveMethod.SAMPLE),
).build()
forecaster.fit(train_series)
prediction = forecaster.forecast(recent_series, num_samples=100)  # prediction.samples: (1, 100, 24, channels)
print(forecaster.evaluate(test_series).crps)
conformal = ConformalSettings(coverage_levels=(0.9,)).build(forecaster)
conformal.calibrate(calibration_series)
interval = conformal.forecast(recent_series)  # interval.get_quantile(0.05), interval.get_quantile(0.95)
```

Forecast zero-shot with a foundation model's published weights, then fine-tune it; these models scale each window
themselves, so the task's scaling is turned off:

```python
from data_scaler import ScalingMethod, ScalingMethodConfig

from time_series_dl.models import ChronosBoltParameters, ChronosBoltSize, ModelSettings
from time_series_dl.tasks.forecasting import (
    ForecasterSettings,
    ForecastObjectiveConfig,
    ForecastObjectiveMethod,
    ForecastWindowSettings,
)

model = ChronosBoltParameters.pretrained(ChronosBoltSize.SMALL)
forecaster = ForecasterSettings(
    model=ModelSettings.from_parameters(model),
    window=ForecastWindowSettings(input_length=512, horizon=64),
    objective=ForecastObjectiveConfig(ForecastObjectiveMethod.QUANTILE, {"quantiles": list(model.quantile_levels)}),
    scaling=ScalingMethodConfig(ScalingMethod.NONE),
    is_instance_normalized=False,
).build()
forecaster.prepare_zero_shot(series)  # downloads the weights once; no training
prediction = forecaster.forecast(series)
forecaster.fit(train_series)  # fine-tunes from the published weights
```

Save the fitted forecaster and load it back, on another device if needed; every task has the same `save` and `load`:

```python
from pathlib import Path

from time_series_dl import Device
from time_series_dl.tasks.forecasting import Forecaster

forecaster.save(Path("forecaster.pt"))
restored = Forecaster.load(Path("forecaster.pt"), device=Device.CPU)
prediction = restored.forecast(recent_series)
```

Classify sequences, or regress values from them, with the same models:

```python
from deep_learning_loss import PointLossConfig, PointLossMethod
from time_series_dl.models import ModelArchitecture, ModelSettings
from time_series_dl.tasks.classification import ClassifierSettings
from time_series_dl.tasks.regression import RegressorSettings

inception_time = ModelSettings(ModelArchitecture.INCEPTION_TIME)
classifier = ClassifierSettings(model=inception_time).build()
classifier.fit(X_train, y_train, validation=(X_valid, y_valid))  # X: (N, L, C)
print(classifier.evaluate(X_test, y_test).macro_f1)

regressor = RegressorSettings(model=inception_time, loss=PointLossConfig(PointLossMethod.HUBER, {"delta": 0.5})).build()
regressor.fit(X_train, targets_train)
```

Impute missing values and detect anomalies:

```python
from deep_learning_loss import PointLossConfig, PointLossMethod
from time_series_dl.models import ModelArchitecture, ModelSettings
from time_series_dl.tasks.anomaly_detection import AnomalyDetectorSettings
from time_series_dl.tasks.imputation import ImputerSettings

imputer = ImputerSettings(
    model=ModelSettings(ModelArchitecture.SAITS), loss=PointLossConfig(PointLossMethod.MAE), mask_ratio=0.2
).build()
imputer.fit(windows_with_nan)
filled = imputer.impute(windows_with_nan)

detector = AnomalyDetectorSettings(model=ModelSettings(ModelArchitecture.RNN), window_length=64).build()
detector.fit(normal_series)
is_anomalous = detector.detect(test_series)
```

Detect anomalies with a model's own objective, or score any forecasting model by its forecast errors; metrics include
range-based F1 and, for comparison with papers only, point-adjusted F1:

```python
from data_scaler import ScalingMethod, ScalingMethodConfig

from time_series_dl.models import ModelArchitecture, ModelSettings
from time_series_dl.tasks.anomaly_detection import AnomalyDetectorSettings, AnomalyScoringConfig, AnomalyScoringMethod

detector = AnomalyDetectorSettings(
    model=ModelSettings(ModelArchitecture.USAD), window_length=12, scaling=ScalingMethodConfig(ScalingMethod.MIN_MAX)
).build()
detector.fit(normal_series)
metrics = detector.evaluate(test_series, labels)
print(metrics.f1, metrics.range_f1, metrics.point_adjusted_f1)
forecast_detector = AnomalyDetectorSettings(
    model=ModelSettings(ModelArchitecture.DLINEAR),
    window_length=96,
    scoring=AnomalyScoringConfig(AnomalyScoringMethod.FORECAST_ERROR),
).build()
```

Pretrain an encoder on unlabeled sequences, then train a linear probe on its frozen representations:

```python
from pathlib import Path

from time_series_dl.models import ModelArchitecture, ModelSettings, PretrainedEncoderParameters
from time_series_dl.tasks.classification import ClassifierSettings
from time_series_dl.tasks.representation_learning import RepresentationLearnerSettings

learner = RepresentationLearnerSettings(model=ModelSettings(ModelArchitecture.TS2VEC)).build()
learner.fit(unlabeled)  # (N, L, C) sequences without labels
representations = learner.encode(X_train)  # (N, 320)
learner.save(Path("ts2vec.pt"))

encoder = PretrainedEncoderParameters(checkpoint_path="ts2vec.pt", is_encoder_frozen=True)
probe = ClassifierSettings(model=ModelSettings.from_parameters(encoder)).build()
probe.fit(X_train, y_train)
```

Classify irregularly sampled records, such as ICU stays, and interpolate them at query times:

```python
import numpy as np

from time_series_dl.data import IrregularSequenceCollection, QueryTimes
from time_series_dl.models import ModelArchitecture, ModelSettings
from time_series_dl.tasks.irregular.classification import IrregularClassifierSettings
from time_series_dl.tasks.irregular.interpolation import IrregularInterpolatorSettings

# times: hours since admission per record; values: (length, channels) per record, NaN where unmeasured.
records = IrregularSequenceCollection.from_arrays(times, values)
classifier = IrregularClassifierSettings(model=ModelSettings(ModelArchitecture.MTAN), is_class_balanced=True).build()
classifier.fit(records, mortality)

interpolator = IrregularInterpolatorSettings(model=ModelSettings(ModelArchitecture.LATENT_ODE)).build()
interpolator.fit(records)
hourly = interpolator.predict(records, QueryTimes.from_arrays([np.arange(48.0)] * records.num_sequences))
```

Generate synthetic sequences that resemble a series, and measure how well they do:

```python
from time_series_dl.models import ModelArchitecture, ModelSettings
from time_series_dl.tasks.generation import GeneratorSettings

generator = GeneratorSettings(model=ModelSettings(ModelArchitecture.TIME_GAN), window_length=24).build()
generator.fit_series(series)
synthetic = generator.generate(1000, random_seed=0)  # (1000, 24, channels) in the original scale
metrics = generator.evaluate(real_windows)  # discriminative and predictive scores, distribution distances
```

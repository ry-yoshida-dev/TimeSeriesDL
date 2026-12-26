from __future__ import annotations

from dataclasses import dataclass, field
from typing import override

from dataclass_initializer import DataclassInitializer
from parameter_validator import ParameterValidator

from ..interfaces import (
    AnomalyScoringModel,
    EncodingModel,
    ForecastingModel,
    IrregularInterpolationModel,
    IrregularSummaryModel,
    MaskedReconstructionModel,
    PretrainingModel,
    ReconstructionModel,
    SequenceGenerationModel,
    SummaryModel,
)
from .architecture import ModelArchitecture, ModelParameters


@dataclass(frozen=True, eq=False)
class ModelSettings:
    """
    Architecture and parameters of a model, as written in a config section.

    Builds from a section such as ``{architecture: patch_tst, parameters: {patch_length: 16}}`` through
    DataclassInitializer or DictConfigHandler; the YAML presets in this package's ``config/models`` are such sections.
    The parameters are checked when the settings are created, and two settings are equal when they build equal
    parameters.

    Attributes
    ----------
    architecture : ModelArchitecture
        Model family, written by value.
    parameters : dict[str, object | None]
        Fields of the parameters class of ``architecture``; fields left out keep their defaults.

    Raises
    ------
    TypeError
        If a parameter has the wrong type.
    ValueError
        If a parameter is not a field of the parameters class, is not a member of its enum, or the parameters class
        rejects a value.
    """

    architecture: ModelArchitecture
    parameters: dict[str, object | None] = field(default_factory=dict[str, object | None])

    def __post_init__(self) -> None:
        ParameterValidator.require_instances(ModelArchitecture, architecture=self.architecture)
        _ = self.build()

    @override
    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ModelSettings):
            return NotImplemented
        return self.build() == other.build()

    @override
    def __hash__(self) -> int:
        return hash(self.build())

    @staticmethod
    def from_parameters(parameters: object) -> ModelSettings:
        """
        Describe built parameters as settings, such as to place them in a task's settings.

        Parameters
        ----------
        parameters : object
            The parameters of an architecture, such as ``PatchTSTParameters(patch_length=24)``; typed as any object so
            that values typed by a task protocol, such as ``ForecastingModel``, are accepted.

        Returns
        -------
        ModelSettings
            Settings that build parameters equal to ``parameters``.

        Raises
        ------
        TypeError
            If ``parameters`` is not the parameters class of an architecture.
        """
        # Imported here: persistence depends on the models package.
        from ...persistence.settings_codec import SettingsCodec

        for architecture in ModelArchitecture:
            if type(parameters) is architecture.parameters_type:
                encoded: object = SettingsCodec.encode(parameters)
                assert isinstance(encoded, dict)
                return ModelSettings(architecture, dict(encoded))
        raise TypeError(f"{type(parameters).__name__} is not the parameters class of a model architecture.")

    def build(self) -> ModelParameters:
        """
        Build the parameters of ``architecture``.

        Returns
        -------
        ModelParameters
            The parameters, such as ``PatchTSTParameters``.
        """
        return DataclassInitializer.build(self.architecture.parameters_type, self.parameters)

    def build_encoding_model(self) -> EncodingModel:
        """
        Build the parameters of a model whose encoder a pretraining method trains.

        Returns
        -------
        EncodingModel
            The parameters.

        Raises
        ------
        ValueError
            If ``architecture`` builds no encoder.
        """
        parameters: ModelParameters = self.build()
        if not isinstance(parameters, EncodingModel):
            raise ValueError(f"{self.architecture} builds no encoder.")
        return parameters

    def build_forecasting_model(self) -> ForecastingModel:
        """
        Build the parameters for ``ForecasterSettings``.

        Returns
        -------
        ForecastingModel
            The parameters.

        Raises
        ------
        ValueError
            If ``architecture`` does not support forecasting.
        """
        parameters: ModelParameters = self.build()
        if not isinstance(parameters, ForecastingModel):
            raise ValueError(f"{self.architecture} does not support forecasting.")
        return parameters

    def build_summary_model(self) -> SummaryModel:
        """
        Build the parameters for ``ClassifierSettings`` or ``RegressorSettings``.

        Returns
        -------
        SummaryModel
            The parameters.

        Raises
        ------
        ValueError
            If ``architecture`` does not support classification and regression.
        """
        parameters: ModelParameters = self.build()
        if not isinstance(parameters, SummaryModel):
            raise ValueError(f"{self.architecture} does not support classification or regression.")
        return parameters

    def build_reconstruction_model(self) -> ReconstructionModel:
        """
        Build the parameters of a reconstruction model, for ``AnomalyDetectorSettings`` or ``ImputerSettings``.

        Returns
        -------
        ReconstructionModel
            The parameters.

        Raises
        ------
        ValueError
            If ``architecture`` does not support imputation and anomaly detection.
        """
        parameters: ModelParameters = self.build()
        if not isinstance(parameters, ReconstructionModel):
            raise ValueError(f"{self.architecture} does not support imputation or anomaly detection.")
        return parameters

    def build_imputation_model(self) -> ReconstructionModel | MaskedReconstructionModel:
        """
        Build the parameters for ``ImputerSettings``, preferring a mask-aware network when the model has one.

        Returns
        -------
        ReconstructionModel | MaskedReconstructionModel
            The parameters.

        Raises
        ------
        ValueError
            If ``architecture`` does not support imputation.
        """
        parameters: ModelParameters = self.build()
        if isinstance(parameters, MaskedReconstructionModel):
            return parameters
        if isinstance(parameters, ReconstructionModel):
            return parameters
        raise ValueError(f"{self.architecture} does not support imputation.")

    def build_pretraining_model(self) -> PretrainingModel:
        """
        Build the parameters for ``RepresentationLearnerSettings``.

        Returns
        -------
        PretrainingModel
            The parameters.

        Raises
        ------
        ValueError
            If ``architecture`` has no self-supervised pretraining method.
        """
        parameters: ModelParameters = self.build()
        if not isinstance(parameters, PretrainingModel):
            raise ValueError(f"{self.architecture} does not support self-supervised pretraining.")
        return parameters

    def build_anomaly_detection_model(self) -> ReconstructionModel | ForecastingModel | AnomalyScoringModel:
        """
        Build the parameters for ``AnomalyDetectorSettings``, preferring the model's own anomaly score.

        Returns
        -------
        ReconstructionModel | ForecastingModel | AnomalyScoringModel
            The parameters; the detector scores by the model's own score, the reconstruction error or the forecast
            error, in that order of preference.

        Raises
        ------
        ValueError
            If ``architecture`` supports no anomaly scoring.
        """
        parameters: ModelParameters = self.build()
        if isinstance(parameters, AnomalyScoringModel):
            return parameters
        if isinstance(parameters, ReconstructionModel):
            return parameters
        if isinstance(parameters, ForecastingModel):
            return parameters
        raise ValueError(f"{self.architecture} does not support anomaly detection.")

    def build_irregular_summary_model(self) -> IrregularSummaryModel:
        """
        Build the parameters for ``IrregularClassifierSettings`` or ``IrregularRegressorSettings``.

        Returns
        -------
        IrregularSummaryModel
            The parameters.

        Raises
        ------
        ValueError
            If ``architecture`` does not classify or regress irregularly sampled sequences.
        """
        parameters: ModelParameters = self.build()
        if not isinstance(parameters, IrregularSummaryModel):
            raise ValueError(f"{self.architecture} does not support irregular classification or regression.")
        return parameters

    def build_irregular_interpolation_model(self) -> IrregularInterpolationModel:
        """
        Build the parameters for ``IrregularInterpolatorSettings``.

        Returns
        -------
        IrregularInterpolationModel
            The parameters.

        Raises
        ------
        ValueError
            If ``architecture`` does not interpolate irregularly sampled sequences.
        """
        parameters: ModelParameters = self.build()
        if not isinstance(parameters, IrregularInterpolationModel):
            raise ValueError(f"{self.architecture} does not support irregular interpolation.")
        return parameters

    def build_sequence_generation_model(self) -> SequenceGenerationModel:
        """
        Build the parameters for ``GeneratorSettings``.

        Returns
        -------
        SequenceGenerationModel
            The parameters.

        Raises
        ------
        ValueError
            If ``architecture`` does not generate sequences.
        """
        parameters: ModelParameters = self.build()
        if not isinstance(parameters, SequenceGenerationModel):
            raise ValueError(f"{self.architecture} does not support generation.")
        return parameters

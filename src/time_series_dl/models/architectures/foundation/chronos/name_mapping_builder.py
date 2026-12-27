from ....components.pretrained import NameRule, ParameterNameMapping
from ....components.t5 import T5NameRuleBuilder


class ChronosNameMappingBuilder:
    """
    Builds the mapping of the published Chronos parameter names (``T5ForConditionalGeneration`` of ``transformers``) in
    terms of ``ChronosForecastNetwork``.
    """

    @staticmethod
    def build() -> ParameterNameMapping:
        """
        Get the translation of the published names.

        Returns
        -------
        ParameterNameMapping
            Renamings of the shared token embedding and both T5 stacks. The output layer is tied to the shared
            embedding in every published checkpoint, so the copies that some exports contain (``lm_head`` and the
            stacks' ``embed_tokens``) are ignored.
        """
        return ParameterNameMapping(
            rules=(
                NameRule(r"^shared\.", "model.token_embedding."),
                *T5NameRuleBuilder.build_encoder_rules("encoder.", "model.encoder."),
                *T5NameRuleBuilder.build_decoder_rules("decoder.", "model.decoder."),
            ),
            ignored=(r"(?:encoder|decoder)\.embed_tokens\.weight", r"lm_head\.weight"),
        )

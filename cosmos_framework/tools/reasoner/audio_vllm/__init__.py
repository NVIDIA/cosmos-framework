"""vLLM general plugin, loaded in both the API server and engine workers."""


def register() -> None:
    from vllm import ModelRegistry

    ModelRegistry.register_model(
        "CosmosQwen3VLMoeAudioForConditionalGeneration",
        "cosmos_reasoner_audio_vllm.model:CosmosQwen3VLMoeAudioForConditionalGeneration",
    )

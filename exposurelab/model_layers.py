"""Decoder-layer discovery for the explicitly supported training architectures."""


def decoder_layer_class(model):
    paths = {
        "olmo2": "model.layers",
        "olmo3": "model.layers",
        "olmoe": "model.layers",
        "gpt_neox": "gpt_neox.layers",
    }
    kind = model.config.model_type
    if kind not in paths:
        raise ValueError(f"Training architecture has not been validated: {kind}")
    layers = model.get_submodule(paths[kind])
    if not len(layers) or len(layers) != model.config.num_hidden_layers:
        raise ValueError("Decoder layers do not match the model configuration.")
    layer_class = type(layers[0])
    if any(type(layer) is not layer_class for layer in layers):
        raise ValueError("Mixed decoder-layer classes require a separate wrapping policy.")
    return layer_class

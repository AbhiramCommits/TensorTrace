"""Checks of the model definitions."""

import torch

from tensortrace.profilers.models import build_torch_model, make_input, model_parameter_count


def test_bert_base_has_the_published_size() -> None:
    model, _ = build_torch_model("bert-base", seed=1)
    # bert-base-uncased has 109,482,240; the difference is its two segment embeddings.
    assert model_parameter_count(model) == 109_482_240 - 2 * 768
    ids = make_input("bert-base", batch_size=2, seed=1)
    assert ids.shape == (2, 128) and ids.dtype == torch.int64
    with torch.inference_mode():
        assert model(ids).shape == (2, 768)

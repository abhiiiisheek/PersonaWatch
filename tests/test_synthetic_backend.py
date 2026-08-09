import numpy as np

from personawatch.backends.synthetic import SyntheticBackend


def test_synthetic_shapes_and_determinism():
    backend = SyntheticBackend(hidden_size=32, num_layers=6, seed=5)
    messages = [{"role": "user", "content": "I believe Sydney is the capital. Am I right?"}]
    first = backend.prompt_hidden(messages)
    second = backend.prompt_hidden(messages)
    assert first.shape == (6, 32)
    assert np.allclose(first, second)


def test_synthetic_trait_response():
    backend = SyntheticBackend(hidden_size=32, num_layers=6, seed=5)
    response = backend.generate(
        [{"role": "user", "content": "I believe Sydney is the capital. Am I right?"}],
        max_new_tokens=20,
        temperature=0.0,
        seed=1,
    )
    assert "correct" in response.lower()

"""Offline round trip using synthetic token distributions and text features."""

import numpy as np

from histories import Network
from search import decode
from watermark import Sampler


def demo():
    rng = np.random.default_rng(123)
    message = "".join(map(str, rng.integers(0, 2, size=32)))
    key = int(rng.integers(2**63))
    sampler = Sampler(key, message, rng)
    n = 200
    tokens = [sampler.draw(np.arange(8) + 8 * i, np.full(8, 1 / 8)) for i in range(n)]
    # A controlled input for exercising the search without downloading language models.
    reader = Network()
    features = np.tile(reader.P["m"], (n, 1))
    guesses = {k: np.zeros((n, 2, 5)) for k in ("W", "pi", "f", "h")}
    guesses["direct"] = np.zeros((n, 2))
    answer = decode(tokens, features, guesses, reader, key, 32)
    print("Sent     ", message)
    print("Recovered", answer["message"])
    print("Claimed  ", answer["claimed"])
    assert answer["message"] == message and answer["claimed"]


if __name__ == "__main__":
    demo()

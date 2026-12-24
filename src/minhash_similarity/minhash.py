"""MinHash - built from scratch - estimating the Jaccard
similarity between two sets (`|A n B| / |A u B|`) without ever
comparing them element by element, using a small fixed-size
**signature** per set instead.

## Why the minimum of a random hash estimates Jaccard similarity

For a single random hash function `h`, consider the element of
`A u B` that achieves the minimum hash value. A classical
probability argument shows that this minimizing element lands in
`A n B` with probability exactly `|A n B| / |A u B|` - the Jaccard
similarity itself. So `P(min(h(A)) == min(h(B))) = Jaccard(A, B)`:
a single random hash function gives an unbiased (if extremely
noisy) estimator.

## Many hash functions average out the noise

Using `k` independent random hash functions (each simulated here
by a distinct random affine transformation `(a * x + b) mod p` of
a base hash, rather than needing `k` truly different hash
algorithms) gives `k` independent samples of that Bernoulli
estimator. The fraction of hash functions where the two sets'
minimums agree - the **signature similarity** - is then an
unbiased estimator of the true Jaccard similarity, with variance
shrinking as `1/k` as more hash functions are used.

## Signatures, not full sets

Each set is reduced to a `k`-length signature (one minimum hash
value per hash function), computed once per set in O(k * |set|).
Comparing two signatures afterward costs only O(k) - independent
of how large the original sets were - which is the entire point:
estimating similarity between huge sets (or many pairs of sets) at
a small, fixed cost per comparison.
"""

from __future__ import annotations

import random

__all__ = ["MinHashSignature"]

_LARGE_PRIME = (1 << 61) - 1


class MinHashSignature:
    """Builds `num_hashes`-length MinHash signatures and compares
    them to estimate Jaccard similarity between sets."""

    def __init__(self, num_hashes: int, seed: int = 0) -> None:
        if num_hashes <= 0:
            raise ValueError("num_hashes must be positive")

        self._num_hashes = num_hashes
        rng = random.Random(seed)
        self._coefficients = [
            (rng.randint(1, _LARGE_PRIME - 1), rng.randint(0, _LARGE_PRIME - 1))
            for _ in range(num_hashes)
        ]

    def signature(self, items: "set | frozenset") -> tuple[int, ...]:
        """Returns the `num_hashes`-length MinHash signature for
        `items` (a set of hashable elements)."""
        if not items:
            raise ValueError("cannot compute a signature for an empty set")

        base_hashes = [hash(item) % _LARGE_PRIME for item in items]

        result = []
        for a, b in self._coefficients:
            min_value = min((a * h + b) % _LARGE_PRIME for h in base_hashes)
            result.append(min_value)

        return tuple(result)

    def estimate_similarity(self, signature_a: tuple[int, ...], signature_b: tuple[int, ...]) -> float:
        """Returns the fraction of matching hash positions
        between two signatures - an estimate of Jaccard
        similarity between the sets they came from."""
        if len(signature_a) != self._num_hashes or len(signature_b) != self._num_hashes:
            raise ValueError("signatures must have length num_hashes")

        matches = sum(1 for x, y in zip(signature_a, signature_b) if x == y)
        return matches / self._num_hashes

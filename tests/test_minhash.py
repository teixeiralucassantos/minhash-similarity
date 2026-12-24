import random

import pytest

from minhash_similarity import MinHashSignature


def _true_jaccard(a, b):
    a, b = set(a), set(b)
    if not a and not b:
        return 1.0
    return len(a & b) / len(a | b)


class TestMinHashSignature:
    def test_rejects_a_non_positive_number_of_hashes(self):
        with pytest.raises(ValueError):
            MinHashSignature(0)

    def test_rejects_an_empty_set(self):
        mh = MinHashSignature(10)
        with pytest.raises(ValueError):
            mh.signature(set())

    def test_identical_sets_have_similarity_one(self):
        mh = MinHashSignature(100, seed=1)
        signature = mh.signature({1, 2, 3, 4, 5})
        assert mh.estimate_similarity(signature, signature) == 1.0

    def test_disjoint_sets_have_near_zero_similarity(self):
        mh = MinHashSignature(200, seed=1)
        sig_a = mh.signature(set(range(100)))
        sig_b = mh.signature(set(range(100, 200)))
        assert mh.estimate_similarity(sig_a, sig_b) < 0.1

    def test_the_same_seed_gives_reproducible_signatures(self):
        mh_one = MinHashSignature(50, seed=7)
        mh_two = MinHashSignature(50, seed=7)
        items = {1, 2, 3, 4, 5}
        assert mh_one.signature(items) == mh_two.signature(items)

    def test_mismatched_signature_lengths_are_rejected(self):
        mh = MinHashSignature(50, seed=1)
        signature = mh.signature({1, 2, 3})
        with pytest.raises(ValueError):
            mh.estimate_similarity(signature, signature[:10])

    def test_a_set_that_is_half_overlapping_has_roughly_a_third_similarity(self):
        """Jaccard similarity for two sets of size n sharing n/2
        elements is (n/2) / (3n/2) = 1/3 - a concrete known value
        to check the estimator against, not just qualitatively
        near 0 or near 1."""
        mh = MinHashSignature(500, seed=3)
        set_a = set(range(100))
        set_b = set(range(50, 150))
        sig_a = mh.signature(set_a)
        sig_b = mh.signature(set_b)
        estimate = mh.estimate_similarity(sig_a, sig_b)
        assert abs(estimate - 1 / 3) < 0.08


class TestRandomStressAgainstTrueJaccard:
    def test_many_random_set_pairs_estimate_close_to_true_jaccard(self):
        """The core correctness property: the signature-based
        similarity estimate must stay close to the true Jaccard
        similarity (computed directly from the sets), across many
        random set pairs of varying overlap - this is exactly what
        would catch a bug in the random affine hash construction
        or the minimum-hash computation."""
        mh = MinHashSignature(200, seed=42)
        rng = random.Random(42)
        for _ in range(50):
            universe = list(range(200))
            size_a = rng.randint(10, 150)
            size_b = rng.randint(10, 150)
            set_a = set(rng.sample(universe, size_a))
            set_b = set(rng.sample(universe, size_b))

            true_similarity = _true_jaccard(set_a, set_b)
            estimate = mh.estimate_similarity(mh.signature(set_a), mh.signature(set_b))

            assert abs(true_similarity - estimate) < 0.1

# minhash-similarity

MinHash - built entirely from scratch - estimating the Jaccard
similarity between two sets (`|A n B| / |A u B|`) without ever
comparing them element by element, using a small fixed-size
signature per set instead.

## Decisions worth knowing

- **Why a single minimum hash works at all**: for a random hash
  function, the element of `A u B` achieving the minimum hash
  value lands in `A n B` with probability exactly equal to the
  Jaccard similarity - a classical result that gives an unbiased
  (if noisy) one-sample estimator.
- **Many hash functions average out the noise**: `k` independent
  hash functions (simulated here as `k` random affine
  transformations `(a*x + b) mod p` of a single base hash, rather
  than needing `k` genuinely different hash algorithms) give `k`
  independent samples; the fraction of positions where two sets'
  signatures agree estimates Jaccard similarity with variance
  shrinking as `1/k`.
- **Signatures decouple comparison cost from set size**: computing
  a signature costs O(k * |set|) once per set, but comparing two
  signatures afterward costs only O(k) - independent of the
  original sets' sizes, which is the entire point when comparing
  many large sets.

## Usage

```python
from minhash_similarity import MinHashSignature

mh = MinHashSignature(num_hashes=200, seed=7)
sig_a = mh.signature({"the", "quick", "brown", "fox"})
sig_b = mh.signature({"the", "quick", "brown", "dog"})
mh.estimate_similarity(sig_a, sig_b)   # close to the true Jaccard similarity
```

## Tests

`pytest` (8 tests) plus an end-to-end demo: a near-duplicate-
document-detection scenario using word-shingle sets, a concrete
known-value case (two sets sharing exactly half their elements,
whose true Jaccard similarity is exactly 1/3), and 50 random set
pairs of varying overlap matched against true Jaccard similarity
within a statistical tolerance.

- `test_many_random_set_pairs_estimate_close_to_true_jaccard` is
  the strongest available correctness check - confirming the
  signature-based estimate stays close to the true Jaccard
  similarity across many random set pairs, which is exactly what
  would catch a bug in the random affine hash construction or the
  minimum-hash computation.

## Known limitations

- Statistical tests use a generous tolerance and fixed seeds, so
  they are reproducible but are, like any statistical test, not an
  absolute proof of correctness for every possible input.
- Larger `num_hashes` gives a more accurate estimate at a higher
  signature-computation cost; this project leaves that tradeoff to
  the caller rather than picking a default for every use case.

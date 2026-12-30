# M3 stationary: independent 100-target physical recovery experiment

## What we are testing

The preceding [M3 pilot](../m3_pilot/README.md) reused the previously seen Rust
multisine fixture. This experiment extends the pilot to 100 unique,
independently sampled **stationary** targets rendered by the pinned original
Chimera Rust time-stepper, using a seed distinct from a five-target development
set. It is not recognition of human speech, phoneme classification, or
evidence of unique or physiologically valid vocal anatomy. The full M3
roadmap still requires independent moving/vowel-onset targets and broader
nuisance conditions, followed by literal human data for M4.

All synthesis and inversion parameters were fixed before scoring the 100
frozen targets. The previous five-target dev run used the same algorithm
and resulted in 1.99% median mean normalized geometry error (no test-set
optimization or threshold adjustment). The sequence of implementation:
generate dev, generate frozen 100 targets, check dev, execute the frozen runs,
then report the results. The frozen observations were not used to modify
optimization parameters.

## Controlled experiment

- Native 96 kHz ideal-flow excitation, 24 equally spaced tones (250–6000 Hz),
  independently rendered Rust audio per pose, half-window settle check. The
  128-ms scoring window follows 128 ms of settling. Exact complex Fourier
  coefficients at the 24 specified tones are extracted from **waveform**
  samples. Rust geometry/transfer-function outputs do not enter inversion.
- Fixed body and other articulators from the template, known source waveform
  and clock. Randomized jaw [0.30,1.20], lip aperture [0.35,1.30] and larynx
  [-0.65,0.65] (sampled inside each bound by a 3% margin); scalar gain in
  [0.65,1.55]. These are **local experimental ranges**, not full anatomy.
  Physical global ARTIC_SPECS spans (2.70, 2.80, 3.20) normalize geometry
  control errors. Control errors are not millimetre reconstruction errors.
- Differentiable stationary discrete transfer through existing ExactGeometry
  and HumanAcoustics, smooth temperatures from the code. Analytic positive
  gain under matched complex and magnitude spectral errors, clipped to
  [0.25,4]. No gold gain or free control values are passed
  to the optimizer. The complex term has fixed weight
  0.2 because this case has a known aligned clock.
- 125 fixed codebook poses, 3 starts (neutral plus acoustically nearest two
  grid entries), 35 L-BFGS iterations per start, numerical sigmoid bounds.
  The lowest acoustic objective selects the start without using truth.
  Refinement runs eight cases per batch with a shared line search but separate
  parameter vectors; all batches are independent. The parallel wrapper
  partitions only between original batch boundaries, runs unchanged serial
  code in 3 separate processes with 2 Torch threads each, validates every
  reported ID/hash and combines frozen predictions. It was checked by
  reproducing the existing serial development report exactly through
  aggregation (including prediction hash and per-case records).
- Report the median of per-case mean normalized absolute errors, gain error,
  loss reduction from the neutral initializer, fraction finite and within
  numerical bounds, fraction settled, 90th percentile error and every
  selected case, not just successes. The narrow **stationary quantitative
  gate** predeclared for the frozen seed is at least 100 targets, median
  geometry error <=0.10, >=90% finite within numerical bounds, all settled
  within 1% half-window relative spectral difference, and median loss
  reduction >=80%. Bound checks do not certify physiological validity. This
  restricted gate **cannot** itself pass the full M3 gate.

## Reproduce

From repository root, use an appropriate PyTorch CPU wheel and Python 3.12
(the actual environment used PyTorch 2.7.1+cpu, NumPy 2.3.5). Build the
standalone original Rust oracle with Rust 1.91.1. The experimental lock file
preserves the dependencies used in this run and the exact Chimera Git hash.

```sh
python -m pip install -e .
python -m pip install numpy==2.3.5
cp experiments/m3_stationary/oracle-Cargo.lock oracle/Cargo.lock
cargo build --locked --release --manifest-path oracle/Cargo.toml

export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
python experiments/m3_stationary/stationary.py generate \
  --oracle oracle/target/release/ctract-reference-oracle \
  --development --out /tmp/ctract-m3-dev
python experiments/m3_stationary/stationary.py fit \
  --inputs /tmp/ctract-m3-dev --out /tmp/ctract-m3-dev-fit --threads 2

python experiments/m3_stationary/stationary.py generate \
  --oracle oracle/target/release/ctract-reference-oracle \
  --out /tmp/ctract-m3-frozen --workers 4
python experiments/m3_stationary/parallel.py \
  --inputs /tmp/ctract-m3-frozen --out /tmp/ctract-m3-fitted \
  --workdir /tmp/ctract-m3-shards --workers 3 --threads 2
python experiments/m3_stationary/summarize.py \
  --fit /tmp/ctract-m3-fitted --out /tmp/ctract-m3-summary
(cd experiments/m3_stationary && python -m unittest -v test_stationary.py)
```

Alternatively run `stationary.py fit` directly for the 100 frozen observations;
the serial and shard executions use the same eight-case batches. For the
summary, `summarize.py` splits out `cases.jsonl` (all selected per-case records)
and `results.json` (aggregate report, diagnostic statistics and hashes). Do not mix
test cases into parameter tuning. Keep generated wave spectra, manifests,
per-shard logs and predictions local; only summarized diagnostic results and
synthetic selected controls are committed. Raw audio is neither stored in the
manifest nor added to GitHub. All hashes and selected cases are generated
from the actual experiment; wall times and binary digests may depend on
hardware and toolchain.

## Frozen results (100/100 targets, restricted gate passed)

| Predeclared criterion | Actual result | Status |
| --- | ---: | --- |
| >=100 independently sampled targets | 100, unique waveform hashes | Pass |
| Median mean normalized geometry error <=10% | 0.834% | Pass |
| >=90% finite within numerical bounds | 100% | Pass |
| All settled within 1% spectral difference | 100%; max 0.0477% | Pass |
| Median acoustic loss reduction >=80% | 99.913% | Pass |

The 90th percentile mean normalized geometry error was 3.759%; median
absolute gain error was 0.00846. Median absolute normalized error for each
control was 1.398% (jaw), 0.370% (lip aperture) and 0.169% (larynx).
Generation took 5.37 seconds; the three-process fit took 632.37 seconds
wall time (1,787.17 aggregate worker seconds) on the CPU environment.

The distribution matters more than a single median: 94/100 targets were at
or below 5% mean normalized geometry error, 98/100 at or below 10%, and
the worst-case mean error reached 19.95%. Both cases exceeding 10% geometry
error nevertheless reduced their acoustic objective by at least 80%.
The neutral start won 22 cases, the first codebook start 34, and the second
44. Three cases met an exploratory near-residual/different-pose diagnostic
(alternative objective <= 1.05 * best + 1e-4, max normalized geometry
separation >= 5%). This is not a formal identifiability test but is an
important reminder that low acoustic residual does not ensure the unique
correct geometry. The diagnostic is post-run only and did not influence
selection, fitting, or gate criteria.

See [results.json](results.json) and [cases.jsonl](cases.jsonl) for the actual
summaries and every selected synthetic target. The original source SHA256,
observed/truth/prediction hashes, model script hashes, shard wall times, and
all failure cases are retained. The six contract tests passed; the actual
serial development and parallel frozen entry points executed successfully.

**Interpretation:** independent, noise-free stationary physically constrained
inversion succeeds quantitatively in this narrow, known-source/clock/body
setting. Real speech does not provide a known ideal-flow multisine or a
known fixed body. The next controlled work must introduce changing
articulators, unknown timing and source/bandwidth, and measure error and
uncertainty; only then test whether the physics improves the acoustic
baselines on real speech. Do not mark the full M3 gate passed.

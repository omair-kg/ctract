# M1 — Phoneme benchmark infrastructure

Read [PROTOCOL.md](PROTOCOL.md) and [the research roadmap](../../RESEARCH_ROADMAP.md).
This is evaluation tooling only, not a recognizer, a neural model, or a new
physical solver. The existing ctract modules are untouched. Python 3.11+ with
the standard library suffices to validate manifests and score predictions; the
historical exploratory probe also needs NumPy and SciPy.

## Run tests

From this directory:

```sh
python -m unittest -v test_benchmark.py
```

Tests cover observed-vs-expected phonetics, auditable IPA normalization,
ambiguous text rejection, insertion/deletion/substitution counts, empty
references, speaker/recording/audio-hash split leakage, real WAV duration and
hash validation, exact prediction joins, unknown false accepts/coverage,
speaker-grouped paired intervals, and input separation (no reference passed to
the predictor). The last test uses a small original dummy TextGrid representing
R→W substitution, deletion, insertion, and uncertainty. It does not contain
human data.

## Reproduce the local smoke and development experiments

Create a scratch directory outside this public repository. Do not track the
audio or manifests in git. The registry includes source, revision, licence and
annotation provenance. The importer records SHA-256 per recording, validates
actual duration, and marks TSP as development only. The scorer records manifest,
registry and prediction hashes and the required config (code/model versions,
hardware, inference mode, seed). The report is deterministic given inputs.

The exact CHIMERA source revision ctract references is
`eed4a5ff2695ad151df2210d012b2a4ab584f099`. A Rust build at this revision was
completed for this smoke experiment; M0 still validates the shipped fixtures,
not regenerated oracle fixtures.

```sh
# Build the matching CHIMERA CLI from a separate checkout at the pinned revision:
cargo build --release -p chimera-cli
# From this directory; paths are to your local checkout/data:
python prepare.py synthetic --root /tmp/phones-smoke --chimera /path/to/chimera \
  --revision eed4a5ff2695ad151df2210d012b2a4ab584f099 \
  --manifest /tmp/phones-smoke.jsonl --registry /tmp/phones-registry.json
python benchmark.py validate --manifest /tmp/phones-smoke.jsonl \
  --registry /tmp/phones-registry.json --audio-root /tmp/phones-smoke --verify-audio
# Use developer/authorized TSP files with CHIMERA's public alignment.tsv.gz:
python prepare.py tsp --root /path/to/tsp/48k --alignment /path/to/alignment.tsv.gz \
  --manifest /tmp/tsp-development.jsonl --registry /tmp/tsp-registry.json
```

The synthetic smoke set yields 39 manifest rows from 21 audio recordings (one
body preset per split), including /ɹ/, /w/, /l/ in rabbit-like and CV syllables,
full sequences and unknown noise. This verifies the paths and metric contracts,
not robust generalization. The TSP development set yields 1,349 word-initial
phone-and-transition crops from 23 adult speakers (R 303, W 705, L 341). All are
previously exposed developmental labels, **not** an untouched real test.

## Score a future model

Export label-free model inputs, run any external predictor on those inputs,
then evaluate exact matching IDs. The evaluator does not call a model. Example
input/config/prediction shapes:

```json
{"id":"sample","audio_path":"clip.wav","start_s":0.0,"end_s":0.1}
{"id":"sample","phones":["w"],"confidence":0.8}
{"code_revision":"<commit>", "model_revision":"<commit-or-model-id>", "seed":2026, "hardware":"CPU model", "inference_mode":"acoustic-only", "runtime_s":null}
```

For contrast output exactly one phone or <unk>. For sequence, input excludes
boundaries and output is an explicit ordered phone list. Config should also log
runtime, peak memory, dependencies, and all options; use measured values only.

```sh
python benchmark.py inputs --manifest /tmp/phones-smoke.jsonl \
  --registry /tmp/phones-registry.json --split test --task contrast --out /tmp/inputs.jsonl
# Write /tmp/predictions.jsonl from a recognizer seeing only inputs.
python benchmark.py score --manifest /tmp/phones-smoke.jsonl \
  --registry /tmp/phones-registry.json --split test --task contrast \
  --predictions /tmp/predictions.jsonl --config /tmp/config.json --out /tmp/metrics.json
python benchmark.py compare --manifest /tmp/phones-smoke.jsonl \
  --registry /tmp/phones-registry.json --split test --task contrast \
  --before /tmp/baseline.jsonl --after /tmp/hybrid.jsonl --out /tmp/comparison.json
```

# Prior exploratory probe reproduced

`exploratory_probe.py` is separate from the confirmatory benchmark. It uses
nearest synthetic acoustic templates with oracle phone boundaries. It does not
use ctract's gradient solver and is not an end-to-end recognizer. Use the same
TSP alignment file for both CHIMERA revisions to compare without changing the
evaluation set:

```sh
OPENBLAS_NUM_THREADS=1 python exploratory_probe.py --chimera /path/to/chimera \
  --alignment /path/to/alignment.tsv.gz --tsp /path/to/tsp/48k --out /tmp/probe
```

| Scope | Newer CHIMERA f277ac4 | Matched CHIMERA eed4a5f |
|---|---:|---:|
| Synthetic rabbit/wabbit, leave-body-out, 6 trials | 5/6 | 5/6 |
| Human TSP /ɹ/ vs /w/, unknown following vowel, 1,008 presegmented onsets | 51.1% | 55.3% |
| Same human segments, gold next vowel supplied (diagnostic) | 54.8% | 59.4% |

Human balanced accuracy (mean recall), not raw accuracy. TSP is only diagnostic
and cannot establish true mispronunciation recognition. Both revisions are
near the chance baseline for simple template comparison; no tuning has been
performed against an untouched human corpus. The result says nothing yet
about continuous differentiable fitting or a hybrid recognizer.

## Confirmatory gate pending authorized data

M1's evaluation infrastructure and smoke checks pass. The real confirmation
dataset needs the licensed, manually annotated L2-ARCTIC corpus. After the
owner obtains authorized access, unpack speaker folders; then:

```sh
python prepare.py l2-arctic --root /path/to/l2-arctic --manifest /tmp/l2-test.jsonl \
  --registry /tmp/l2-registry.json
python benchmark.py validate --manifest /tmp/l2-test.jsonl --registry /tmp/l2-registry.json \
  --audio-root /path/to/l2-arctic --verify-audio
```

The script uses only annotation/ manual TextGrid files, explicitly decodes
perceived phones rather than expected pronunciation. The check reports
whether the source is human-manual, enough held-out speakers (20+) and enough
R/W labels (200+/class). Counts not yet measured. Do not use the corpus to
train or tune before testing. No user/child recordings or licensed corpus files
are added to Git.

## Evidence

- `reports/tsp-development-summary.json`, `reports/synthetic-smoke-summary.json`: actual imported manifests, aggregate counts.
- `reports/exploratory-pinned.json`, `reports/exploratory-newer.json`: actual MFCC-template observations, not inverse fitting results.
- `reports/golden-*-scorer.json`: score/compare CLI checks using deliberately copied reference labels or abstentions. These perfect scores are tests of the scoring software, **not recognizer performance**.

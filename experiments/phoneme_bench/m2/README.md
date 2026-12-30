# M2 — Acoustic-only development comparator

A small, reproducible model for the same restricted task as M1: classify the
word-initial /ɹ/, /w/, or /l/ from the **oracle-bounded crop** supplied by
the benchmark. No word lexicon, transcript, speaker ID, following-vowel
label, or reference phone is used as input. The crop includes the onset
and part of the vowel transition; it is not unsegmented speech recognition.

## Results (TSP development only)

| Statistic | Result |
|---|---:|
| Examples (23 adult speakers) | 1,349 |
| Primary /ɹ/ and /w/ balanced accuracy | 94.03% |
| Descriptive speaker-cluster bootstrap 95% interval | 92.08–95.83% |
| /ɹ/ recall | 92.74% (281/303) |
| /w/ recall | 95.32% (672/705) |
| /l/ classified as /ɹ/ or /w/ | 15.54% (53/341) |
| Three-class macro recall | 90.84% |

Compare M1's 55.3% exploratory synthetic-only template matcher (binary
R/W, 1,008 TSP segments). Here the classifier learns from human development
speech rather than synthetic templates and can predict /l/; this is **not**
a matched test of the physics model, or proof of mispronunciation recognition.

The oracle crop was resampled to mono 16 kHz, with 12 evenly spaced 25-ms
MFCC frames (13 coefficients excluding energy), frame differences and measured
log crop duration. Per-feature scaling is fit on training data only. Five
outer stratified group folds split speakers; three inner group folds select
among six pre-specified logistic/RBF SVM configurations by three-class macro
recall. The final model selection uses all development data via five group
folds, then refits on all development speakers. No manually annotated test data
were used. The bootstrap describes variation in the out-of-fold predictions,
not uncertainty for a new independent corpus or repeated model training.

The outer predictions and metric values matched exactly on repeated runs. See
[development-report.json](development-report.json) for hashes, fold counts and
measured results. No audio, manifests, per-utterance predictions or trained
weights are committed.

## Reproduce

From the parent benchmark directory, generate the TSP development manifest
with the instructions in [M1 README](../README.md), using the pinned SHA-256
official TSP release and alignment. Then:

```sh
python -m pip install -r m2/requirements.txt
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python m2/acoustic_baseline.py train \
  --manifest /tmp/tsp-development.jsonl --registry /tmp/tsp-registry.json \
  --audio-root /path/to/tsp/48k --out /tmp/ctract-m2
python benchmark.py inputs --manifest /tmp/tsp-development.jsonl \
  --registry /tmp/tsp-registry.json --split development --task contrast \
  --out /tmp/ctract-m2/inputs.jsonl
python m2/acoustic_baseline.py predict --inputs /tmp/ctract-m2/inputs.jsonl \
  --audio-root /path/to/tsp/48k --model /tmp/ctract-m2/model.joblib \
  --out /tmp/ctract-m2/predictions.jsonl
(cd m2 && python -m unittest -v test_acoustic_baseline.py)
```

Only load joblib artifacts you generated or otherwise fully trust. The refitted
model's predictions on its training data are not an evaluation result.
Prediction confidence is intentionally null; silence-only crops abstain, but
real out-of-inventory rejection and calibration remain to be tested.

## Gate status

M2 development baseline passes its smoke checks; the confirmatory target remains
unmeasured on manually annotated L2-ARCTIC. TSP labels come from a forced
aligner. Do not use the test corpus for model selection. No whole-sequence PER
is available from this restricted classifier; no solver or control changes.

## Frozen Pasketti phonetic CTC comparator

[DrivenData Pasketti](https://huggingface.co/drivendata/pasketti-phonetic)
(WavLM large, BigCode OpenRAIL-M) is trained on child speech; intended for
child-beneficial educational/developmental applications. This is a research
comparison on public adult TSP, not clinical use or child assessment. The card
reports 33% phone-character error on its own held-out child dataset; that is
not directly comparable with our forced-aligned adult development data.
The model uses a word-level auxiliary head at training time but only the
IPA CTC head at inference. We use raw greedy CTC with no word decoder,
no beam search, no correction, no prompts. Local FP32 CPU execution.

A single model is evaluated on (1) the same 1,349 TSP oracle crops,
taking the **first emitted phone** (abstain if none/unsupported; never search
for a favorable target later in the sequence); (2) two complete recordings per
speaker, deterministically chosen as the first two lexicographically sorted
recording IDs represented in the crop data. For the latter, use raw collapsed
IPA characters, removing spaces, tie marks, nasalization and stress as a
declared character-level proxy. References use the same conversion from
forced-aligned IPA labels. This is explicitly character error rate rather
than M1's token PER; no manual human pronunciation confirmation is claimed.
The crop task is outside Pasketti's ordinary full-utterance input distribution.

```sh
# Separate environment; CPU build as tested
python -m pip install torch==2.7.1+cpu --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r m2/requirements-pasketti.txt
hf download drivendata/pasketti-phonetic \
  --revision 675dfe392a2af7050f1374eeab4458cb1f003b3e \
  --local-dir /path/to/pasketti
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 python m2/pasketti_baseline.py \
  --manifest /tmp/tsp-development.jsonl --registry /tmp/tsp-registry.json \
  --audio-root /path/to/tsp/48k --alignment /path/to/alignment.tsv.gz \
  --model /path/to/pasketti --out /tmp/ctract-pasketti
(cd m2 && python -m unittest -v test_pasketti_baseline.py)
```

### Measured Pasketti development results

| Comparator | R/W balanced accuracy | /l/ accepted as R/W |
|---|---:|---:|
| Synthetic templates (M1, R/W only) | 55.30% | Not measured |
| Nested speaker-disjoint SVM | 94.03% | 15.54% |
| Frozen Pasketti, first decoded phone | 86.82% | 6.74% |

Pasketti /ɹ/ recall 95.05% (288/303), /w/ recall 78.58% (554/705); contrast
coverage 92.59%. Descriptive clustered 95% interval: 84.57–88.92% for R/W
balanced accuracy. It was more conservative on /l/, and frequently abstained
on clipped /w/ segments; a small, target-trained classifier and a full-speech
CTC model are not interchangeable. On 46 complete TSP utterances (108.01 s
of audio, 23 adult speakers), the forced-reference IPA character-error proxy
was 11.67% (148 edits / 1,268 characters), using 33.53 s of four-thread CPU
decoding. All 1,349 crop decodes took 70.24 s. The measured report and the
paired speaker-bootstrap comparison are committed; raw predictions and
weights stay local. Neither model has completed the independent manual
test gate. Neither result evaluates child performance.

The paired development difference is +7.21 percentage points in SVM favor
(descriptive CI +4.78 to +9.50 points). This is not a claim of superiority on
new speakers, datasets, or full utterances. Reproduce the paired report:

```sh
python benchmark.py compare --manifest /tmp/tsp-development.jsonl \
  --registry /tmp/tsp-registry.json --split development --task contrast \
  --before /tmp/ctract-pasketti/pasketti-local-predictions.jsonl \
  --after /tmp/ctract-m2/development-predictions.jsonl \
  --out /tmp/paired-development-comparison.json
```

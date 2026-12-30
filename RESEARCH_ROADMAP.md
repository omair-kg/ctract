# Research roadmap: acoustic-to-phone recognition with an articulatory model

## Objective

Given an audio recording, infer the sounds the speaker actually produced, not the most likely intended spelling or word. The first demonstration is the English contrast between [ɹæbɪt] and [wæbɪt], including nonwords. The longer-term experiment is whether a physically plausible vocal-tract model improves phone recognition or explains ambiguous sounds beyond an acoustic-only recognizer.

A phone is an observed sound category; a phoneme is a language-specific abstraction. Start with a declared broad IPA phone inventory, including an unknown option. Preserve uncertainty and timestamps. Do not recover spelling first and then convert spelling to IPA. Do not assume a unique anatomical solution from audio.

```
audio -> features / acoustic phone hypotheses -> ranked IPA hypotheses
                                    |                      ^
                                    v                      |
                        candidate-conditioned ctract fit --+
                        (geometry, source, anatomy priors)
```

**Research hypothesis (H1):** physical fitting improves recognition of acoustically confusable phones, especially when an acoustic-only decoder is uncertain, on speaker-disjoint real recordings. **Null (H0):** it does not improve the acoustic baseline; a lower synthesis loss alone is not evidence that the recognized phone is correct.

The numerical model and the decoder are separate tasks. Keep the existing differentiable solver intact. Develop experimental harnesses in a separate directory; no neural model or corpus is required to run the original unit tests.

## Starting evidence (not a benchmark claim)

* This fork is a differentiable PyTorch port of CHIMERA pinned to upstream commit `eed4a5ff2695`. The [existing validation](VALIDATION.md) reports 54 CPU tests and recovery of four controls on a synthetic, known-source target. It reports no human speech recognition result. The full coupled default path is computationally expensive (README timing is roughly 37 seconds for forward/backward over 10 ms of 96 kHz audio on an 8-core CPU). The prescribed-flow/stationary renderer is a distinct, faster approximation.
* A preliminary, independent test used newer CHIMERA commit `f277ac47d98cca339132dc56a615e78a8b7dd9c8`, 84 synthetic CV templates (14 vowels x 2 onsets x 3 voice bodies), MFCC-like features of oracle-segmented onsets/transitions, nearest-template matching, and no language model. Held-body-out [ɹæbɪt]/[wæbɪt] was 5/6 (R 3/3, W 2/3). On 1,008 word-initial, forced-aligned adult TSP tokens (R=303, W=705), R recall 69.6%, W recall 32.5%, balanced accuracy 51.1%; conditioning on the gold following vowel yielded 54.8%. These are exploratory observations, not end-to-end recognition, not mispronunciation data, not a held-out human test suitable for tuning further. Do not label the two CHIMERA revisions interchangeable.
* [CHIMERA issue #215](https://github.com/jamesondh/chimera-vocal-synth/issues/215) describes an older synthetic /w/ versus /l/ mismatch. Include /l/ as a confusable negative and test whether the problem persists at the pinned revision rather than presuming a fix.

## Evaluation contract (freeze before tuning)

**Corpora and splits**

- Synthetic: separately generated development and test sets, with fixed seeds and disjoint body/voice configurations and phonetic contexts. Keep exact target controls, phonetic sequence, boundaries, and source settings in metadata. Generate new noise, rate, pitch, and anatomy conditions rather than merely renaming identical files. Use the same upstream revision as the solver for initial parity. Cross-version tests must be reported separately.
- Real adult: TSP forced alignments may be used for diagnostics/development. They are not verified literal transcriptions of atypical pronunciation. For the confirmatory test, obtain a distinct corpus or consented independent recordings with explicit heard-phone labels, speaker IDs and recording conditions. Target 200+ tokens per primary class across at least 20 held-out speakers, plus /l/ and other out-of-set sounds as negatives. Include several vowel contexts, natural variation, minimal pairs and nonwords. If insufficient, report the actual sample and interval, not a strong generalization.
- Real child speech is a **separate later evaluation**: use a properly licensed, consented corpus with literal phonetic annotation, inspect access/model-use terms, and do not assume adult results transfer to children. No personal recordings in the public repository. Where possible, two independent phonetic annotations and adjudication for uncertain tokens; preserve legitimate accent variants rather than treating differences from a dictionary as errors.
- Split by speaker (and recording session), not random frames. Maintain disjoint training/development/test manifests; record dataset source, license, checksums, splits, annotation policy, feature configuration and seed. Never select thresholds or features on the final test.

**Metrics**

- Primary restricted contrast: macro-average recall (balanced accuracy); confusion matrices, per-phone recall, /w/ false acceptance as /ɹ/ and vice versa, speaker-grouped bootstrapped 95% CIs. Report unknown/out-of-set false accepts and accuracy/coverage tradeoff.
- Phonetic sequences: phone error rate = (substitutions + deletions + insertions) / number of reference phones, using a fixed IPA tokenizer (affricates, stress, length and diacritics policy specified and tested). Report alignment/boundary error separately if gold timestamps exist.
- Physical reconstruction: normalized parameter error for known synthetic controls, formant and log-mel residual, stability across starting conditions, bounds violations, uncertainty and comparison with alternative plausible configurations. For real speech without articulatory measurements, do not claim exact tongue/tract recovery: report acoustic fit and hypothesis discrimination only.
- Runtime: elapsed wall time, real-time factor, CPU/GPU, precision, peak memory, and success/failure/abstention. Record every run in machine-readable JSON including code/model revisions and the manifest hash. Compare paired predictions on identical examples; compute bootstrap by speaker, not by frame.

## Milestones and gates

Proposed acceptance thresholds below are **preliminary engineering targets**, not achieved results. Freeze thresholds after a development pilot and before touching the confirmatory test. A failed gate is a result: diagnose, narrow the scope, or stop; do not lower the threshold after seeing the test.

| Milestone | Work and deliverable | Acceptance gate |
|---|---|---|
| M0. Reproduce upstream | Pin this fork, matching Rust revision, Python, PyTorch and precision; run existing non-CUDA tests and synthetic fit; establish runtime and memory measurements. | All upstream CPU tests pass; existing four-control fit reaches loss <= 1e-5 and absolute normalized control errors <= 0.01 on its documented fixture. Reproduce twice and store logs with dependency and code hashes. |
| M1. Build the benchmark | Immutable manifests, IPA normalization, speaker-disjoint splits, metrics, test fixtures for /ɹ/, /w/, /l/, noise and nonwords. Implement dataset readers separate from model. | Metric tests match hand-computed confusion/edit distance (including all deletions/insertions); no split leakage; at least 200 labelled tokens per main class and 20 independent test speakers before claiming confirmatory results; clear licensing. |
| M2. Acoustic-only baselines | Preserve the exploratory template baseline; train a simple human-data classifier on dev/training only and run a phonetic CTC model (e.g. Pasketti, if usable under its terms) with greedy decoding and no lexicon/word LM. | Publish held-out confusion, balanced accuracy and PER plus runtime. Target >= 85% balanced accuracy for restricted adult /ɹ/-/w/ (95% lower CI >= 75%) and report /l/ & unknown false accepts. If baselines fail, improve data/annotation or restrict scope rather than changing test labels. |
| M3. Invert synthetic controls | Use the exact matching CHIMERA Rust oracle and ctract stationary/prescribed-flow path first. Fit small subsets of articulator controls in randomized vowel and onset frames: neutral+multi-start initializers, bounded parameters; compare spectral loss vs explicit phoneme hypotheses. | On >= 100 disjoint known-control test cases, median normalized error <= 0.10, >= 90% physically valid results, median acoustic loss reduction >= 80%. Report non-identifiable controls separately, and cases where another pose matches the acoustics equally well. Benchmark time per fit; no requirement to run full coupled dynamics in real time. |
| M4. Transfer to restricted real speech | Compare constrained [ɹ], [w], [l] candidates; fit nuisance anatomy/pitch/gain consistently and give each hypothesis the same optimization budget. Use a fast acoustic/codebook initializer and ctract refinement on uncertain examples. | On frozen speaker-disjoint test, combined system beats strongest acoustic-only baseline by >= 3 absolute points balanced accuracy (paired speaker-bootstrap 95% CI excludes zero); does not increase out-of-set false accepts by > 2 points. Compare acoustic-only, physics-only, hybrid, shuffled/uninformative rescoring and same-budget controls. |
| M5. Decode unsegmented speech | Remove oracle phone boundaries. Generate multiple timestamped phone hypotheses without word correction; choose using acoustic and physical evidence, with explicit abstention. Evaluate real sentences, nonsense words and pronunciation variants. | No transcript or known phone boundaries as inputs; report PER, R/W substitution rate, coverage and timestamp deviation on unseen speakers. Target >= 2 absolute points PER improvement over the best acoustic baseline with paired CI excluding zero, no > 1 point overall regression on a separate general-speech set. Aim for <= 5 s processing per second of audio on documented CPU for the fast path (research/offline path reported separately). |
| M6. Demonstrate and extend | Minimal CLI/UI: WAV in, timestamped IPA alternatives out with confidence, optionally hear resynthesized hypothesis and inspect estimated vocal-tract movement. Evaluate child corpus only with appropriate access, consent and terms. | Reproducible CLI golden tests, rejects silence/out-of-domain clips rather than inventing phonemes, report calibration/coverage and separate child performance; no clinical claims without appropriate validation. |

## First sprint: M0 and M1 foundations only

1. Reproduce the pinned oracle, tests and fit; record numbers rather than modifying physics.
2. Build an experiment runner with `manifest.jsonl`, `config.json`, `predictions.jsonl`, and `metrics.json` outputs. Include code revision, model revision, data hashes, seed, machine/runtime fields. Add hand-calculated unit tests for segmentation, tokenizer, confusion and edit distance.
3. Reproduce the simple R/W probe as a clearly labelled exploratory benchmark at the appropriate revision. Design the new speaker-disjoint manifest before adding inverse optimization.
4. Only when M0/M1 have results, decide which fast stationary solver/initializer to implement. Do not build a GUI or retrain a large neural model first.

## Candidate references

- [ctract validation](VALIDATION.md) and [existing fit example](examples/fit_synthetic.py).
- [CHIMERA speech comparison](https://github.com/jamesondh/chimera-vocal-synth/blob/main/docs/speech-comparison.md): actual model-versus-human comparison and TSP source.
- [Acoustic-to-articulatory inversion by analysis-by-synthesis (Maeda model)](https://pmc.ncbi.nlm.nih.gov/articles/PMC3188964/): codebook + optimization precedent.
- [Pasketti competition](https://github.com/drivendataorg/on-top-of-pasketti) and [phonetic model](https://huggingface.co/drivendata/pasketti-phonetic): a practical phonetic CTC baseline for the later child-speech evaluation; review its terms and benchmark provenance before use.
- [Voice Simulator](https://github.com/konard/voice-simulator) and [recognition report](https://github.com/konard/voice-simulator/blob/main/reports/heavy/recognition-decode.md): useful codebook/temporal-decoding example, but its reported high phone error illustrates why a physical model alone is not enough.

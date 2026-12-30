# M1 evaluation protocol

Status: infrastructure complete and tests passing; confirmatory human corpus
access and sample audit pending. This file is a proposed frozen protocol, not
an assertion of model performance. Do not tune against a reserved test corpus.

## Unit of observation

- **contrast:** a manually annotated word-initial phone plus up to 55 ms of
  following vowel. Oracle boundaries are available to the classifier through
  the crop (diagnostic experiment); the expected IPA and following vowel
  identity are not. Main classes /ɹ/ and /w/. /l/ and unknown are challenge
  negatives. Record the confusion matrix, macro average of /ɹ/ and /w/
  recalls, false accepts on known negative classes, abstention and coverage. Unresolved real annotation (<unk>) is reported separately, not assumed a negative.
- **sequence:** a whole, unsegmented utterance. Input is WAV only (filenames/IDs for loading and joining, never model features); no transcript,
  prompt, speaker metadata, phone boundaries, or word lexicon. Observed IPA
  token lists are the scoring reference. PER=(S+D+I)/N pooled over utterances.
  Uncertain literal reference categories are recorded as <unk> and counted
  explicitly; they are not evidence of identifying an exact sound.
- **IPA policy:** broad English, explicit token lists (space-delimited for
  CLI tokenizer), normalize tied/untied affricate notation to t͡ʃ and d͡ʒ,
  preserve distinction of ɹ / trill r / w / l, map ASCII g to IPA ɡ; remove
  lexical stress and syllable delimiters, and treat declared diphthongs as a
  single token. ARPAbet AH0 maps to ə and ER0 to ɚ; stressed AH/ER map to
  ʌ/ɝ. Non-supported marks raise instead of being silently dropped.
  Broad deviant labels such as AO* are preserved as raw annotation and a
  deviation flag, not treated as exact narrow IPA. Silence is omitted from
  sequence references. <unk> is both the reference category for unresolved
  annotations and a model abstention token.
- **Confidence:** if a threshold is set, every prediction must supply a
  confidence in [0,1]. For contrast, below-threshold predictions abstain.
  Abstentions count against primary-class recall; report coverage and selective
  accuracy separately. Do not eliminate hard examples to claim accuracy.
- **Comparisons:** same manifest hash, exact IDs, same allowed input, same
  candidate optimization budget. 1,000 paired speaker-cluster bootstrap
  draws (seed 2026); report valid draws and intervals. No frame-level
  resampling; no model selection on reserved test. Bootstrap PER improvement is
  baseline minus candidate; balanced-accuracy improvement is candidate minus
  baseline.

## Corpus partition and rights

| Corpus | Evidence | Split and purpose | Access |
|---|---|---|---|
| TSP v2 2018, CHIMERA alignment at f277ac4 | Forced-aligned standard-expected ARPAbet phones; not human-confirmed literal pronunciation | Development/diagnostic only: all 23 adult voices previously seen by exploratory probe | Public from McGill, Simplified BSD, P. Kabal 2018; audio not redistributed |
| CHIMERA eed4a5ff2695ad151df2210d012b2a4ab584f099 | Precisely specified IPA inputs, planner boundary marks, generated waveforms; noise synthetic | Male train, female dev, child test in tiny smoke set, not actual human evidence or later M3 holdout | Original synthetic fixtures. Code MIT. Generated assets local. |
| L2-ARCTIC 5.0 manual read-speech annotations | Trained-human annotated perceived ARPAbet phone (and canonical expected phone separately); actual substitutions, additions, and deletions. | All 24 speakers held out from TSP-based development/any training; verify counts and ≥20 test speakers / ≥200 R, W tokens from actual labels before claiming confirmatory results. Only use annotation/ manual directory. Do not use textgrid/ automatic alignments. | CC BY-NC 4.0, research only; gated original request/download. Obtain authorized copy; do not commit/re-distribute recordings, manifests or labels. |
| Buckeye | Actual phonetic and time-aligned conversational labels from 40 adult speakers | A possible independent follow-on, including natural reductions; reserve before fitting if obtained. Not used yet. | Requires registration and noncommercial license. |
| Pasketti phonetic child-speech corpus/model | Manually phonetic labels, with non-standard productions | Later child-specific evaluation; no use in adult primary test. Strictly disjoint from model training. | Requires access request/terms, model use bounded by its license and intended child-beneficial applications. |

Useful alternatives screened out as literal confirmatory gold: MRP Corpus
uses dictionary-derived canonical phone sequences (see its paper §3.7);
SpeechOcean762 provides scored expected phones and some replacement tags but
not a fully time-aligned literal phone reference. Neither is silently treated as
gold for the central experiment.

The [L2-ARCTIC documented annotation convention](https://psi.engr.tamu.edu/l2-arctic-corpus-docs/)
uses expected/perceived/edit tags. For R,W,s the observed phone **is w**,
not ɹ. sil,W,a inserts w; R,sil,d produces no observed phone; R,err,s is
uncertain. The importer accepts the local, authorized manual TextGrid files
and will fail on unrecognized phone tokens instead of silently substituting
the transcript. A synthetic fixture explicitly tests these cases. No actual
restricted corpus data have been acquired or inspected as yet; sample balance,
annotation coverage and the reader on the complete real corpus remain to be
verified. Keep unknown/deviation labels auditable, never use canonical labels
to fill observed ones.

If L2-ARCTIC cannot meet the primary gate with its manual annotations, use
new consented adult recordings of minimal pairs, nonwords, and natural variants
with heard-phone labels from independent annotators. Do not relax the gate or
claim that an automatically labelled substitute qualifies. The dataset study is
research, not clinical diagnosis.

References:
- Zhao et al., L2-ARCTIC: A Non-native English Speech Corpus, Interspeech 2018, DOI 10.21437/Interspeech.2018-1110; [dataset](https://psi.engr.tamu.edu/l2-arctic-corpus/).
- [TSP comparator and data license](https://github.com/jamesondh/chimera-vocal-synth/blob/main/docs/speech-comparison.md).
- [Buckeye corpus description](https://buckeyecorpus.osu.edu/corpusinfo); [required registration/licence](https://buckeyecorpus.osu.edu/home).
- [MRP Corpus paper](https://www.mdpi.com/2079-9292/15/17/3873).
- [SpeechOcean762](https://huggingface.co/datasets/mispeech/speechocean762).
- [Pasketti data details](https://www.drivendata.org/competitions/309/childrens-phonetic-asr/page/979/); [phonetic model](https://huggingface.co/drivendata/pasketti-phonetic).

## Literal substitution audit (predeclared before licensed corpus access)

The original 200-per-class / 20-speaker contrast gate can be met by canonical
pronunciations alone. The goal is to distinguish pronunciations such as
"wabbit" and "rabbit", so **separate the observed-class gate from the changed
pronunciation gate**. Run the scorer-only `literal_audit.py` against the
manually annotated test manifest *before* generating predictions. Report
distinct speaker coverage for each primary phone, not only the union.
For a broad R/W comparison seek 200 tokens and 20 speakers per observed class.
For a bidirectional R↔W substitution claim, predeclare a minimum of 30
unambiguous edited onsets and five speakers per direction. These are minimum
coverage safeguards, not power calculations or success criteria. If sparse,
report counts, do not claim literal substitution validation; acquire a
separate consented, blinded-annotation panel. Report each direction separately.

On definite substitutions count predictions that follow the heard phone,
revert to the canonical phone, abstain, or return something else. A
canonical-only oracle has zero heard-phone accuracy on definite substitutions.
For directions meeting minimum coverage, report a 1,000-draw speaker-cluster
bootstrap interval of heard-phone accuracy (seed 2026).
Do not pass expected labels, raw labels, or the identity of edited examples
to a model. Standard contrast scores remain useful but do not alone pass
the literal-pronunciation test. For sequence PER report the original pooled
score with unresolved reference count and the fully resolved-utterance
sensitivity score; an unknown-reference/unknown-prediction match is not a
successful literal identification. This filter uses annotations only and
must not replace the pooled score. No phone-level alignment of two sequence
lists is assumed (insertions and deletions make positional matches invalid).

```sh
python literal_audit.py --manifest /tmp/l2-test.jsonl --registry /tmp/l2-registry.json \
  --out /tmp/literal-coverage.json
# After predictions are frozen, use the same manifest and exact IDs.
python literal_audit.py --manifest /tmp/l2-test.jsonl --registry /tmp/l2-registry.json \
  --task contrast --predictions /tmp/contrast-predictions.jsonl --out /tmp/literal-results.json
```

The [publisher's public example](https://psi.engr.tamu.edu/l2-arctic-corpus-docs/)
was used to exercise the actual importer and WAV verification: 1 utterance,
1 unchanged W onset, 0 directed R/W substitutions. Its R→schwa edit is
preserved in the sequence reference and not incorrectly treated as a W onset.
The aggregate smoke report is in
[reports/public-example-literal-audit.json](reports/public-example-literal-audit.json).
It cannot establish sample size or accuracy; the licensed complete corpus
remains uninspected. No recordings or annotation files are committed.

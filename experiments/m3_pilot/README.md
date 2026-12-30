# M3 pilot — physical inversion stress check

The full M3 gate requires at least 100 **independent**, known-control CHIMERA
targets. This pilot instead reuses the already-seen 24-tone Rust fixture in
`tests/fixtures/fit.json` (pinned source eed4a5ff2695) and varies starting
conditions and the observation. It is an optimizer / nuisance-model stress
check, not a held-out test or phoneme recognition.

Use three normalized bounded geometry controls (jaw, lip aperture, larynx)
with a bounded positive nuisance source-flow gain; all other source, anatomy
and controls are fixed to the fixture. The three predefined perturbed starts
do not equal the true pose. We fit 30 L-BFGS iterations using the existing
differentiable ExactGeometry and frozen-block Renderer. Report spectral
residual, magnitudes, complex residual, parameter error relative to physical
range, and gain separately. Do not equate loss reduction with recovered
anatomy. The true parameters are used only for comparing recovery and fixed
fixture source/remaining controls, never to initialize the free controls.

Nine runs: three clean starts, two 1.4× amplitude starts, one 8-sample
(0.5 ms) zero-padded delay with each of phase-sensitive and magnitude-only
losses, and two 8 kHz down/up sampled observations, compared directly to
the unfiltered candidate model. The latter is deliberate observation mismatch,
not a matched-bandwidth model.

## Results

All nine fits stayed within the declared numerical bounds; this does not
prove physiological validity or unique recovery. Two clean starts converged
to about 6.01e-8 spectral loss and 0.014% **mean normalized anatomical control
error**; another clean start reduced loss by 94.9% but had 10.82% mean control
error and ended at loss 0.0892. An identical good start recovered the 1.4×
gain to about 1.39955, while the other landed in a worse basin.
The 0.5 ms delay changed mean control error from about 0.014% clean to 5.70%
with the phase term, whereas magnitude-only from the same start returned
0.018% error. The magnitude-only loss is not numerically comparable to the
phase-weighted objective; compare parameter errors instead. Bandwidth mismatch
raised error to 8.48% and 19.94% across the two starts.

These results motivate explicit gain/delay/bandwidth nuisance modeling,
multiple starts, and reporting geometry uncertainty independently of spectral
fit. They do not prove global non-identifiability, nor that phase should always
be discarded (it can help when clock alignment is known). No control ranges
were tuned on human data. Next, regenerate independently varied targets from
the pinned Rust oracle before running the predeclared M3 gate.

## Reproduce

From repository root, using the existing PyTorch install plus NumPy/SciPy:

```sh
python -m pip install -e .
python -m pip install numpy==2.3.5 scipy==1.17.0
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 python experiments/m3_pilot/pilot.py \
  --steps 30 --out /tmp/ctract-m3-pilot.json
(cd experiments/m3_pilot && python -m unittest -v test_pilot.py)
```

The measured [results](results.json) include code/fixture hashes, versions,
runtime and every run including failures to recover the true controls. No
recordings, new dependencies in the core package, or solver edits.

# sleep-complexity-benchmark

**Do EEG "information" markers really track conscious state — or just the analyst's choices?**

A reproducible, open benchmark of popular EEG markers of consciousness
(Lempel-Ziv complexity, permutation entropy, spectral exponent, spectral entropy)
on **real overnight EEG** from the public [Sleep-EDF database](https://physionet.org/content/sleep-edfx/),
run across a *multiverse* of reasonable analysis pipelines.

> Status: v0.1 — code, tests and pilot results (5 subjects).

---

## The question

Consciousness researchers increasingly use signal-complexity measures as markers of conscious
state: they drop in deep sleep and anaesthesia and rise in wakefulness
(e.g. the Perturbational Complexity Index, Casali et al., 2013). These measures quantify
*structure in a signal as seen by an external observer*. Whether that structure is information
*for the brain itself* is a different question, one raised sharply by Peter U. Tse's view that
information only exists relative to a system that decodes and uses it.

This project does not try to settle that debate. It asks two concrete, testable questions
that any marker must pass before it can carry theoretical weight:

1. **Separability** — does the marker separate wakefulness from deep (N3) sleep in every subject?
2. **The REM test** — in REM sleep the body is asleep but dreaming brings experience back.
   Does the marker place REM next to **wake** (tracking experience) or next to **N3**
   (tracking behavioural arousal)? → `rem_index`: 0 = like N3, 1 = like wake.

And, crucially:

3. **Robustness** — do the answers survive the arbitrary choices an analyst makes
   (filtering, epoch length, parameters)? Every combination is run and the **spread** is reported
   (multiverse analysis, Steegen et al., 2016). A marker whose verdict flips with a filter setting
   cannot ground a theory of consciousness.

A simple **relative delta power** baseline is included: a sophisticated complexity measure
should at least beat it.

## Markers

| Family | Variants | Reference |
| --- | --- | --- |
| Lempel-Ziv complexity (LZc) | median / mean binarisation | Lempel & Ziv, 1976; Kaspar & Schuster, 1987 |
| Permutation entropy | order 3, 4, 5 | Bandt & Pompe, 2002 |
| Spectral exponent (1/f slope) | 30–45 Hz, 20–45 Hz fit | Gao et al., 2017; Lendner et al., 2020 |
| Spectral entropy | 0.5–45 Hz | — |
| Relative delta power (baseline) | 0.5–4 Hz / 0.5–45 Hz | — |

Multiverse: 3 filters (none, high-pass 0.5 Hz, 1 Hz) × 2 epoch lengths (30 s, 10 s) × marker variants.

Statistics are computed **per subject first**, then summarised across subjects, so that thousands of
epochs from the same night are not treated as independent observations.

## Quick start

```bash
conda env create -f environment.yml
conda activate scbench
pytest                                   # unit tests on synthetic signals
scbench run --subjects 0 1 2 3 4         # downloads ~50 MB per subject from PhysioNet
scbench figures
scbench run --subjects 0 1 2 3 4 --channel Pz-Oz --out results/pz-oz   # posterior channel
```

> **Windows:** if Python crashes with `Windows fatal exception: code 0xc06d007f`, another Python
> installation's maths libraries are being loaded. Activate the environment first
> (`conda activate scbench`) or prefix commands with `conda run -n scbench`.

Outputs in `results/`:

- `metrics.csv` — every subject × pipeline × marker
- `summary.csv` — per marker: median separability, REM index and their range across pipelines
- `stage_profiles.png`, `multiverse.png`

Use the markers in your own code:

```python
from scbench import lempel_ziv, permutation_entropy, spectral_exponent
lempel_ziv(eeg_epoch)                      # ~1 for noise, ~0 for a regular signal
spectral_exponent(eeg_epoch, sfreq=100)    # slope of the log-log spectrum, 30-45 Hz
```

## Results (preliminary: 5 subjects, night 1)

> n = 5 is a pilot. The numbers below show what the pipeline finds, not a settled conclusion.

**Frontal channel (Fpz-Cz)**

| Marker | Wake vs N3 separability | Range across pipelines | REM index | Range across pipelines |
| --- | --- | --- | --- | --- |
| Permutation entropy | 0.999 | 0.004 | 0.83 | 0.04 |
| Lempel-Ziv | 0.973 | 0.078 | 1.10 | 0.30 |
| Relative delta (baseline) | 0.880 | 0.108 | 3.20 | 1.44 |
| Spectral exponent | 0.803 | 0.260 | −0.25 | 1.04 |
| Spectral entropy | 0.777 | 0.235 | 2.37 | 1.17 |

**Posterior channel (Pz-Oz)**

| Marker | Wake vs N3 separability | Range across pipelines | REM index | Range across pipelines |
| --- | --- | --- | --- | --- |
| Permutation entropy | 0.996 | 0.007 | 0.52 | 0.07 |
| Lempel-Ziv | 0.993 | 0.030 | 0.46 | 0.08 |
| Relative delta (baseline) | 0.948 | 0.032 | 0.56 | 0.04 |
| Spectral entropy | 0.908 | 0.059 | 0.67 | 0.15 |
| Spectral exponent | 0.738 | 0.194 | −0.53 | 0.29 |

![Markers by sleep stage, Fpz-Cz](results/stage_profiles.png)
![Multiverse, Fpz-Cz](results/multiverse.png)

**What the pilot suggests**

1. **Entropy-type markers are the most reliable.** Permutation entropy separates wake from deep
   sleep almost perfectly in every subject, and its verdict barely moves across 18 pipelines.
2. **"REM looks like wake" may be an eye-movement effect.** On the frontal channel, Lempel-Ziv
   and permutation entropy put REM next to wake (index ≈ 0.8–1.1). On the posterior channel,
   which picks up far less ocular activity, REM falls halfway between deep sleep and wake
   (≈ 0.5). Before reading REM complexity as a signature of dream experience, ocular artefacts
   must be ruled out.
3. **The spectral exponent puts REM *below* deep sleep** (negative index) on both channels,
   consistent with Lendner et al. (2020). But it is the most pipeline-dependent marker here, and
   at 100 Hz sampling its fit range sits close to the Nyquist limit.
4. **Frontal recordings break the simple spectral measures.** Ocular activity inflates
   low-frequency power during wake, so the delta baseline and spectral entropy stop ordering the
   stages sensibly on Fpz-Cz (REM index > 1). On Pz-Oz they behave normally.

Next steps: all subjects in the cassette study, regression against age, and an explicit
ocular-artefact control.

## Limitations

- Single bipolar channel (Fpz-Cz by default; Pz-Oz available) sampled at 100 Hz, which caps the
  spectral-exponent fit at 45 Hz.
- Sleep stage is a proxy for conscious state: dreams are frequent in REM but also occur in NREM,
  and Sleep-EDF has no dream reports.
- Sleep Cassette subjects span 25–101 years; age is a likely confound for spectral measures.

## Data and references

- Kemp B. et al. (2000). Analysis of a sleep-dependent neuronal feedback loop. *IEEE Trans Biomed Eng* 47(9).
- Goldberger A. et al. (2000). PhysioBank, PhysioToolkit and PhysioNet. *Circulation* 101(23).
- Bandt C. & Pompe B. (2002). Permutation entropy. *Phys Rev Lett* 88, 174102.
- Casali A. et al. (2013). A theoretically based index of consciousness. *Sci Transl Med* 5(198).
- Gao R., Peterson E. & Voytek B. (2017). Inferring synaptic excitation/inhibition balance from field potentials. *NeuroImage* 158.
- Lendner J. et al. (2020). An electrophysiological marker of arousal level in humans. *eLife* 9:e55092.
- Steegen S. et al. (2016). Increasing transparency through a multiverse analysis. *Perspect Psychol Sci* 11(5).
- Tse P. U. (2013). *The Neural Basis of Free Will: Criterial Causation*. MIT Press.

## Author

David Castro Melián — biologist (ancient DNA metagenomics → computational neuroscience).
MIT licence.

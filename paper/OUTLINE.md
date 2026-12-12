# Paper outline

**Status:** skeleton. Every number below is either cited to a file in `results/`
or marked **MISSING** with the experiment that produces it. Nothing here is
written as prose yet, on purpose: the argument has to hold before the sentences
are worth writing.

---

## The claim

> Multi-objective sequence design over ProteinMPNN and ThermoMPNN does not
> outperform a greedy single-mutation stability baseline on IsPETase, under
> matched compute and against four randomization nulls.

Read what that does *not* say. It does not say the designs work, that any
variant degrades PET, or that multi-objective design fails in general. It says
one specific pipeline, on one protein, loses to something that costs nothing —
and that the comparison was run properly.

**Why this is publishable.** Papers in this area report a Pareto front and stop.
The no-search baseline is the control most of them skip. We built it, it beat
us, and we are reporting that rather than the front.

**Why the alternative claim is not available.** No variant has been synthesised.
No catalysis has been measured. "We designed a better PETase" cannot be
supported by anything in this repository and would be rejected on sight.

---

## Venue

| | |
|---|---|
| **First** | A machine-learning-for-structural-biology workshop (NeurIPS MLSB, ICLR GEM). Short format, negative results welcome, no wet-lab expectation. |
| **Alongside** | bioRxiv preprint, same text. |
| **Not** | A protein-engineering journal. They will ask for expressed protein and melting temperatures, correctly. |

---

## Sections

### 1. Problem

PET's glass transition is 65–70 °C; IsPETase unfolds at 46–48 °C. The gap is the
design target. One paragraph, no novelty claims.

**Have:** citations only.

---

### 2. Methods

- Backbone 6EQE chain A, residues 29–293.
- Catalytic triad Ser160 / Asp206 / His237 frozen; `load_target` refuses to
  build a target if the triad is wrong or if Biopython and ProteinMPNN disagree
  residue by residue.
- Objectives, all minimised: `mpnn_nll` (ProteinMPNN, averaged over 8 fixed-seed
  decoding orders), `ddg` (ThermoMPNN site-saturation table), `neg_n_mutations`.
- NSGA-II, `pop_size=40, n_gen=25, max_mutations=10`.
- Four nulls: uniform, ProteinMPNN prior, ThermoMPNN residue prior, ThermoMPNN
  residue+position prior.

**Have:** all of it, in code.
**Needs writing:** the two numbering systems and the ±29 offset deserve a
footnote. It is the bug most likely to be repeated by a reader.

---

### 3. The stability model carries real signal

13 of 14 published thermostabilising mutations ranked above median of 5,035
substitutions, zero-shot. p = 0.0009.

**Have:** `results/thermompnn_validation.md`.
**Note:** this validates ThermoMPNN, not our search. Say so in the text, or a
reviewer will say it for you.

---

### 4. Main result — the baseline dominates

| | mpnn_nll ↓ | ddg ↓ | Known mutations |
|---|---|---|---|
| Greedy baseline, 9 mutations | **1.3601** | **−11.971** | N233K |
| Search, best foldability | 1.3607 | −1.172 | none |
| Search, best stability | 1.3973 | −3.413 | none |
| Wild type | 1.3779 | 0 | — |

Baseline dominates **16 of 16** front members. 3.5× more stabilising than the
front's best, while also folding better.

**Have:** `results/baseline_comparison.md` (single run, seed 1), reproduced
exactly on 2026-12-12 — same nine mutations, same ddG, same foldability.
**MISSING:** the same comparison across seeds. One front is an anecdote at the
level of the method, the same way one run was an anecdote at the level of a
mutation. → **Cell 20, `matched` arm.**

---

### 5. What the three defences are worth

The whole reason this is a paper and not a complaint. Four arms, one change
each, same seeds, from `polyphage/experiments.py`:

| Arm | Tests the claim that | Status |
|---|---|---|
| `matched` | — (reference) | **MISSING** |
| `budget-10x` | 1,000 evaluations is a sample, not a search | **MISSING** |
| `greedy-seeded` | the operators are too local to reach a 9-position combination | **MISSING** |
| `no-novelty` | `neg_n_mutations` buys front spread with useless mutations | **MISSING** |

**The one that can overturn the paper:** `greedy-seeded`. If starting *at* the
baseline produces something that dominates it, the claim becomes "a refiner, not
a discoverer" — a smaller paper, still honest, and it must be written that way.

→ **Cell 20.** Writes `results/arms.json`.

---

### 6. Replication and nulls

Across 20 seeds: front size mean 12.2 (range 3–21), diversity 7.1, 5/20 = 25%
of seeds recovered a published mutation against a 2.51% chance rate,
p = 1.1 × 10⁻⁴. D186H clears all four nulls.

**Have:** `results/replication_20seeds.md`, reproduced in full on 2026-12-12
under a recorded environment — every count, interval and verdict identical,
only the Monte-Carlo null rates differing in the third decimal.
**Framing:** this is the strongest pro-search evidence in the repository and it
is still weaker than the baseline, which recovers a known mutation every run,
deterministically. The section exists to be honest, not to rescue the method.

---

### 7. Does the active site survive?

Fold the top candidates, measure Ser160 OG → His237 NE2, report how many
candidates keep a plausible triad.

**MISSING, and it gates the rest.** `polyphage/geometry.py` is written and
tested; it has never been run. If the triad does not survive, every candidate
on the front is void and sections 4–6 are comparing two ways of producing
rubbish — which is a different, shorter paper.

→ **Cell 19.** Run this *first*.

---

### 8. Limitations

Written as its own section, not buried:

1. Summed ddG assumes additivity. ThermoMPNN is trained on single point mutants;
   a 9-mutation stack is the regime where that assumption is least safe, and the
   baseline exploits it harder than the search does.
2. No catalysis is measured anywhere. ddG is folding stability, not activity,
   and rigidifying a protein can stiffen the site it needs for chemistry.
3. N233 in the greedy set sits next to the catalytic His237. Neither method
   would notice an active-site disruption.
4. One protein, one backbone. Nothing here generalises without testing it.
5. No wet-lab validation. None is planned.

---

### 9. Reproducibility

Pinned upstream commits, one seed block covering `random`/`numpy`/`torch`, an
environment record written beside every run, and a lock file generated from an
environment that worked. Every result file carries the code SHA that produced it.

**Have:** `polyphage/provenance.py`, `requirements-colab.txt`, and
`results/reproduction_2026-12.md` — the October three-objective front reproduced
16/16 identical on 2026-12-12 under a recorded environment, first attempt.

That record is the section's strongest sentence, with one caveat written into it:
October's environment was never captured, so the two stacks almost certainly
differed but cannot be shown to have differed. Do not overstate it.

---

## Critical path

1. **Cell 19** — geometry screen. Gates everything. If it fails, the paper
   changes shape, so run it before spending GPU hours on section 5.
2. **Cell 20** — the four arms. ~1.5 h.
3. Commit `requirements-colab.txt` and the generated `results/` files.
4. Write sections 4, 5 and 7 against real numbers.
5. Sections 1, 2, 3, 6, 8, 9 can be drafted now — they depend on nothing
   outstanding.

## Rules for the write-up

- No claim stronger than its control supports.
- Every number cites the file and SHA that produced it.
- The limitations section is written before the abstract, not after.
- If `greedy-seeded` wins, the claim changes. Do not keep the title and bury
  the result.

# `CheapCI(reference, ...)` — the optional pre-optimization

A cheap selected CI [[90]](../../references.md#r90)[[91]](../../references.md#r91) inside
the shared orbital optimizer: the raw spinor guess in, physical active orbitals out. Its two
products feed the stages after it — the rotated orbitals (natural in the active space) start
the [`CASSCF`](CASSCF.md), and the entanglement data
[[109]](../../references.md#r109)[[110]](../../references.md#r110) is active-space evidence.
A `CASSCF` built on this stage inherits the orbitals and the active space stated here,
unless told otherwise.

`reference` is a [`Reference`](Reference.md).

⚠ **The pre-optimizer's total energy means nothing** and is deliberately not an attribute.
What it claims — and what is asserted — is that the *occupations* converge long before the
energy does, which is what makes it useful for selecting orbitals.

**After `.run()`:** `.orbitals`, `.occupations`, `.natural_occupation`, `.entropy`,
`.mutual_information`, `.suggested_active()`,
the full result as `.result`, and (with `avas=`) the AVAS result as `.avas`.

## Quick reference

**The active space** — exactly one of `active=`, `character=`, `avas=`, as on
[`CASSCF`](CASSCF.md), with `n_active=`, `n_active_elec=`, `threshold=` where they apply.
⚠ This is the stage `avas=` belongs on when a pre-optimization is wanted: AVAS works from
the reference's integer occupations, and is refused on a `CheapCI` *upstream* of a CASSCF
(the cheap CI's natural occupations are all distinct, so the rotation would be the
identity).

**The optimization** (from `kuiva.mcscf.preopt.preoptimize`)

| option | default | meaning |
|---|---|---|
| `n_states` | `1` | states in the cheap average; also an `EnergyWindow` ([CASSCF](CASSCF.md#choosing-the-states-by-an-energy-cutoff)), resolved on the *selected* space at the first solve, **held** for this stage's own orbital loop, and resolved once more at the returned orbitals — the pre-optimization is qualitative and its count is an estimate. A per-irrep mapping is not supported here. `.n_states` is that last count, `.window` the resolution and `.spectrum_cm` the relative spectrum a downstream windowed stage takes its first rung from |
| `allow_degenerate_cut` | `False` | ⚠ a selection splitting a degenerate orbital group is refused ([active-spaces](../../methods/active-spaces.md#active-spaces)) |
| `max_iter` | `20` | macro-iteration budget |
| `mode` | `"quasi-newton"` | the orbital step engine |
| `conv_grad` | `1e-3` | gradient convergence — deliberately loose; occupations are what must converge |
| `natural_spinors` | `True` | return natural spinors in the active space |
| `space_policy` | `"event"` | how determinant re-selection meets the optimizer: event-gated by default |
| `freeze_determinants` | `None` | pin the determinant space across iterations |
| `tau`, `event_interval` | `1e-6`, `1` | the event-gating controls |
| `report` | `True` | the standard output blocks |

**The selected CI** (from `kuiva.mcscf.preopt.cheap_ci`)

| option | default | meaning |
|---|---|---|
| `max_determinants` | `6000` | ceiling on the selected space |
| `max_reference` | `500` | ceiling on the reference set |
| `max_excitation` | `2` | `1` (singles) or `2` (singles and doubles) out of the generators; higher values act as `2` |
| `selection_rounds` | `2` | selection/diagonalization rounds |
| `max_generators` | `200` | bounded generator set (the ASCI-style selection [[91]](../../references.md#r91)) |
| `ensemble_selection` | `True` | select for the state ensemble rather than the ground state |
| `state_weights` | equal | the ensemble weights. Refused beside a window |
| `seed` | `None` | determinants kept whole through the selection; `max_determinants` then bounds what is added to them |
| `with_2rdm` | `True` | build the 2-RDM (needed by the orbital step) |

## What comes out

```python
pre = kuiva.CheapCI(ref, character=("Ti", "d"), n_active=10, n_active_elec=1).run()
pre.suggested_active()        # fractionally occupied spinors — a LOWER BOUND, not an answer
```

- ⚠ **`suggested_active()` is a lower bound by construction**: occupation-based selection
  [[108]](../../references.md#r108)[[113]](../../references.md#r113) cannot flag an empty
  orbital that a better treatment would populate. Combine it with orbital character and
  near-degeneracy. The concrete case: it will **never** suggest a double shell — the correlating
  shell is empty at this level of treatment (~1e-4 occupations) — so a double shell has to be
  asked for (`avas=dict(..., n_shells=2)`). It keeps the spinors whose `.occupations` value lies
  strictly between 0.02 and 0.98 (`window=`), optionally also above an `entropy_threshold=`, and
  refuses a window edge that cuts a group of equal occupations (`allow_degenerate_cut=True`
  proceeds). `.occupations` belongs to the returned orbitals one by one; `.natural_occupation`
  is the eigenvalue spectrum, and for a truncated CI the two differ slightly.
- `.spectrum_cm` is the **handoff**: a downstream `CASSCF` given the same window takes its
  ladder's first rung from this spectrum, re-resolved against that window. ⚠ A rung, never a
  verdict — a truncated CI in a truncated space is qualitative, which is exactly what a first
  rung is for, and the rule is then run on the full solver's own spectrum.
- `kuiva.rdm.fiedler_order(pre.mutual_information)` is the Fiedler ordering
  [[111]](../../references.md#r111)[[112]](../../references.md#r112) of the active spinors by
  mutual information.
- **Exact Kramers pairing is restored on the orbitals before they leave this stage**: the
  truncated cheap CI's determinant space is not closed under time reversal, so its orbitals
  legitimately drift off pairing — while everything downstream (the state-averaging gate, a
  contiguous-pair active space) assumes the pairing convention exactly. Chaining this stage
  into a CASSCF therefore needs no repair of its own.

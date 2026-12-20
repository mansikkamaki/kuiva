# `CASSCF(upstream, ...)`

State-averaged two-component CASSCF [[93]](../../references.md#r93)[[106]](../../references.md#r106)[[107]](../../references.md#r107)
— the calculation this program exists for. `upstream` is a finished
[`Reference`](Reference.md) or [`CheapCI`](CheapCI.md); built on a `CheapCI`, the stage
starts from its rotated orbitals and — when no space is requested here — inherits its active
space unchanged.
A restated `character=` is refused on an inherited space, because a character selection reads its populations
off the reference's own SCF orbitals and these have moved (`active=` is the form that is a
statement about the orbitals at hand). Its CI roots *are* the spin–orbit eigenstates; there is no separate
spin–orbit mixing step afterwards.

**After `.run()`:** `.energy` (state-averaged, Eh), `.energies` (total state energies,
ascending), `.coeff` (converged spinors, AO basis), `.converged`, `.active`, `.solver`, and
per-solver results — `solver="ci"`: `.outcome`, `.orbital` (the optimizer's result, with
`.time_odd_curvature` and `.kramers_released`), `.boundary`, `.boundary_initial`.
With `project_from=`: `.projection`. Plus
`.spin_analysis()` and `.assign()` (below).

## Quick reference

**The active space** — exactly one of the three selection forms; there is no default,
because an active space is a physical statement (elaboration:
[workflows](../../guide/workflows.md#active-spaces-beyond-the-simple-case))

| option | meaning |
|---|---|
| `character=` | `(atom, l)` with `n_active=` (and `n_active_elec=`): the lowest Kramers pairs of that character; a list of `(atom, l, n_spinors[, skip_pairs])` fragments unions selections; `atom` may be a sequence of pooled centres; `threshold=` is the Löwdin cut. ⚠ An integer `atom` is a **0-based** index, unlike the 1-based numbers of a per-atom basis or `configuration=`, and an element symbol works only where the element occurs once |
| `active=` | explicit spinor indices (or a resolved `ActiveSpace`) |
| `avas=` | `dict(atom=..., l=..., threshold=0.2, n_shells=1, max_pairs=None)` (or `shells=[(atom, l), ...]`, and `n_pairs=` in place of `threshold=`): the AVAS projection [[89]](../../references.md#r89); needs `atomic_reference=True` on the front end and a `Reference` upstream |
| `allow_degenerate_cut=` | `False`: ⚠ a selection that splits a degenerate orbital group between spaces is **refused** ([active-spaces](../../methods/active-spaces.md#active-spaces)); `True` proceeds deliberately. Also on `CASCI` and `CheapCI` |

**The states**

| option | default | meaning |
|---|---|---|
| `n_states` | `1` | a count; an `EnergyWindow` (below); or — with point-group labels present — a per-irrep mapping `{irrep: n}`, which may hold one window beside fixed counts |
| `weights` | equal | state-average weights; ⚠ equalized inside a degenerate block by the gate, and a count that splits a Kramers pair is refused. Refused beside a window |
| `boundary_check` | `8` | extra roots solved (and discarded) to measure the state-average boundary gap, at the starting **and** converged orbitals; `0` switches the diagnostic off. Advisory — it never kills a run. Refused beside a window, which *is* the boundary measurement. Its extra roots are solved with generic starting vectors, so a gap it reports cannot be an artefact of a warm start that was blind to a sector |
| `preserve_symmetry` | `False` | mask inter-irrep orbital rotations, so the labels stay exact at convergence. ⚠ A constraint: converges to the lowest *symmetric* solution |
| `classify` | `True` | the non-abelian classification of converged degenerate blocks (where active) |

**The solver**

| option | default | meaning |
|---|---|---|
| `solver` | `"ci"` | `"ci"`: conventional complex determinant CI |
| `solver_options` | `{}` | per-solver, see below |

**The orbital optimizer** (remaining keywords pass through to it)

| option | default | meaning |
|---|---|---|
| `mode` | `"auto"` | `"quasi-newton"` (L-BFGS [[104]](../../references.md#r104)[[105]](../../references.md#r105)), `"second-order"` (augmented Hessian [[96]](../../references.md#r96)[[97]](../../references.md#r97)[[98]](../../references.md#r98)), or `"auto"` — the robust default, escalating on the **gradient** trajectory |
| `second_order_start` | `0.0` | under `"auto"`, also switch to the second-order step once the gradient norm falls below this; `0.0` leaves only the stall test |
| `max_iter` | `50` | total macro-iterations (counted **across** a restart, and across the rounds of an energy window) |
| `conv_grad` | `1e-4` | orbital gradient convergence |
| `conv_energy` | `1e-8` | energy-change convergence (both must be met) |
| `max_step` | `0.20` | trust-region step bound [[102]](../../references.md#r102) |
| `memory` | `10` | L-BFGS history length |
| `active_active` | `False` | active–active rotations (redundant for a full CI; opt-in) |
| `kramers_rotation` | `"auto"` | constrain the rotation so Kramers-paired orbitals stay paired, and every orbital space stays time-reversal closed. `"auto"` constrains wherever the incoming orbitals are paired; `True` refuses an unpaired set rather than pretending; `False` is the unconstrained rotation. ⚠ A constraint: the lowest *symmetric* solution, unless the stability test below releases it ([casscf](../../methods/casscf.md#keeping-the-orbitals-kramers-paired)) |
| `kramers_stability` | `"auto"` | at the converged point, measure the lowest curvature of the orbital Hessian along the time-odd rotations the constraint forbade, and **release** the constraint where it is negative (an even active electron count only). `"auto"` measures where a release could act, `True` measures wherever the rotation was constrained and reports, `False` never measures. An explicit `kramers_rotation=True` is never released. Costs typically 20–30 Hessian-vector products once ([casscf](../../methods/casscf.md#releasing-the-constraint-is-the-symmetric-solution-a-minimum)) |
| `callback` | `None` | `callback(info)` after every macro-iteration; returning `False` stops the run |

⚠ **It is the orbital problem that decides `mode`, not the CI cost**: `mode="second-order"` is
the right explicit choice for a heavy element or a large state average — a caller decision,
deliberately not inferred. Under `"auto"`, give `max_iter` room to survive the escalation delay:
the gradient trajectory is judged over 15 macro-iterations.

**Lifecycle** (full treatment: [running on clusters](../../guide/clusters.md))

| option | default | meaning |
|---|---|---|
| `checkpoint` | `None` | schema-versioned HDF5, written every macro-iteration under the adaptive budget; the converged write ignores the cadence rules, and only the size budget can stop it (with a warning) |
| `restart` | `None` | resume a run; the file **checks** the restated settings — a different active space or state average is refused |
| `checkpoint_options` | `{}` | the cadence knobs: `budget_gb` [GB], `min_interval` [s], `cost_fraction`, `ci_vectors` |
| `deadline` | `None` | `None` / a duration / `"slurm"` / `"queue"` / `"auto"`; resolved at construction |
| `signals` | `None` | `True` (TERM/USR1/USR2) or a sequence of names; resolved at construction |
| `project_from` | `None` | start from a finished stage of the same molecule in a **different basis**; `projection=dict(carry=, scheme=, repair_pairing=)` configures it ([workflows](../../guide/workflows.md#a-casscf-from-a-different-basis-set-project_from)) |
| `report` | `True` | the standard output blocks |

## `solver="ci"`: the conventional CI

`solver_options` go to the full-CI solver:

| option | default | meaning |
|---|---|---|
| `conv_tol` | `1e-8` | Davidson convergence [[192]](../../references.md#r192)[[193]](../../references.md#r193) |
| `max_iter` | `300` | Davidson iteration budget |
| `max_subspace`, `block` | auto | subspace and block-size controls |
| `backend` | `None` | kernel-backend override for this solve |
| `kramers` | `"general"` | `"restricted"`: the time-reversal-adapted eigensolver [[58]](../../references.md#r58)[[60]](../../references.md#r60) — odd electron counts only, ~1.9× less CPU from three averaged Kramers pairs up (⚠ measurably *slower* at two), needs an even `n_states`, refuses non-Kramers-paired integrals, and does **not** raise the memory ceiling |
| `enforce_kramers` | `True` | check (never assume) the time-reversal symmetry of the active integrals at every solve |
| `degeneracy_tol` | `1e-6` | the degenerate-block grouping tolerance the averaging gate uses |
| `on_split` | `"raise"` | what a count that splits a Kramers pair (odd electron counts) does: `"raise"` refuses, `"warn"` proceeds with a warning |
| `warm_start` | `True` | reuse the previous macro-iteration's vectors |

The conventional-CI active-space ceiling is a **memory** bound on the determinant count
(20–22 half-filled spinors at an 8 GB limit; it moves with the limit, and dilute or
nearly-full spaces run well past it), enforced before the first allocation; the hard limit
is 64 spinors.


## Choosing the states by an energy cutoff

```python
cas = kuiva.CASSCF(ref, character=("Ti", "d"), n_active=10, n_active_elec=1,
                   n_states=kuiva.EnergyWindow(2000)).run()
cas.n_states          # the count the cutoff resolved to
cas.window            # the resolution: rungs, witness gap, spill, the two edge states
cas.window_initial    # the resolution at the STARTING orbitals — where the first rung came from
cas.rounds            # one entry per resolve-optimize-re-resolve round
```

`kuiva.EnergyWindow(cutoff, unit="cm^-1", *, manifold_gap=50.0, gap_unit=None, initial=None, max_states=64, max_rounds=4)`
is the third form of `n_states`: average over every state within `cutoff` of the lowest,
extended to the top of any manifold the cutoff falls inside. It is re-exported at the top level
because it is typed in the input of every windowed calculation. `unit` accepts `"cm^-1"`,
`"eV"`, `"meV"`, `"K"`, `"Eh"`, `"kJ/mol"`, `"kcal/mol"` and the usual spellings of each;
`gap_unit` defaults to `unit`.

| option | default | meaning |
|---|---|---|
| `cutoff`, `unit` | — , `"cm^-1"` | the window above the lowest state |
| `manifold_gap`, `gap_unit` | `50.0`, `= unit` | consecutive gaps narrower than this chain into one manifold, which is taken whole. The same number that makes a boundary unambiguous, so a resolved cut is clean by construction |
| `initial` | `None` | the ladder's first rung, overriding every estimate (a space small enough to diagonalize outright, 250 determinants, is solved whole instead) |
| `max_states` | `64` | the cap. ⚠ Chaining to it is **refused, never rounded** |
| `max_rounds` | `4` | rounds allowed before the verdict is reported as ambiguous |

Before `.run()` the stage's `.n_states` is `None` and `.window_request` holds the request;
after it, `.n_states` is a number like any other, so every downstream stage is unaffected.
⚠ **The count is resolved at fixed orbitals and held for a whole orbital optimization** — it
may change only between rounds, `max_iter` is the budget across rounds, and a window that
resolves to `n` and stays there reproduces the `n_states=n` run step for step.
The rule, the ladder, the dead band and the ambiguous-window report are in
[casscf](../../methods/casscf.md#resolving-the-count-from-an-energy-cutoff).

## Restart, materialization, and the state average

`restart=` resumes a *running* optimization: the file's system fingerprint must match, the
active space may be omitted (it comes from the file) but a restated one that disagrees is
refused, and ⚠ **a different `n_states`/`weights` is refused** — including one merely left out,
which means `n_states=1`, so restate both — because a different state average is a different
calculation, not a different chart of this one. Starting a *new* average from converged orbitals
is `api.casscf(reference, coeff=..., active=...)` (the stage takes its orbitals from its
upstream and has no `coeff=`), not `restart=`. A run whose count came from a window is checked
the same way: the file records the resolved count **and** the cutoff, the restart takes the
count from the file — the interrupted calculation ran at one count — and what is compared is the
window.

`CASSCF.from_checkpoint(path, reference, *, n_states=None, weights=None, solver_options=None, boundary_check=None, require_converged=True, report=True, classify=True)`
materializes a **finished** run — no macro-iterations; the states are re-solved at the stored
orbitals, seeded by the stored CI vectors; `n_states`/`weights` default **from** the file (an
`EnergyWindow` is refused here: a materialization configures nothing and resolves nothing — the
count comes from the file and the window rides along as provenance). The result is an ordinary
`CASSCF`, so every downstream stage takes it unchanged. ⚠ Only the converged-orbital boundary
diagnostic comes back — the starting-orbital one belongs to the run that wrote the file.
Details: [clusters](../../guide/clusters.md#restarting).

## After the run: `spin_analysis()` and `assign()`

```python
cas.spin_analysis().report()      # <S^2> per degenerate block
cas.assign()                      # a term-label OFFER: label, evidence, fit residual
```

Both work through one implementation, on a `CASSCF` and a [`CASCI`](CASCI.md) alike.
`spin_analysis()` reports
`<S^2>` **per degenerate block and never per state** — inside a block the eigensolver may
return any mixture, so a single state's value belongs to that arbitrary choice while the
block trace does not — and states how much of the value came from `S` reaching *out* of the
active space (computed, never assumed away). ⚠ With spin–orbit coupling on, do not expect an
exactly integral `2S+1` even for a one-electron active space: a converged general-complex
CASSCF has orbitals that are not spin-pure — mixing spin is what SOC does — and the excess
over `S(S+1)` is a *measurement* of that mixing.

`assign()` offers a `^{2S+1}L_J` label per block, inferred from the block dimension
(`2J+1`), `<S^2>` and the measured isotropic g with the Landé formula inverted for `L`
[[181]](../../references.md#r181). ⚠ **Every label it prints is an inference** — it is its
own report with the evidence and a fit residual beside each row, never a column of the state
table, and never written to a stored file. A block whose evidence does not add up is
labelled `?`, which is the normal and correct outcome for the crystal-field levels of a
complex (those are not `2J+1` manifolds). Pass `matrices=` (from a finished
[`PropertyDump`](PropertyDump.md)) to reuse moment matrices already built.

## Per-irrep selection

With `point_group=` on the front end, `n_states={"1E1/2": 2, "2E1/2": 2}` solves each irrep
in its own sector of the determinant space — a request the plain "lowest n" form cannot
express. The states come back merged and ascending in the ordinary convention, so the
averaging gate, the boundary diagnostic, the property dump and NEVPT2 see exactly what they
always did; the boundary diagnostic runs per selected sector and reports the tightest. A
per-irrep spectrum is only meaningful while the orbitals are symmetry-pure, which is checked
at every solve; `preserve_symmetry=True` keeps them so by construction. ⚠ A per-irrep count
is **not** a safety mechanism — where the abelian group is smaller than the molecule's real
one it can cut a physically degenerate manifold exactly as a plain count can (see
[workflows](../../guide/workflows.md#designing-a-state-average)).

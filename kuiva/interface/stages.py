"""The high-level class API: a production calculation as a short script of stage objects.

::

    ScalarSCF -> Reference -> (CheapCI) -> CASSCF -> (NEVPT2) -> PropertyDump

:class:`CASCI` is the fixed-orbital sibling of :class:`CASSCF`: it takes any stage that
carries orbitals — a :class:`Reference`, a :class:`CheapCI` or a finished :class:`CASSCF` —
and feeds :class:`NEVPT2` and :class:`PropertyDump` exactly as a :class:`CASSCF` does. It is
where a scan at fixed orbitals is written: a state count, a symmetry mode or an active space
varied without paying for a second orbital optimization.

**The uniform contract, which every class here obeys** — learn one, guess the rest:

* the **constructor takes the finished upstream stage** plus keyword options, and validates
  everything it can immediately: a misspelled option, an impossible active space or a missing
  prerequisite fails at construction, not an hour into the run. An upstream stage that has
  not been ``run()`` is refused, so scripts read linearly, one finished stage per line;
* :meth:`~_Stage.run` is the **only expensive call**. It executes the stage, stores results
  as plain attributes, and returns ``self`` — so ``cas = CASSCF(ref, ...).run()`` — and a
  second call returns the same object without recomputing;
* :meth:`~_Stage.summary` returns a short plain-text block of the headline results;
* results are plain attributes, and the underlying low-level objects stay reachable
  (``.data``, ``.reference``, ``.outcome``, ``.result``): this module is a thin layer **over**
  :mod:`kuiva.interface.api` and the module drivers, never a restructuring of them, and the
  low-level API remains available and unchanged underneath.

Each stage keeps a pointer to its upstream stage, so a downstream stage finds what it needs
through the chain — ``PropertyDump(cas, "file.props")`` needs nothing else.

The shapes this module was designed on (each about a dozen lines)::

    # a lanthanide free ion
    ion = kuiva.Molecule([("Er", (0.0, 0.0, 0.0))], basis="x2c-SVPall-2c", charge=3, spin=3)
    scf = kuiva.ScalarSCF(ion, memory_gb=16.0).run()
    ref = kuiva.Reference(scf).run()
    cas = kuiva.CASSCF(ref, character=("Er", "f"), n_active=14, n_active_elec=11,
                       n_states=16, mode="second-order", checkpoint="er.h5").run()
    kuiva.PropertyDump(cas, "er_ion.props", title="Er3+ free ion").run()

    # a transition-metal complex, CASSCF + NEVPT2
    pre = kuiva.CheapCI(ref, character=("Ti", "d"), n_active=10, n_active_elec=1).run()
    cas = kuiva.CASSCF(pre, n_states=10).run()      # space and orbitals inherited from pre
    pt  = kuiva.NEVPT2(cas, frozen_core=-10.0).run()
    kuiva.PropertyDump(pt, "ticl3.props").run()     # corrected H; protocol in the header
"""
from __future__ import annotations

import inspect
from dataclasses import replace
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..util import output as out
from ..util.logging import get_logger
from .pyscf_bridge import ScalarX2CData, validate_scf_controls
from ..util.signals import raise_if_pending, stop_context
from .api import (Molecule, SpinorReference as _SpinorData, active_space_for,
                  localize_active_space,
                  project_to_basis as _project_to_basis, projected_active_space,
                  property_matrices as _property_matrices, scalar_x2c_reference,
                  spinor_reference)

log = get_logger(__name__)

__all__ = ["ScalarSCF", "Reference", "CheapCI", "CASSCF", "CASCI", "NEVPT2",
           "PropertyDump"]


def _allowed_options(*funcs, exclude: Sequence[str] = ()) -> set:
    """The union of the keyword parameters of ``funcs``, minus ``exclude``.

    Used for eager validation: a stage forwards its ``**options`` to these functions at
    ``run()`` time, so any key none of them accepts is a construction-time ``TypeError``
    rather than a failure an expensive stage into the run.
    """
    allowed = set()
    for func in funcs:
        for name, p in inspect.signature(func).parameters.items():
            if p.kind in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY):
                allowed.add(name)
    return allowed - set(exclude)


def _check_options(options: Dict[str, Any], allowed: set, where: str) -> None:
    unknown = sorted(set(options) - allowed)
    if unknown:
        raise TypeError("{} got unexpected option(s): {}. Valid options: {}"
                        .format(where, ", ".join(unknown), ", ".join(sorted(allowed))))


class _Stage:
    """Base of every stage: the run-once / eager-validation / summary contract."""

    def __init__(self) -> None:
        self._ran = False

    def run(self) -> "_Stage":
        """Execute the stage (the only expensive call) and return ``self``.

        Idempotent: a stage records one calculation, so a second call returns the same
        finished object without recomputing.
        """
        if not self._ran:
            self._execute()
            self._ran = True
        return self

    def _execute(self) -> None:                              # pragma: no cover - abstract
        raise NotImplementedError

    @property
    def ran(self) -> bool:
        return self._ran

    def _check_ran(self) -> None:
        if not self._ran:
            raise RuntimeError("{0}.run() has not been called yet; results exist only on a "
                               "finished stage".format(type(self).__name__))

    @staticmethod
    def _finished(upstream, kinds, what: str):
        """Validate that ``upstream`` is a finished stage of one of ``kinds``."""
        if not isinstance(upstream, kinds):
            names = " or ".join(k.__name__ for k in
                                (kinds if isinstance(kinds, tuple) else (kinds,)))
            raise TypeError("{} takes a finished {} stage; got {!r}"
                            .format(what, names, type(upstream).__name__))
        if not upstream.ran:
            raise ValueError("the upstream {} stage has not been run; call .run() on every "
                             "stage before handing it downstream (each constructor validates "
                             "against the upstream *results*)"
                             .format(type(upstream).__name__))
        return upstream

    def _summary_entries(self) -> List[Tuple[str, str]]:     # pragma: no cover - abstract
        raise NotImplementedError

    def summary(self) -> str:
        """A short plain-text block of the stage's headline results."""
        self._check_ran()
        entries = self._summary_entries()
        width = max(len(name) for name, _ in entries)
        lines = [type(self).__name__] + ["  {:<{w}} : {}".format(name, value, w=width)
                                         for name, value in entries]
        return "\n".join(lines)


# --- 1. the scalar-relativistic SCF ---------------------------------------------------------

class ScalarSCF(_Stage):
    """The scalar-X2C SCF front end: a :class:`~kuiva.interface.api.Molecule` in, an ingested
    :class:`~kuiva.interface.pyscf_bridge.ScalarX2CData` out.

    Options are those of :func:`kuiva.interface.api.scalar_x2c_reference` — ``method``
    (``"X2C-AMF"`` is the default Hamiltonian), ``screening``, ``reference``, ``memory_gb``,
    ``gauge_origin``, ``conv_tol``, ... — validated eagerly by name.

    **When the SCF will not converge**, which on a real open-shell metal complex is where a
    calculation first stops: ``level_shift=``, ``damp=``, ``diis="adiis"`` and
    ``second_order=True`` are the levers, ``stability="check"`` says whether the solution that
    came back is a minimum at all, and ``guess_from=`` starts from another finished
    ``ScalarSCF`` (projecting its orbitals if the basis differs). ⚠ An SCF that does not
    converge **refuses**; ``allow_unconverged_scf=True`` continues on it deliberately.

    ⚠ **For antiferromagnetically coupled centres there is a fourth lever, and it is not a
    convergence one**: an unrestricted SCF started the ordinary way *converges* perfectly well
    — to the symmetric solution, because the closed-shell density is a stationary point.
    ``broken_symmetry={"Fe1": +5, "Fe2": -5}`` (with ``reference="uhf"``) builds the polarized
    density instead, from the high-spin solution's localized magnetic orbitals, and reports the
    two things that say whether it held: ``<S^2>`` between the low-spin and high-spin values,
    and spin populations carrying the signs that were asked for.

    After :meth:`run`: :attr:`data`, :attr:`energy` [Eh], :attr:`converged`.
    """

    _EXCLUDE = ("molecule",)

    #: Options this stage validates itself, beyond the by-name check: the SCF convergence
    #: controls, checked through the same implementation the driver applies them with, so a
    #: misspelled DIIS variant or an out-of-range damping fails at construction rather than
    #: after the memory pre-flight and a four-component atomic solve.
    _CONTROL_OPTIONS = ("level_shift", "damp", "init_guess", "diis", "diis_space",
                        "diis_start_cycle", "second_order", "stability")

    def __init__(self, molecule: Molecule, **options) -> None:
        super().__init__()
        if not isinstance(molecule, Molecule):
            raise TypeError("ScalarSCF takes a kuiva Molecule; got {!r}"
                            .format(type(molecule).__name__))
        _check_options(options, _allowed_options(scalar_x2c_reference,
                                                 exclude=self._EXCLUDE), "ScalarSCF")
        reference = options.get("reference", "auto")
        if reference not in ("auto", "rhf", "rohf", "uhf"):
            raise ValueError("reference must be 'auto', 'rhf', 'rohf' or 'uhf'; got {!r}"
                             .format(reference))
        validate_scf_controls(**{k: options[k] for k in self._CONTROL_OPTIONS
                                 if k in options})
        options = dict(options)
        guess = options.get("guess_from")
        if guess is not None:
            # A stage is unwrapped here and nowhere else: api/ and the bridge take data, not
            # stages, and a stage that has not run has no orbitals to give.
            if isinstance(guess, ScalarSCF):
                options["guess_from"] = self._finished(guess, ScalarSCF, "ScalarSCF").data
            elif not isinstance(guess, ScalarX2CData):
                raise TypeError(
                    "guess_from takes a finished ScalarSCF stage or the ScalarX2CData it "
                    "produced; got {!r}".format(type(guess).__name__))
        self.molecule = molecule
        self.options = options

    def _execute(self) -> None:
        self.data = scalar_x2c_reference(self.molecule, **self.options)

    @property
    def energy(self) -> float:
        """Scalar X2C SCF total energy [Eh]."""
        self._check_ran()
        return float(self.data.e_scf)

    @property
    def converged(self) -> bool:
        self._check_ran()
        return bool(self.data.converged)

    @property
    def stable(self) -> Optional[bool]:
        """Internal stability of the converged solution, or ``None`` if it was not measured.

        ⚠ ``None`` is not ``True``: it means stability was not measured (an RHF under the
        default ``stability="auto"``, or ``stability=False``), and a check
        written as ``if not scf.stable`` reads a run that never measured as unstable while
        ``if scf.stable`` reads it as stable. Compare against ``True``/``False`` explicitly.
        """
        self._check_ran()
        return self.data.scf_stable

    def _summary_entries(self):
        soc = self.data.soc
        entries = [
            ("E(SCF) [Eh]", out.E_FMT.format(self.energy)),
            ("converged", str(self.converged)),
            ("reference", self.data.reference),
            ("hamiltonian", "spin-free" if soc is None else soc.provenance()["method"]),
        ]
        if self.stable is not None:
            entries.append(("internal stability",
                            "stable" if self.stable else "UNSTABLE (saddle point)"))
        return entries


# --- 2. the multireference starting point ----------------------------------------------------

class Reference(_Stage):
    """Orthonormal working basis, Kramers-paired spinor guess and factorized integrals.

    Wraps :func:`kuiva.interface.api.spinor_reference` on a finished :class:`ScalarSCF`; the
    result — everything the multireference layer starts from — is :attr:`reference`, a
    :class:`kuiva.interface.api.SpinorReference` container. (The stage is named ``Reference``
    precisely so the two are not confused: the stage runs the step, the container holds the
    data.)

    After :meth:`run`: :attr:`reference`, :attr:`nspinor`, and the inspection helpers
    :meth:`population_analysis` / :meth:`write_molden`.

    ⚠ **On the stored route this stage releases the SCF's two-electron integral array**, the
    moment the factors that replace it exist: nothing downstream reads it again and it is the
    largest thing the container holds (``O(nao^4/8)``). A script that wants the array
    afterwards — an exactness check, a second factorization at another threshold — takes its
    own reference to ``scf.data.eri`` first, or factorizes through
    :meth:`kuiva.integrals.transform.ThreeIndexAO.from_scalar_data` with ``release_eri=False``.
    """

    _EXCLUDE = ("molecule_or_data", "memory_gb")

    def __init__(self, scf: ScalarSCF, **options) -> None:
        super().__init__()
        self.scf = self._finished(scf, ScalarSCF, "Reference")
        _check_options(options, _allowed_options(spinor_reference, exclude=self._EXCLUDE),
                       "Reference")
        self.options = dict(options)

    def _execute(self) -> None:
        self.reference = spinor_reference(self.scf.data, **self.options)

    @property
    def nspinor(self) -> int:
        self._check_ran()
        return self.reference.nspinor

    def population_analysis(self, **kwargs):
        """Loewdin populations of a spinor set; see
        :meth:`kuiva.interface.api.SpinorReference.population_analysis`."""
        self._check_ran()
        return self.reference.population_analysis(**kwargs)

    def atomic_reference_charges(self, **kwargs):
        """Atomic charges in the free-atom reference partition (needs the scalar SCF stage
        to have run with ``atomic_reference=True``); see
        :meth:`kuiva.interface.api.SpinorReference.atomic_reference_charges`."""
        self._check_ran()
        return self.reference.atomic_reference_charges(**kwargs)

    def write_molden(self, path, **kwargs):
        """Spinor densities to a molden file; see
        :meth:`kuiva.interface.api.SpinorReference.write_molden`."""
        self._check_ran()
        return self.reference.write_molden(path, **kwargs)

    def _summary_entries(self):
        r = self.reference
        return [
            ("spinors", str(r.nspinor)),
            ("working-basis columns dropped",
             str(int(2 * r.orth.x.shape[0] - r.nspinor) // 2)),
            ("two-electron factorization",
             "{} ({} vectors)".format(r.factors.origin, int(r.factors.naux))),
        ]


def _resolve_space(reference: Reference, *, active, character, n_active, n_active_elec,
                   threshold, what: str, allow_degenerate_cut: bool = False,
                   canonical: bool = True):
    """Resolve a stage's active-space request against a finished :class:`Reference`.

    ⚠ The selection is checked for keeping degenerate orbital groups whole
    (:func:`kuiva.mcscf.casci.check_whole_groups`) unless the caller passed
    ``allow_degenerate_cut=True``. ``canonical=False`` says the indices point into orbitals
    that are *not* the reference's canonical set (inherited from an upstream stage, or given
    as ``coeff=``): the reference's orbital energies are then not their spectrum and the check
    cannot mean anything, so it is not run — those orbitals' own space was checked where it
    was chosen.
    """
    if active is None and character is None:
        raise ValueError(
            "{} needs an active space: give active=[spinor indices], character=(atom, l) "
            "with n_active= (or a list of (atom, l, n_spinors) fragments), or "
            "avas=dict(atom=..., l=...) where the target orbitals are covalent mixtures no "
            "single orbital carries; an active space is a physical statement, so there is "
            "no default".format(what))
    return active_space_for(reference.reference, active=active, character=character,
                            n_active=n_active, n_active_elec=n_active_elec,
                            threshold=threshold,
                            allow_degenerate_cut=bool(allow_degenerate_cut) or not canonical)


def _resolve_avas(reference: Reference, upstream, avas, *, active, character,
                  n_active, threshold, what: str, allow_degenerate_cut: bool = False):
    """Run an ``avas=`` request eagerly, returning ``(AVASResult, rotated orbitals)``.

    ⚠ **AVAS runs against the reference's own SCF orbitals and their integer occupations**,
    which is why it refuses a :class:`CheapCI` upstream. The rotation is only density-
    preserving inside groups of *equal* occupation; the cheap CI's natural occupations are
    all distinct, so every group would hold one pair and the "rotation" would be the
    identity — an AVAS that silently did nothing. Put ``avas=`` on the :class:`CheapCI`
    instead and let the CASSCF inherit the space.
    """
    from .api import avas_active_space

    if active is not None or character is not None:
        raise ValueError("give exactly one of active=, character= and avas=: they are three "
                         "ways of answering the same question, and a run that silently "
                         "preferred one would not be reproducible")
    if not isinstance(upstream, Reference):
        raise ValueError(
            "{} cannot run AVAS on a {} upstream: AVAS rotates within groups of equal "
            "occupation and the cheap CI's natural occupations are all distinct, so the "
            "rotation would be the identity. Put avas= on the CheapCI stage instead"
            .format(what, type(upstream).__name__))
    if not isinstance(avas, dict):
        raise ValueError("avas= takes a dict of options for "
                         "api.avas_active_space, e.g. avas=dict(atom='Ti', l='d'); got {!r}"
                         .format(avas))
    options = dict(avas)
    if threshold is not None and "threshold" not in options:
        raise ValueError("threshold= is the character-selection Loewdin cut and does not "
                         "apply to AVAS; put AVAS's projection cut inside avas= as "
                         "avas=dict(..., threshold=...)")
    if n_active is not None:
        raise ValueError("AVAS chooses the number of orbitals from the projection spectrum, "
                         "so n_active= does not apply; bound it with "
                         "avas=dict(..., max_pairs=...) if a size limit is wanted")
    from ..mcscf.avas import avas as _avas_fn
    _check_options(options,
                   _allowed_options(avas_active_space, _avas_fn,
                                    exclude=("reference", "coeff", "occupation", "report",
                                             "coeff_ao", "s_ao", "layout", "n_elec_total")),
                   "{} avas".format(what))
    if allow_degenerate_cut:
        # The stage-level opt-out reaches the projection-spectrum check too; an explicit
        # avas=dict(allow_degenerate_cut=...) stands as given.
        options.setdefault("allow_degenerate_cut", True)
    result = avas_active_space(reference.reference, report=False, **options)
    return result, result.coeff


# --- 3. the cheap pre-optimization -----------------------------------------------------------

class CheapCI(_Stage):
    """The cheap-CI pre-optimization: raw spinor guess in, physical active orbitals out.

    Wraps :func:`kuiva.mcscf.preopt.preoptimize`. Its two products feed the stages after it:
    the rotated orbitals (natural in the active space) start the CASSCF, and the
    entanglement data describes how the active orbitals are connected.
    A :class:`CASSCF` built on this
    stage inherits both, plus the active space stated here, unless told otherwise.

    ⚠ The pre-optimizer's total energy means nothing and is deliberately not an attribute;
    what it claims is that the *occupations* are converged enough to select orbitals by.

    Exact Kramers pairing is restored on the orbitals before they leave this stage — the
    truncated cheap CI drifts off it and the state-averaging gate downstream assumes it — so
    chaining a pre-optimization into a CASSCF through this stage needs no repair of its own.

    The active space is stated as ``active=``, ``character=`` or ``avas=`` — exactly one, as
    on :class:`CASSCF`, and ``avas=`` additionally rotates the orbitals this stage starts
    from onto the atomic valence set (:func:`kuiva.interface.api.avas_active_space`). ⚠ This
    is the stage AVAS belongs on when a pre-optimization is wanted: it works from the
    reference's integer occupations, which the cheap CI's natural occupations are not.

    ``n_states`` is a count or an :class:`~kuiva.util.window.EnergyWindow`. With a window the
    count is resolved on the **reference space's** spectrum at the first solve and held for
    the orbital loop (one round: this stage is qualitative and its count is an estimate),
    then re-resolved at the pre-optimized orbitals for the report. ⚠ What that count is for
    is the *handoff*: a :class:`CASSCF` built on this stage and given its own window takes
    the ladder's first **rung** from :attr:`spectrum_cm`, never a verdict — a truncated CI
    in a truncated space says roughly how many roots lie inside a cutoff and no more.

    After :meth:`run`: :attr:`orbitals`, :attr:`occupations`, :attr:`natural_occupation`,
    :attr:`entropy`, :attr:`mutual_information`, :attr:`n_states`, :attr:`spectrum_cm`,
    :attr:`window`, :meth:`suggested_active`,
    the full :class:`~kuiva.mcscf.preopt.PreoptResult` as :attr:`result`, and (with ``avas=``) the
    :class:`~kuiva.mcscf.avas.AVASResult` as :attr:`avas`.
    """

    _EXCLUDE = ("factors", "h_ao", "c_spinor", "spaces", "n_active_elec", "e_nuc",
                "h_eff", "eri", "n_elec")

    def __init__(self, reference, *, active=None, character=None,
                 n_active: Optional[int] = None, n_active_elec: Optional[int] = None,
                 threshold: Optional[float] = None, avas=None, n_states=1,
                 allow_degenerate_cut: bool = False, **options) -> None:
        super().__init__()
        from ..mcscf.preopt import cheap_ci, preoptimize
        from ..util.window import EnergyWindow, is_window_request
        kinds = (Reference,)
        self._finished(reference, kinds, "CheapCI")
        self.upstream = reference
        self.reference_stage = (reference if isinstance(reference, Reference)
                                else reference.reference_stage)
        _check_options(options, _allowed_options(preoptimize, cheap_ci,
                                                 exclude=self._EXCLUDE + ("n_states",)),
                       "CheapCI")
        #: The energy window the count is resolved from, or ``None`` for a stated count.
        self.window_request: Optional[EnergyWindow] = None
        #: The resolution at the pre-optimized orbitals after :meth:`run`.
        self.window = None
        if is_window_request(n_states):
            self.window_request = n_states
            #: ``None`` until :meth:`run` with a window; the resolved count after it.
            self.n_states: Optional[int] = None
        else:
            self.n_states = int(n_states)
        self._n_states_arg = n_states
        self.avas, self._orbitals = None, None
        if avas is not None:
            if n_active_elec is not None:
                avas = dict(avas, n_active_elec=n_active_elec)
            self.avas, self._orbitals = _resolve_avas(
                self.reference_stage, reference, avas, active=active, character=character,
                n_active=n_active, threshold=threshold, what="CheapCI",
                allow_degenerate_cut=allow_degenerate_cut)
            self.space = self.avas.space
        else:
            self.space = _resolve_space(self.reference_stage, active=active,
                                        character=character, n_active=n_active,
                                        n_active_elec=n_active_elec, threshold=threshold,
                                        what="CheapCI",
                                        allow_degenerate_cut=allow_degenerate_cut,
                                        canonical=isinstance(reference, Reference))
        self.options = dict(options)

    def _execute(self) -> None:
        from ..mcscf.preopt import preoptimize, repair_kramers_pairing
        ref = self.reference_stage.reference
        start = self._orbitals if self._orbitals is not None else ref.spinors_in_ao()
        if self.avas is not None:
            self.avas.report(log)
        self.result = preoptimize(ref.factors, ref.h_one_electron(), start,
                                  self.space.spaces, self.space.n_elec,
                                  e_nuc=ref.data.e_nuc, n_states=self._n_states_arg,
                                  **self.options)
        # ⚠ Restore exact Kramers pairing before anything downstream consumes the orbitals.
        # The cheap CI's truncated determinant space is not closed under time reversal, so
        # the orbitals it optimizes drift off pairing — legitimately, it is a *cheap* stage —
        # while every consumer of this stage (the state-averaging gate, a contiguous-pair
        # active space) assumes the pairing convention exactly. One implementation, in
        # kuiva.mcscf.preopt beside the warning that says a consumer must do it.
        self.orbitals, deviation = repair_kramers_pairing(
            self.result.coeff, ref.orth.x, ref.data.s_ao, self.space.spaces)
        log.debug("Kramers pairing restored on the pre-optimized orbitals (worst partner "
                  "deviation before repair: %.2e)", deviation)
        self.occupations = self.result.orbital_occupation
        self.natural_occupation = self.result.natural_occupation
        self.entropy = self.result.entropy
        self.mutual_information = self.result.mutual_information
        #: The state spectrum of the analysis solve, relative to the lowest [cm^-1]. ⚠ The
        #: read side of the handoff, and **qualitative**: a downstream energy window takes
        #: its ladder's first *rung* from it, never a verdict.
        self.spectrum_cm = self.result.ci.relative_cm
        self.window = self.result.ci.window
        self.n_states = int(np.asarray(self.result.ci.energies).size)

    def suggested_active(self, **kwargs) -> np.ndarray:
        """Fractionally occupied active spinors — ⚠ a **lower bound** on the active space,
        to be combined with orbital character and near-degeneracy; see
        :meth:`kuiva.mcscf.preopt.PreoptResult.suggest_active_space`."""
        self._check_ran()
        return self.result.suggest_active_space(**kwargs)

    def _summary_entries(self):
        occ = ", ".join("{:.3f}".format(x) for x in self.occupations)
        entries = [
            ("active space", "CAS({}, {})  {}".format(self.space.n_elec,
                                                      self.space.n_active,
                                                      self.space.description)),
            ("converged (occupations)", str(self.result.converged)),
            ("orbital occupations", occ),
            ("suggested active spinors", str(self.suggested_active().tolist())),
        ]
        if self.window_request is not None:
            entries.insert(1, ("states", "{} (resolved from {})".format(
                self.n_states, self.window_request)))
        return entries



class _Unstated:
    """The value of ``n_states`` when the caller did not state one.

    ⚠ It exists so that "unstated" and "one state" stay different things: an explicit
    ``n_states=1`` is a request for one state and stays one, and a plain default of ``1``
    could not tell the two apart.
    """

    def __repr__(self) -> str:                              # pragma: no cover - debugging
        return "<unstated>"


_UNSTATED = _Unstated()


def _states_from_upstream(upstream, n_states, *, what: str):
    """``(n_states, source)``: the stated count, or the default.
    """
    if n_states is not _UNSTATED:
        return n_states, ""
    return 1, ""


#: The stages that hand on a stated active space and pre-optimized orbitals.
_SPACE_STAGES = (CheapCI,)

# --- 5. the CASSCF ---------------------------------------------------------------------------

class CASSCF(_Stage):
    """State-averaged two-component CASSCF — the calculation this program exists for.

    ``upstream`` is a finished :class:`Reference` or :class:`CheapCI`. Built on a
    :class:`CheapCI`, the stage starts from its rotated orbitals and — when no space is
    requested here — inherits its active space unchanged.

    ``solver`` picks the CI method behind the **same** orbital optimizer:

    ``"ci"`` (default)
        Conventional complex determinant CI through :func:`kuiva.interface.api.casscf`,
        including ``checkpoint=``/``restart=`` and the state-average boundary diagnostic at
        both ends. ``solver_options`` go to :class:`~kuiva.mcscf.casci.FullCISolver`.

    Remaining keyword options go to the orbital optimizer (``mode``, ``max_iter``,
    ``conv_grad``, ``conv_energy``, ``max_step``, ...).
    ``mode="second-order"`` is the right explicit choice for a
    heavy element or a large state average.

    Stopping before the allocation does
    -----------------------------------
    ``deadline=`` makes the run stop *itself*, in time to write a checkpoint, instead of
    being killed at a queue's wall limit with only the last checkpoint to show for it:

    ``None`` (the default)
        No deadline. Nothing is read, nothing is printed, nothing ever stops the run early
        — which is what a cluster with no time limit needs, and why it is the default.
    ``"6h"``, ``"90m"``, ``"24:00:00"``, ``21600``
        A budget of your own. ⚠ It starts when the **stage is constructed**, not when it is
        run — build the stage next to its ``run()``, or use the queue's limit, which is an
        absolute instant and cannot drift this way. ⚠ A bare numeric *string* is refused,
        because ``"60"`` is sixty minutes to Slurm and sixty seconds here.
    ``"slurm"`` / ``"queue"``
        This batch allocation's own time limit, read once from ``$SLURM_JOB_END_TIME`` and
        then from ``scontrol``. ⚠ **Refuses** if it cannot be read: an explicit request
        that silently produced no deadline is the one outcome worse than either.
    ``"auto"``
        The queue's limit where there is one, and no deadline where there is not, stated
        either way. The portable spelling for a script that runs on a laptop, on an
        unlimited cluster and inside a queue without being edited.

    ⚠ **``restart=`` resumes a RUNNING optimization; :meth:`from_checkpoint` materializes a
    FINISHED one.** Both exist because re-entering the optimizer with nothing left to do ends
    its table ``NOT converged in 0 macro-iterations`` on a calculation that converged hours
    earlier. The two also default differently, and that is the distinction rather than a
    convenience: a restart continues a run whose settings the caller restates and the file
    only checks, while a materialization configures nothing and therefore takes
    ``n_states``/``weights`` from the file.

    ⚠ **The granularity is one macro-iteration.** The run stops between them and nowhere
    else, so the decision is predictive: it stops when the time left is less than the
    longest recent iteration plus the estimated checkpoint write plus a stated margin. One
    CI solve cannot be interrupted.
    ⚠ With ``checkpoint=``, the final write is **forced** past the cadence rules and happens
    before the stop; without one, the run still exits cleanly but keeps nothing, and says so.

    ``signals=`` is the other half of the same problem: the kill nobody announced —
    ``scancel``, a preemption, ``SIGTERM`` at the wall. ``signals=True`` catches
    ``SIGTERM``/``SIGUSR1``/``SIGUSR2`` (Slurm's ``--signal=B:USR1@<seconds>`` sends the
    second at a lead time you choose), and a sequence names them instead. The run then stops
    at the next macro-iteration boundary with its checkpoint written, exactly as the deadline
    does.

    ⚠ **Off by default, and installed only while this stage runs**: a library that installs
    signal handlers behind your back breaks embedding, test runners and notebooks, so the
    previous dispositions are restored when the stage ends, exception or not. ⚠ **A second
    signal is not waited for** — the handlers step aside and it acts at once. ⚠ **The
    request outlives this stage**: a :class:`NEVPT2`, a :class:`CASCI` or any other long stage
    started afterwards refuses with
    :class:`~kuiva.util.signals.StopRequested` rather than beginning work the process will
    not live to finish, which is what makes a signalled run *exit* rather than merely pause.

    Starting from a smaller (or larger) basis
    -----------------------------------------
    ``project_from=`` takes a **finished stage of the same molecule in a different basis** —
    a :class:`CASSCF`, a :class:`CheapCI` or a plain :class:`Reference` — and starts this run
    from that stage's orbitals projected onto this basis
    (:func:`kuiva.interface.api.project_to_basis`). That is the production route to a
    large-basis CASSCF: converge it in a small basis, where the active orbitals are cheap to
    optimize and easy to identify, and continue here. The reverse (large onto small) is the
    same call.

    ⚠ **The active space comes across with the orbitals and may not be restated here.** It
    was chosen once, against the orbitals being carried; re-selecting it against this
    reference's guess orbitals would silently define a different calculation. A projection
    from a bare :class:`Reference`, which has no active space, is the one case where the
    space *is* stated here — and it is then resolved against the **source** reference, for
    the same reason.

    ⚠ A projection **replaces** the pre-optimization rather than following it: what it hands
    over is already optimized active orbitals. ``project_from=`` therefore needs a
    :class:`Reference` upstream, and does not combine with ``restart=`` (which brings its own
    orbitals and its own space). ``projection=dict(...)`` passes options through to
    :func:`~kuiva.interface.api.project_to_basis` — ``carry`` (``"active"``, the default, or
    ``"all"``), ``scheme`` (``"blocked"``, ``"symmetric"``, ``"gram-schmidt"``) and
    ``repair_pairing``; that function's docstring is where each is explained and
    :mod:`kuiva.orth.project` is where the defaults are argued.

    Choosing the active space
    -------------------------
    ``active=`` (spinor indices), ``character=`` (the lowest pairs of an ``(atom, l)``
    character — the form a reference calculation must use) and ``avas=`` are three ways of
    answering one question, and exactly one may be given.

    ``avas=dict(atom="Ti", l="d")`` runs an AVAS projection
    (:func:`kuiva.interface.api.avas_active_space`): it rotates the reference's orbitals onto
    the free-atom valence orbitals and takes the combinations that carry the character. Use
    it where the target orbitals are **covalent mixtures** that no single canonical orbital
    carries, which is where a character threshold fails. ``avas=dict(..., n_shells=2)`` is
    the double shell. ⚠ It needs ``atomic_reference=True`` on the front end, needs a
    :class:`Reference` upstream (not a :class:`CheapCI` — put ``avas=`` on that stage
    instead), and its space carries no symmetry labels.

    After a run, :meth:`spin_analysis` gives ``<S^2>`` per degenerate block and
    :meth:`assign` offers a term label per block with the evidence behind it. ⚠ The
    assignment is an inference and prints as its own report, never as a column of the state
    table.

    Choosing the states by an energy cutoff
    ---------------------------------------
    ``n_states=kuiva.EnergyWindow(1000)`` averages over every state within 1000 cm^-1 of the
    lowest, extended to the top of any manifold the cutoff falls inside
    (:class:`~kuiva.util.window.EnergyWindow`; ``{irrep: EnergyWindow}`` beside fixed counts
    is its per-irrep form). :attr:`n_states` is then ``None`` until :meth:`run` and the
    resolved count after it, :attr:`window` carries the
    :class:`~kuiva.util.window.WindowResolution` and :attr:`rounds` the rounds it took;
    :attr:`window_initial` is the resolution at the *starting* orbitals, where the ladder's
    first rung says where it came from.

    ⚠ **The count is resolved at fixed orbitals and held for a whole orbital optimization;
    it may change only between rounds** — the optimizer never sees a window, and a run whose
    first round resolves to ``n`` and stays there is the fixed-count run at ``n``. ``max_iter``
    is therefore the budget **across** rounds, and a window that never settles keeps the last
    converged result and says so rather than picking a side (:mod:`kuiva.mcscf.rounds`).
    ⚠ ``weights=`` is refused with a window. A :class:`CheapCI` upstream supplies the
    ladder's first rung from its own spectrum.

    With point-group symmetry on (``point_group=`` at the front end), ``n_states`` may be a
    mapping ``{irrep: n}`` instead of a count — each irrep is then solved in its own sector of
    the determinant space, which is a request "lowest n" cannot express — and
    ``preserve_symmetry=True`` masks inter-irrep orbital rotations so the labels are still
    exact at convergence. ⚠ The mask is a **constraint**: it converges to the lowest
    *symmetric* solution, which is not the global one where the symmetry is spontaneously
    broken.

    After :meth:`run`: :attr:`energy`, :attr:`energies` (total state energies [Eh]),
    :attr:`coeff`, :attr:`converged`, :attr:`active`, :attr:`solver`, :attr:`outcome`,
    :attr:`boundary`, :attr:`boundary_initial`
    and, with ``project_from=``, :attr:`projection` — the
    :class:`~kuiva.orth.project.BasisProjection` carrying the orbitals it started from and the
    invariants that say whether the projection was worth using.
    """

    def __init__(self, upstream, *, active=None, character=None,
                 n_active: Optional[int] = None, n_active_elec: Optional[int] = None,
                 threshold: Optional[float] = None, avas=None, n_states=_UNSTATED,
                 weights=None,
                 solver: str = "ci", solver_options: Optional[Dict[str, Any]] = None,
                 checkpoint=None, restart=None,
                 checkpoint_options: Optional[Dict[str, Any]] = None,
                 callback: Optional[Callable[[dict], Optional[bool]]] = None,
                 deadline=None, signals=None,
                 preserve_symmetry: bool = False, project_from=None,
                 projection: Optional[Dict[str, Any]] = None,
                 report: bool = True, allow_degenerate_cut: bool = False,
                 **optimizer_options) -> None:
        super().__init__()
        self._finished(upstream, (Reference,) + _SPACE_STAGES, "CASSCF")
        self.upstream = upstream
        self.reference_stage = (upstream if isinstance(upstream, Reference)
                                else upstream.reference_stage)
        #: Where ``n_states`` came from when the caller did not state it, for the output.
        n_states, self.n_states_source = _states_from_upstream(upstream, n_states,
                                                               what="CASSCF")
        if not isinstance(upstream, Reference) and character is not None:
            # ⚠ A selection is resolved against the orbitals it was stated on, and this run
            # starts from the upstream's instead. Re-resolving here would read populations off
            # the reference's own SCF orbitals and then run at different ones -- the same
            # refusal CASCI and project_from= make, for the same reason.
            raise ValueError(
                "character= selects against the orbitals the reference's own SCF produced, "
                "and this CASSCF starts from the {0}'s instead: those have moved (the {0} "
                "rotated them), so the selection could legitimately return a different set "
                "and the calculation would not be the one the statement describes. The space "
                "is inherited from the {0} (leave it out), or state it as active=[spinor "
                "indices], which is a statement about the orbitals at hand"
                .format(type(upstream).__name__))
        solvers = ("ci",)
        if solver not in solvers:
            raise ValueError("solver must be {}; got {!r}".format(
                " or ".join(repr(s) for s in solvers), solver))
        self.solver_kind = solver
        from ..util.window import EnergyWindow, is_window_request, shared_window
        #: The energy window the count is resolved from, or ``None`` for a stated count.
        self.window_request: Optional[EnergyWindow] = None
        #: The :class:`~kuiva.util.window.WindowResolution` at the converged orbitals after
        #: :meth:`run`; ``None`` before it and for a stated count.
        self.window = None
        #: The resolution at the **starting** orbitals — the window's counterpart of
        #: :attr:`boundary_initial`, and ``None`` for a stated count or a restart.
        self.window_initial = None
        #: The rounds a windowed run took; empty for a stated count.
        self.rounds: List[Any] = []
        #: ``n_states`` is a count, a per-irrep mapping ``{irrep: n}`` with point-group
        #: labels present, or an energy window. The three are forms of one argument; a
        #: mapping's total and a window's resolved count are what :attr:`n_states` reports,
        #: so every consumer of the count still works.
        self.state_request = dict(n_states) if isinstance(n_states, dict) else None
        if is_window_request(n_states):
            if weights is not None:
                raise ValueError("weights= cannot be combined with an energy window: a "
                                 "window's weights are equal by construction and the "
                                 "state-averaging gate equalizes them inside degenerate "
                                 "blocks. Drop weights=, or state a count")
            self.window_request = (n_states if isinstance(n_states, EnergyWindow)
                                   else shared_window(n_states))
            self.n_states: Optional[int] = None
        else:
            self.n_states = (sum(int(v) for v in n_states.values())
                             if self.state_request is not None else int(n_states))
        self._n_states_arg = n_states
        self.preserve_symmetry = bool(preserve_symmetry)
        self.weights = weights
        self.solver_options = dict(solver_options or {})
        self.checkpoint, self.restart = checkpoint, restart
        self.checkpoint_options = checkpoint_options
        # ⚠ Resolved at construction, like every other option here: deadline="slurm" outside
        # a Slurm job is a mistake that must surface now, not after the first hour.
        from ..util.deadline import Deadline
        from ..util.signals import SignalStop
        self.deadline = Deadline.resolve(deadline)
        # Same rule: signals= off the main thread cannot be honoured and is refused here
        # rather than at the first hour of the run.
        self.signals = SignalStop.resolve(signals)
        self.callback, self.report = callback, bool(report)
        self.optimizer_options = dict(optimizer_options)
        #: Set by :meth:`from_checkpoint`; ``None`` on an ordinary stage. Its presence is what
        #: makes :meth:`run` materialize a finished calculation instead of optimizing one.
        self._materialize: Optional[Dict[str, Any]] = None

        self.project_from = project_from
        self.projection_options = dict(projection or {})
        if project_from is None and self.projection_options:
            raise ValueError("projection= configures project_from=, which was not given")
        if project_from is not None:
            _check_options(self.projection_options,
                           _allowed_options(_project_to_basis,
                                            exclude=("source", "target", "coeff", "space",
                                                     "report")),
                           "CASSCF projection")

        # -- the active space and the starting orbitals, resolved now (fail fast) ----------
        self.avas = None
        if avas is not None:
            if project_from is not None or restart is not None:
                raise ValueError("avas= chooses an active space and rotates the orbitals it "
                                 "is chosen from; project_from= and restart= each bring "
                                 "their own orbitals and their own space")
            if n_active_elec is not None:
                avas = dict(avas, n_active_elec=n_active_elec)
            self.avas, self._orbitals = _resolve_avas(
                self.reference_stage, upstream, avas, active=active, character=character,
                n_active=n_active, threshold=threshold, what="CASSCF",
                allow_degenerate_cut=allow_degenerate_cut)
            self.space = self.avas.space
        requested = active is not None or character is not None
        if avas is None and project_from is not None:
            self._setup_projection(upstream, requested, active=active, character=character,
                                   n_active=n_active, n_active_elec=n_active_elec,
                                   threshold=threshold, restart=restart,
                                   allow_degenerate_cut=allow_degenerate_cut)
        elif avas is None and restart is not None:
            if not Path(restart).exists():
                raise ValueError("restart checkpoint {!r} does not exist".format(restart))
        if avas is not None:
            pass                                     # space and orbitals both set above
        elif project_from is None:
            self.space = (_resolve_space(self.reference_stage, active=active,
                                         character=character, n_active=n_active,
                                         n_active_elec=n_active_elec, threshold=threshold,
                                         what="CASSCF",
                                         allow_degenerate_cut=allow_degenerate_cut,
                                         canonical=isinstance(upstream, Reference))
                          if requested else None)
            if self.space is None and restart is None:
                if isinstance(upstream, _SPACE_STAGES):
                    self.space = upstream.space
                else:
                    _resolve_space(self.reference_stage, active=None, character=None,
                                   n_active=None, n_active_elec=None, threshold=None,
                                   what="CASSCF")            # raises with the guidance
            self._orbitals = (upstream.orbitals
                              if isinstance(upstream, _SPACE_STAGES) else None)
        else:
            self._orbitals = None                            # built by run(), from the plan

        # -- per-solver eager validation ----------------------------------------------------
        from ..mcscf.orbopt import optimize_orbitals
        if solver == "ci":
            from ..mcscf.casci import FullCISolver, casscf as _mcscf_casscf
            _check_options(self.solver_options,
                           _allowed_options(FullCISolver.__init__,
                                            exclude=("self", "n_spinor", "n_elec",
                                                     "n_states", "weights")),
                           "CASSCF solver_options (FullCISolver)")
            allowed = _allowed_options(
                optimize_orbitals, _mcscf_casscf,
                exclude=("factors", "h_ao", "c_spinor", "spaces", "ci_solver", "n_elec",
                         "n_active_elec",
                         "e_nuc", "n_states", "weights", "solver", "active",
                         "solver_options", "callback", "report", "optimizer_state",
                         "start_iteration", "space_key", "history", "extra_columns",
                         "window_estimate", "on_round"))
            # api.casscf's own, and named rather than swept in with the rest of that
            # function's keywords: those are this stage's explicit arguments and letting
            # them through here would let one be given twice.
            allowed.add("classify")
            _check_options(self.optimizer_options, allowed, "CASSCF (orbital optimizer)")

    # -- starting from another basis ----------------------------------------------------

    def _setup_projection(self, upstream, requested, *, active, character, n_active,
                          n_active_elec, threshold, restart,
                          allow_degenerate_cut: bool = False) -> None:
        """Resolve everything a ``project_from=`` run needs, without doing the projection.

        The projection itself costs a one-electron integral over two bases and an
        ``O(nao^3)`` orthonormalization, so it belongs in ``run()`` like every other
        expensive thing. What has to happen *here* is the part that can be wrong: which
        stage is being projected from, whether the two are really the same molecule in two
        bases, and where the active space lands in the target's numbering — which is pure
        integer bookkeeping (:func:`kuiva.orth.project.plan_columns`) and needs no integrals.
        """
        from ..orth.project import plan_columns

        self._finished(self.project_from, (Reference,) + _SPACE_STAGES + (CASSCF,),
                       "CASSCF project_from")
        if restart is not None:
            raise ValueError(
                "project_from= and restart= are two different ways to supply the starting "
                "orbitals and the active space; a restart continues an interrupted run in "
                "its own basis, so give one or the other")
        if not isinstance(upstream, Reference):
            raise ValueError(
                "project_from= needs a Reference upstream: what it hands over is already "
                "optimized active orbitals, so it replaces the cheap pre-optimization "
                "rather than following it. Build this stage on the target Reference.")
        source_stage = (self.project_from if isinstance(self.project_from, Reference)
                        else self.project_from.reference_stage)
        if source_stage is upstream:
            raise ValueError(
                "project_from= names a stage on this same Reference, so there is no basis "
                "to project between; give the stage from the other basis' calculation")
        self.projection_source = source_stage.reference

        # The space is a statement about the orbitals being carried, so it comes from the
        # source and is resolved in the source's numbering.
        source_space = getattr(self.project_from, "active", None) \
            or getattr(self.project_from, "space", None)
        if source_space is not None:
            if requested:
                raise ValueError(
                    "the active space comes across with the projected orbitals ({}); "
                    "restating it here would resolve it against this reference's guess "
                    "orbitals instead, which is a different calculation. Drop active=/"
                    "character=, or project from the Reference and state it once."
                    .format(source_space.description or "CAS({}, {})".format(
                        source_space.n_elec, source_space.n_active)))
        else:
            source_space = _resolve_space(source_stage, active=active, character=character,
                                          n_active=n_active, n_active_elec=n_active_elec,
                                          threshold=threshold,
                                          what="CASSCF with project_from=Reference",
                                          allow_degenerate_cut=allow_degenerate_cut)
        self.source_space = source_space

        spaces = source_space.spaces
        plan = plan_columns(spaces.inactive, spaces.active, spaces.virtual,
                            upstream.reference.nspinor)
        self.space = projected_active_space(
            plan, upstream.reference, source_space.n_elec,
            description="{} (projected from {})".format(
                source_space.description or "explicit spinor indices",
                ", ".join(sorted(set(self.projection_source.data.basis_meta.values())))))
        self._plan = plan

    def _run_projection(self) -> None:
        """Do the projection and install its orbitals as this run's starting guess."""
        source = self.projection_source
        target = self.reference_stage.reference
        coeff = getattr(self.project_from, "coeff", None)
        if coeff is None:
            coeff = getattr(self.project_from, "orbitals", None)
        self.projection = _project_to_basis(source, target, coeff, space=self.source_space,
                                            report=self.report, **self.projection_options)
        plan = self.projection.plan
        if not (np.array_equal(plan.active, self._plan.active)
                and np.array_equal(plan.inactive, self._plan.inactive)):
            raise RuntimeError("the projection landed on a different orbital partition than "
                               "the one validated at construction; this is a bug")
        self._orbitals = self.projection.coeff

    # -- execution --------------------------------------------------------------------------

    def _execute(self) -> None:
        if self.avas is not None and self.report:
            self.avas.report(log)
        self._announce_states()
        if self.project_from is not None:
            self._run_projection()
        if self.solver_kind == "ci":
            self._execute_ci()

    def _announce_states(self) -> None:
        """Say so when the state count came from the upstream rather than from the caller.

        ⚠ A default that changes on the upstream's account has to appear in the output file,
        or a reader cannot tell a proposed average from a requested one -- and the two are
        different calculations.
        """
        if self.report and self.n_states_source:
            out.entry(log, "n_states", self.n_states if self.n_states is not None
                      else repr(self.window_request), "", self.n_states_source)

    @classmethod
    def from_checkpoint(cls, path, reference, *, n_states=None, weights=None,
                        solver_options: Optional[Dict[str, Any]] = None,
                        boundary_check: Optional[int] = None,
                        require_converged: bool = True,
                        report: bool = True, classify: bool = True) -> "CASSCF":
        """A **finished** CASSCF stage read back from its checkpoint — nothing is optimized.

        ``restart=`` resumes a running optimization; this materializes one that already
        ended::

            ref = kuiva.Reference(scf).run()
            cas = kuiva.CASSCF.from_checkpoint("run.h5", ref)      # no macro-iterations
            kuiva.PropertyDump(cas, "props.out").run()             # the dump nobody asked for

        The result is an ordinary :class:`CASSCF`, so every stage that takes one —
        :class:`PropertyDump`, :class:`NEVPT2`, :class:`CASCI` — takes it unchanged.
        See :func:`kuiva.interface.api.casscf_from_checkpoint` for what is checked, what is
        re-solved and why: in short, the file's system fingerprint must match ``reference``,
        the states are re-solved at the stored orbitals seeded by the stored CI vectors, and
        ``n_states``/``weights`` default from the file because there is no optimization left
        to configure.

        ⚠ **Only the converged-orbital boundary diagnostic comes back.** The starting-orbital
        one is a statement about a trajectory and belongs to the run that wrote the file.

        ⚠ ``n_states`` may not be an :class:`~kuiva.util.window.EnergyWindow` here. A window
        is resolved against a trajectory's orbitals and can change the count between rounds;
        there is no trajectory left, so a file written by a windowed run supplies its
        **resolved count** and keeps the window as provenance, which is the only reading that
        can be right.
        """
        from ..util.window import is_window_request
        if is_window_request(n_states):
            raise ValueError(
                "n_states= cannot be an energy window here: a materialization configures "
                "nothing and resolves nothing, so the count comes from the file (with the "
                "window it was resolved from kept as provenance). Leave n_states out, or "
                "state a count to re-solve a different number of states at these orbitals")
        stage = cls(reference, restart=path,
                    n_states=1 if n_states is None else n_states, weights=weights,
                    solver_options=solver_options, report=report, classify=classify)
        stage._materialize = {"n_states": n_states, "weights": weights,
                              "solver_options": solver_options,
                              "boundary_check": boundary_check,
                              "require_converged": require_converged,
                              "classify": classify}
        return stage

    def _execute_ci(self) -> None:
        from .api import casscf as _api_casscf
        if self._materialize is not None:
            from .api import casscf_from_checkpoint
            self._adopt_ci(casscf_from_checkpoint(self.reference_stage.reference,
                                                  self.restart, report=self.report,
                                                  **self._materialize))
            return
        options = dict(self.optimizer_options)
        if self.window_request is not None:
            options["window_estimate"] = self._window_first_rung()
        outcome = _api_casscf(self.reference_stage.reference, active=self.space,
                              n_states=self._n_states_arg,
                              preserve_symmetry=self.preserve_symmetry,
                              weights=self.weights,
                              coeff=self._orbitals, checkpoint=self.checkpoint,
                              restart=self.restart,
                              checkpoint_options=self.checkpoint_options,
                              solver_options=self.solver_options, callback=self.callback,
                              deadline=self.deadline, signals=self.signals,
                              report=self.report, **options)
        self._adopt_ci(outcome)

    def _window_first_rung(self) -> Optional[int]:
        """The ladder's first rung, from an upstream :class:`CheapCI`'s own spectrum.

        ⚠ **A rung, never a verdict.** The cheap CI's energies are qualitative by
        construction — a truncated CI in a truncated space — so what its spectrum is good for
        is saying roughly how many roots lie inside the cutoff, which is exactly what the
        first rung is. The rule then runs on the full CI's spectrum from there, and the
        output states where the rung came from. With no upstream spectrum (a ``Reference``
        upstream, or a cheap CI run at one root) the ladder takes its own default, and
        ``EnergyWindow(initial=)`` overrides both.
        """
        spectrum = getattr(self.upstream, "spectrum_cm", None)
        if spectrum is None:
            return None
        from ..util.units import HARTREE_TO_CM
        from ..util.window import resolve_window
        energies = np.asarray(spectrum, dtype=float).ravel() / HARTREE_TO_CM
        if energies.size < 2:
            return None
        return max(1, int(resolve_window(energies, self.window_request).count))

    def _adopt_ci(self, outcome) -> None:
        """Publish a conventional-CI outcome as this stage's results.

        One place, so an optimized stage and one materialized from a checkpoint present
        exactly the same attributes to everything downstream — which is the whole point of
        :meth:`from_checkpoint` returning a :class:`CASSCF` rather than something new.
        """
        self.outcome = outcome
        #: What the property stages consume, under the name :class:`CASCI` uses for it too,
        #: so a consumer of either stage asks one question.
        self.states = outcome
        self.active = outcome.active
        self.solver = outcome.solver
        self.orbital = outcome.orbital
        self.ci = outcome.ci
        self.boundary = outcome.boundary
        self.boundary_initial = outcome.boundary_initial
        #: The window resolution (``None`` for a stated count). A window resolves to a count
        #: at run time and the stage then reports that count exactly as a stated one, so
        #: every consumer of :attr:`n_states` reads a number.
        self.window = outcome.window
        #: The resolution at the **starting** orbitals (``None`` for a stated count, and on
        #: a materialized or restarted stage): the window's counterpart of
        #: :attr:`boundary_initial`, and where the ladder's first rung says where it came
        #: from — the handoff from an upstream :class:`CheapCI`, for one.
        self.window_initial = outcome.window_initial
        self.rounds = outcome.rounds
        self.checkpoint_path = outcome.checkpoint_path
        self._energies = np.asarray(outcome.ci.total_energies, dtype=float)
        # ⚠ A materialized stage was constructed before the file was read, so its declared
        # space and state count were placeholders. They are the file's now, and every
        # consumer that asks the stage rather than the outcome sees the same answer.
        self.space = outcome.active
        self.n_states = int(np.asarray(outcome.ci.energies).size)

    # -- results ------------------------------------------------------------------------------

    @property
    def energy(self) -> float:
        """State-averaged total energy [Eh]."""
        self._check_ran()
        return float(self.orbital.energy)

    @property
    def energies(self) -> np.ndarray:
        """Total state energies [Eh], ascending — the spin-orbit spectrum."""
        self._check_ran()
        return self._energies

    @property
    def coeff(self) -> np.ndarray:
        """The converged spinor coefficients (AO basis)."""
        self._check_ran()
        return self.orbital.coeff

    @property
    def converged(self) -> bool:
        self._check_ran()
        return bool(self.orbital.converged)

    def spin_analysis(self, *, tol_cm: float = 1.0, report: bool = False):
        """``<S^2>`` per degenerate block — the multiplicity, or the spin-purity diagnostic.

        Spin-orbit coupling off: ``2S+1`` is the term multiplicity, read straight off. On:
        ``S`` is not conserved and the number measures how pure the spin still is. ⚠ Per
        block and never per state (:mod:`kuiva.props.spin`). The CI solver applies ``S`` to
        the CI vectors through the excitation map; the out-of-active-space correction is a
        property of the *orbitals*.
        """
        self._check_ran()
        from .api import spin_analysis as _spin
        return _spin(self.reference_stage.reference, self.outcome, tol_cm=tol_cm,
                     report=report)

    def assign(self, *, matrices=None, tol_cm: float = 1.0, report: bool = True):
        """Offer a term/level label per degenerate block, with the evidence behind it.

        ⚠ **Inference, not a computed quantity**, which is why it is its own report and
        never a column of the state table. See :func:`kuiva.interface.api.assign_states`.
        Building the moment matrices it needs on the spin-orbit route costs one transition-
        density pass.
        Pass ``matrices=`` (from a finished
        :class:`PropertyDump`) to reuse one already built.
        """
        self._check_ran()
        from .api import assign_states
        return assign_states(self.reference_stage.reference, self.outcome,
                             matrices=matrices, tol_cm=tol_cm, report=report)

    def _summary_entries(self):
        entries = [
            ("active space", "CAS({}, {})  {}".format(self.active.n_elec,
                                                      self.active.n_active,
                                                      self.active.description)),
            ("solver", self.solver_kind),
            ("E(CASSCF) [Eh]", out.E_FMT.format(self.energy)),
            ("converged", str(self.converged)),
            ("macro-iterations", str(self.orbital.n_iterations)),
            ("|grad|", "{:.2e}".format(self.orbital.grad_norm)),
            ("states", str(self._energies.size)),
        ]
        if self.window is not None:
            gap = self.window.boundary_gap_cm
            entries.append(("state window", "{}; {} round(s), witness gap {}{}".format(
                self.window.window.describe(), len(self.rounds),
                "none (whole space)" if gap is None else "{:.2f} cm^-1".format(gap),
                "; AMBIGUOUS, the verdict was still moving" if self.window.ambiguous
                else "")))
        # ⚠ Beside "converged: False", not instead of it: an unconverged result and the
        # reason it is unconverged are two different things a reader needs.
        if self.signals is not None and self.signals.fired:
            request = self.signals.requested
            entries.append(("stopped by", "a signal ({})".format(
                request.describe() if request is not None else "requested")))
        elif self.deadline is not None and self.deadline.fired:
            entries.append(("stopped by", "the deadline ({})".format(self.deadline.source)))
        if self.project_from is not None:
            entries.append(("projected active-space overlap",
                            "{:.6f}".format(self.projection.fidelity)))
        if self.avas is not None:
            # ⚠ Beside the space, not instead of it: the gap says whether the projection
            # spectrum or the threshold is what chose these orbitals.
            entries.append(("AVAS eigenvalue gap at the cut",
                            "{:.3f}".format(self.avas.gap)))
        return entries


# --- 5. the fixed-orbital CI -----------------------------------------------------------------

class CASCI(_Stage):
    """A full CI at **fixed orbitals** — the scan primitive of this API.

    ``upstream`` is any finished stage that carries orbitals: a :class:`CASSCF` (the usual
    one — spend one converged orbital set on a second spectrum without paying for a second
    optimization), a :class:`CheapCI`, or a plain :class:`Reference` (the CI at the SCF
    guess, which is what a CASSCF starts from). The orbitals come from that stage and so
    does the active space; what is varied here is everything else — the number of states, a
    per-irrep request, the CI symmetry mode, a Davidson tolerance, or the active space
    restated against those same orbitals::

        cas      = kuiva.CASSCF(ref, character=("Ti", "d"), n_active=10,
                                n_active_elec=1, n_states=2).run()   # orbitals for the doublet
        spectrum = kuiva.CASCI(cas, n_states=10).run()       # all ten, at those orbitals

    ⚠ **Two rules, and they are one rule stated twice: a statement about orbitals belongs
    to the orbitals it was made against.**

    * ``character=`` and ``avas=`` read atomic populations off the *reference's own* SCF
      orbitals, so they may be stated only on a :class:`Reference` upstream — where those
      are also the orbitals the CI runs at. On a :class:`CheapCI` or :class:`CASSCF`
      upstream the space is **inherited**, and an active space varied at fixed orbitals is
      stated as ``active=`` (spinor indices into the orbital set at hand, or an already
      resolved ``ActiveSpace``), which is a statement about exactly those orbitals. The
      orbitals have moved, so re-running a character selection against them may
      legitimately return a different set — and the spectrum would then not be the one
      belonging to these orbitals, with nothing in the output saying so.
    * ``coeff=`` is accepted only where there is nothing to inherit: on a
      :class:`Reference` upstream, for orbitals that came from somewhere else (a
      checkpoint, another program), and then with ``active=`` for the same reason.
      Elsewhere the chain already answers "which orbitals", and two answers to that is how
      a state set and an orbital set stop matching.

    ``n_states`` is a count, a per-irrep mapping ``{irrep: n}`` wherever :class:`CASSCF`
    accepts one, or an **energy window** — ``n_states=kuiva.EnergyWindow(1000)`` selects
    every state within 1000 cm^-1 of the lowest, extended to the top of any manifold the
    cutoff falls inside (:class:`~kuiva.util.window.EnergyWindow`; ``{irrep: EnergyWindow}``
    with fixed counts beside it is its per-irrep form). With a window :attr:`n_states` is
    ``None`` until :meth:`run` and the resolved count after it, and :attr:`window` carries
    the :class:`~kuiva.util.window.WindowResolution` — the rungs it took, the witness gap
    and the edge. ``weights=`` is refused with a window. ``solver_options`` are
    :class:`~kuiva.mcscf.casci.FullCISolver`'s — ``kramers="restricted"``, ``conv_tol``,
    ``enforce_kramers``, ``degeneracy_tol``, ... — and ``classify=False`` switches off the
    full-double-group labelling of the converged blocks.

    ⚠ **The state-averaging gate applies here exactly as it does to a CASSCF**: the weights
    are equalized inside a degenerate block and a count that splits one is refused. What
    does *not* run is the state-average boundary diagnostic, which is a statement about an
    orbital *trajectory* and there is none here.

    Feeds :class:`NEVPT2` and :class:`PropertyDump` exactly as a :class:`CASSCF` does.

    After :meth:`run`: :attr:`energy` (state-averaged), :attr:`energies` (total state
    energies [Eh]), :attr:`coeff`, :attr:`active`, the
    :class:`~kuiva.mcscf.casci.CASCIResult` as :attr:`result`, and
    :meth:`spin_analysis` / :meth:`assign` as on :class:`CASSCF`.
    """

    #: The arguments that configure an active-space *selection*, for the refusal below. A
    #: stage that inherits its space must not silently ignore one of these.
    _SELECTION = ("n_active", "n_active_elec", "threshold")

    def __init__(self, upstream, *, active=None, character=None,
                 n_active: Optional[int] = None, n_active_elec: Optional[int] = None,
                 threshold: Optional[float] = None, avas=None, n_states=_UNSTATED,
                 weights=None,
                 coeff: Optional[np.ndarray] = None,
                 solver_options: Optional[Dict[str, Any]] = None,
                 classify: bool = True, report: bool = True,
                 allow_degenerate_cut: bool = False) -> None:
        super().__init__()
        from ..mcscf.casci import FullCISolver
        self._finished(upstream, (Reference,) + _SPACE_STAGES + (CASSCF,), "CASCI")
        self.upstream = upstream
        self.reference_stage = (upstream if isinstance(upstream, Reference)
                                else upstream.reference_stage)
        #: Where ``n_states`` came from when the caller did not state it, for the output.
        n_states, self.n_states_source = _states_from_upstream(upstream, n_states,
                                                               what="CASCI")
        #: The CI method behind this stage, in the vocabulary :class:`CASSCF` uses for it, so
        #: that a consumer of either stage asks one question. A fixed-orbital CI is the
        #: conventional-CI route by construction.
        self.solver_kind = "ci"
        from ..util.window import EnergyWindow, is_window_request, shared_window
        #: The energy window the count is resolved from, or ``None`` for a stated count.
        self.window_request: Optional[EnergyWindow] = None
        #: The :class:`~kuiva.util.window.WindowResolution` after :meth:`run`; ``None``
        #: before it and for a stated count.
        self.window = None
        self._n_states_arg = n_states
        if is_window_request(n_states):
            if weights is not None:
                raise ValueError("weights= cannot be combined with an energy window: a "
                                 "window's weights are equal by construction and the "
                                 "state-averaging gate equalizes them inside degenerate "
                                 "blocks. Drop weights=, or state a count")
            self.window_request = (n_states if isinstance(n_states, EnergyWindow)
                                   else shared_window(n_states))
            self.state_request = dict(n_states) if isinstance(n_states, dict) else None
            self.n_states: Optional[int] = None
        else:
            self.state_request = dict(n_states) if isinstance(n_states, dict) else None
            self.n_states = (sum(int(v) for v in n_states.values())
                             if self.state_request is not None else int(n_states))
        self.weights = weights
        self.classify, self.report = bool(classify), bool(report)
        self.solver_options = dict(solver_options or {})
        _check_options(self.solver_options,
                       _allowed_options(FullCISolver.__init__,
                                        exclude=("self", "n_spinor", "n_elec", "n_states",
                                                 "weights")),
                       "CASCI solver_options (FullCISolver)")

        inherits = not isinstance(upstream, Reference)
        what = type(upstream).__name__
        if inherits and (character is not None or avas is not None):
            raise ValueError(
                "character= and avas= select against the orbitals the reference's own SCF "
                "produced, and this CASCI runs at the {}'s orbitals instead: those have "
                "moved, so the selection could legitimately return a different set and the "
                "spectrum would not be the one belonging to them. The space is inherited "
                "from the {} (leave it out), or state it as active=[spinor indices], which "
                "is a statement about the orbitals at hand".format(what, what))
        if coeff is not None:
            if inherits:
                raise ValueError(
                    "coeff= and a {} upstream are two answers to 'which orbitals', and two "
                    "answers is how a state set and an orbital set stop matching. Build this "
                    "stage on the Reference to run at orbitals of your own, or on the {} to "
                    "run at its".format(what, what))
            if character is not None or avas is not None:
                raise ValueError(
                    "character= and avas= select against the reference's own SCF orbitals "
                    "and coeff= replaces them, so the selection would not describe the "
                    "orbitals the CI runs at; state the space as active=[spinor indices]")
        stated = [name + "=" for name, value in zip(self._SELECTION,
                                                    (n_active, n_active_elec, threshold))
                  if value is not None]
        if stated and inherits and active is None and character is None and avas is None:
            # Silently ignoring these would leave a run whose active space is not the one
            # its arguments describe -- on a Reference upstream they fall through to the
            # "no active space was stated" guidance instead, which is the real problem there.
            raise ValueError(
                "{} tune an active-space selection and none was requested here: this stage "
                "inherits its active space from the {}. Drop them, or state the space with "
                "active=[spinor indices]".format(", ".join(stated), what))

        self.avas = None
        if avas is not None:
            if n_active_elec is not None:
                avas = dict(avas, n_active_elec=n_active_elec)
            self.avas, self._orbitals = _resolve_avas(
                self.reference_stage, upstream, avas, active=active, character=character,
                n_active=n_active, threshold=threshold, what="CASCI",
                allow_degenerate_cut=allow_degenerate_cut)
            self.space = self.avas.space
            return
        if coeff is not None:
            self._orbitals = np.ascontiguousarray(coeff)
        elif isinstance(upstream, CASSCF):
            self._orbitals = upstream.coeff
        elif isinstance(upstream, _SPACE_STAGES):
            self._orbitals = upstream.orbitals
        else:
            self._orbitals = None                # the reference's own guess spinors
        if active is not None or character is not None:
            self.space = _resolve_space(self.reference_stage, active=active,
                                        character=character, n_active=n_active,
                                        n_active_elec=n_active_elec, threshold=threshold,
                                        what="CASCI",
                                        allow_degenerate_cut=allow_degenerate_cut,
                                        canonical=self._orbitals is None)
        elif inherits:
            self.space = (upstream.active if isinstance(upstream, CASSCF)
                          else upstream.space)
        else:
            _resolve_space(self.reference_stage, active=None, character=None, n_active=None,
                           n_active_elec=None, threshold=None,
                           what="CASCI")                     # raises with the guidance

    def _execute(self) -> None:
        from .api import casci as _api_casci
        raise_if_pending("this CASCI")
        if self.avas is not None and self.report:
            self.avas.report(log)
        if self.report and self.n_states_source:
            out.entry(log, "n_states", self.n_states if self.n_states is not None
                      else repr(self.window_request), "", self.n_states_source)
        self.result = _api_casci(
            self.reference_stage.reference, active=self.space, n_states=self._n_states_arg,
            weights=self.weights, coeff=self._orbitals, report=self.report,
            classify=self.classify, **self.solver_options)
        #: The same object under the two names the rest of the layer knows it by: `ci` is
        #: what a CASSCF calls its spectrum, `states` is what the property stages consume.
        self.ci = self.states = self.result
        self.active = self.space
        self.solver = self.result.solver
        self._energies = np.asarray(self.result.total_energies, dtype=float)
        # A window resolves to a count at run time; the stage then reports that count exactly
        # as a stated one, so every consumer of `n_states` reads a number.
        self.window = self.result.window
        if self.window_request is not None:
            self.n_states = int(self._energies.size)

    # -- results ------------------------------------------------------------------------------

    @property
    def energy(self) -> float:
        """State-averaged total energy [Eh] — ⚠ at these orbitals, which are not
        stationary for this average unless the upstream CASSCF optimized exactly it."""
        self._check_ran()
        return float(self.result.energy)

    @property
    def energies(self) -> np.ndarray:
        """Total state energies [Eh], ascending — the spin-orbit spectrum."""
        self._check_ran()
        return self._energies

    @property
    def coeff(self) -> np.ndarray:
        """The spinor coefficients (AO basis) the CI was solved at."""
        self._check_ran()
        return self.result.coeff

    def spin_analysis(self, *, tol_cm: float = 1.0, report: bool = False):
        """``<S^2>`` per degenerate block; see :meth:`CASSCF.spin_analysis`."""
        self._check_ran()
        from .api import spin_analysis as _spin
        return _spin(self.reference_stage.reference, self.result, tol_cm=tol_cm,
                     report=report)

    def assign(self, *, matrices=None, tol_cm: float = 1.0, report: bool = True):
        """Offer a term label per degenerate block; ⚠ inference, see :meth:`CASSCF.assign`."""
        self._check_ran()
        from .api import assign_states
        return assign_states(self.reference_stage.reference, self.result,
                             matrices=matrices, tol_cm=tol_cm, report=report)

    def _summary_entries(self):
        if self.avas is not None:
            orbitals = "the AVAS-rotated reference orbitals"
        elif isinstance(self.upstream, CASSCF):
            orbitals = "the converged CASSCF orbitals"
        elif isinstance(self.upstream, CheapCI):
            orbitals = "the pre-optimized orbitals"
        elif self._orbitals is not None:
            orbitals = "given as coeff="
        else:
            orbitals = "the reference's guess spinors"
        rows = [
            ("active space", "CAS({}, {})  {}".format(self.active.n_elec,
                                                      self.active.n_active,
                                                      self.active.description)),
            ("orbitals", orbitals),
            ("<E> [Eh]", out.E_FMT.format(self.energy)),
            ("E(state 0) [Eh]", out.E_FMT.format(float(self._energies[0]))),
            ("states", str(self._energies.size)),
        ]
        if self.window is not None:
            gap = self.window.boundary_gap_cm
            rows.append(("state window", "{}; {} rung(s), witness gap {}".format(
                self.window.window.describe(), len(self.window.rungs),
                "none (whole space)" if gap is None else "{:.2f} cm^-1".format(gap))))
        rows += [
            ("determinants", str(self.solver.ndet)),
            ("applications of H", str(self.result.n_apply)),
        ]
        return rows


# --- 6. SC-NEVPT2 ---------------------------------------------------------------------------

class NEVPT2(_Stage):
    """SC-NEVPT2 dynamic correlation on a converged reference — post-processing, per state.

    ``source`` is a finished :class:`CASSCF` or :class:`CASCI`: the correction is a
    post-processing step over converged orbitals and their states, and whether those
    orbitals were optimized for this state average is the caller's statement, not this
    stage's. ⚠ On a :class:`CASCI` the reference is a CASCI wavefunction and the total is
    ``E(CASCI) + E2`` — a different reference from ``E(CASSCF) + E2`` and not comparable
    with it.

    Wraps :func:`kuiva.pt.nevpt2.sc_nevpt2`; options (``frozen_core``, ``deleted_virtual``,
    ``shift``, ``imaginary_shift``, ``fock``, ``classes``, ...) are its keywords, validated
    eagerly. The conventional-CI route supplies its stored CI vectors.

    Checkpointing and restart
    -------------------------
    ``checkpoint=path`` writes the per-``(state, class)`` table as it fills and ``restart=``
    resumes from one, skipping the classes the file already holds
    (:mod:`kuiva.pt.checkpoint`). ⚠ They are separate arguments here as on :class:`CASSCF`,
    and a resumed run that is to keep protecting itself passes **both**, usually the same
    path: ``restart=`` alone reads the file and does not write it. ⚠ **The file is kilobytes
    whatever the active space** — a class result is eight scalars — so there is no size
    question here and no byte budget; the only cadence knob is
    ``checkpoint_options=dict(min_interval=...)``, which rations filesystem calls rather
    than bytes.

    ⚠ **It stores no reference.** The orbitals and the CI vectors belong to the CASSCF
    checkpoint, and what is kept here is a *digest* of them. A restart against a different
    reference — different orbitals, different active space, different state energies or
    different CI vectors — is **refused**, because inside a degenerate manifold the CI's
    basis is arbitrary and resuming across a re-solved reference would compute some members
    of a manifold in one basis and some in another. The practical consequence:
    :meth:`CASSCF.from_checkpoint` reproduces the vectors exactly when they survived the
    CASSCF file's thinning, and only then do the two restarts compose.

    ``deadline=`` and ``signals=`` stop the correction **between classes**, which is the only
    boundary this stage has, with the finished ones written first. ⚠ The stop raises
    :class:`~kuiva.util.signals.StopRequested` rather than returning a partial ``E2``: a
    correction that stopped is not a smaller correction, and the file is what finishes it.

    After :meth:`run`: :attr:`e2` [Eh, per state], :attr:`total_energies`,
    :attr:`class_energies`, :meth:`multiplets`, and the full
    :class:`~kuiva.pt.nevpt2.NEVPT2Result` as :attr:`result`.
    """

    _EXCLUDE = ("factors", "h_ao", "c_spinor", "spaces", "civecs", "solver", "n_elec",
                "energies", "weights", "e_nuc")

    def __init__(self, source, **options) -> None:
        super().__init__()
        from ..pt.nevpt2 import sc_nevpt2
        drivers = [sc_nevpt2]
        #: The stage whose orbitals and states are being corrected -- a CASSCF or a CASCI.
        self.states_stage = self._finished(source, (CASSCF, CASCI), "NEVPT2")
        self.reference_stage = source.reference_stage
        #: Set by :meth:`from_checkpoint`; ``None`` on an ordinary stage. Popped before the
        #: option check, because it is this class's own marker and not one of the driver's.
        self._materialize = options.pop("_materialize", None)
        _check_options(options, _allowed_options(*drivers, exclude=self._EXCLUDE),
                       "NEVPT2")
        if "classes" in options and options["classes"] is not None:
            from ..pt.classes import excitation_class
            for name in options["classes"]:
                excitation_class(name)                       # refuse an unknown name now
        # ⚠ Resolved at construction, as on every other stage: deadline="slurm" outside a
        # Slurm job, or signals= off the main thread, is a mistake that must surface now and
        # not after the first class.
        from ..util.deadline import Deadline
        from ..util.signals import SignalStop
        if "deadline" in options:
            options["deadline"] = Deadline.resolve(options["deadline"])
        if "signals" in options:
            options["signals"] = SignalStop.resolve(options["signals"])
        if options.get("restart") is not None and not Path(options["restart"]).exists():
            raise ValueError("restart checkpoint {!r} does not exist"
                             .format(str(options["restart"])))
        self.options = dict(options)

    @classmethod
    def from_checkpoint(cls, path, source, *, report: bool = True) -> "NEVPT2":
        """A **finished** NEVPT2 stage read back from a complete checkpoint — no computation.

        The sibling of :meth:`CASSCF.from_checkpoint`, and cheaper: everything the assembly
        reads is already in the table, so this is a file read rather than a re-solve. It is
        what lets a correction that finished hours ago reach a :class:`PropertyDump` that was
        never asked for::

            cas = kuiva.CASSCF.from_checkpoint("run.h5", ref)
            pt2 = kuiva.NEVPT2.from_checkpoint("e2.h5", cas)
            kuiva.PropertyDump(pt2, "props.out").run()

        ``source`` is the stage the correction belongs to, and it is what the corrected
        energies are attached to downstream. ⚠ **The file's reference digest is not checked
        against it** — the digest identifies the run that wrote the table, and a stage
        materialized from a *thinned* CASSCF checkpoint legitimately differs from it inside a
        degenerate manifold. What that means in practice is that the ``H`` of the resulting
        dump comes from the file and its ``mu`` from ``source``; pairing a table with the
        wrong source is the one mistake this cannot see, so pass the stage the correction was
        computed on.

        ⚠ An **incomplete** table is refused with the state it stopped at: pass it to
        ``restart=`` and finish it instead.
        """
        stage = cls(source, _materialize={"path": path, "report": bool(report)})
        return stage

    def _execute(self) -> None:
        if self._materialize is not None:
            from ..pt.nevpt2 import assemble_from_checkpoint
            self.result = assemble_from_checkpoint(self._materialize["path"],
                                                   report=self._materialize["report"])
            self._publish()
            return
        # ⚠ Hours of work: starting one after a stop has been requested spends the process's
        # last seconds on something nobody will see. The stage now has a checkpoint of its
        # own, so a stop that arrives *during* it is handled between classes instead.
        raise_if_pending("this NEVPT2")
        ref = self.reference_stage.reference
        cas = self.states_stage
        # One path for both conventional-CI stages: a CASSCF and a CASCI differ in where
        # their orbitals came from, and the perturbation consumes only the orbitals, the
        # active space and the CI vectors -- which they carry under the same names.
        from ..pt.nevpt2 import sc_nevpt2
        self.result = sc_nevpt2(ref.factors, ref.h_one_electron(), cas.coeff,
                                cas.active.spaces, cas.ci.vectors, cas.active.n_elec,
                                energies=cas.ci.energies, e_nuc=ref.data.e_nuc,
                                **self.options)
        self._publish()

    def _publish(self) -> None:
        """The attributes a finished stage carries, in one place so a computed correction and
        one assembled from a checkpoint present the same surface."""
        self.e2 = self.result.e2
        self.total_energies = self.result.total_energies
        self.class_energies = self.result.class_energies

    def multiplets(self, *args, **kwargs):
        """Degenerate-manifold view of the corrected spectrum (barycentres beside members)."""
        self._check_ran()
        return self.result.multiplets(*args, **kwargs)

    def _summary_entries(self):
        return [
            ("E2, state 0 [Eh]", out.E_FMT.format(float(self.e2[0]))),
            ("total, state 0 [Eh]", out.E_FMT.format(float(self.total_energies[0]))),
            ("complete (all eight classes)", str(self.result.complete)),
            ("frozen / deleted spinors", "{} / {}".format(self.result.n_frozen,
                                                          self.result.n_deleted)),
        ]


# --- 7. the formatted products ---------------------------------------------------------------

class PropertyDump(_Stage):
    """The property-matrix file: ``H``, ``mu_x, mu_y, mu_z`` and ``d_x, d_y, d_z`` in the SOC
    eigenstate basis.

    The electric dipole is written by default (``include_dipole=False`` turns it off). It is
    the **total** dipole — electronic plus, on the diagonal, nuclear — so its diagonal is each
    state's dipole moment and its off-diagonal elements are transition dipoles. ⚠ Kuiva writes
    the operator and its invariants; oscillator strengths and radiative rates are the external
    property code's job, as the crystal-field analysis is.

    ``source`` is a finished ``solver="ci"`` :class:`CASSCF` or :class:`CASCI` — or a
    finished :class:`NEVPT2` on either, in which case the corrected energies replace the
    diagonal **and the header records the hybrid protocol** (``H`` from perturbation theory,
    ``mu`` from the CASSCF states); that substitution is available only through this
    argument, never as a flag, so the file and its provenance cannot be separated.

    After :meth:`run`: :attr:`matrices` (compare only through its phase-invariant
    :meth:`~kuiva.props.dump.PropertyMatrices.analyse`) and :attr:`path`.
    """

    def __init__(self, source, path, *, title: str = "", include_l_s: bool = True,
                 include_dipole: bool = True, comments: Sequence[str] = (),
                 inactive_tol: Optional[float] = None, report: bool = True) -> None:
        super().__init__()
        self._finished(source, (CASSCF, CASCI, NEVPT2), "PropertyDump")
        self.source = source
        #: The stage that produced the states -- a CASSCF or a CASCI, reached through the
        #: NEVPT2 when the energies are corrected ones.
        self.states_stage = (source.states_stage if isinstance(source, NEVPT2) else source)
        data = self.states_stage.reference_stage.reference.data
        if data.properties is None:
            raise ValueError("this reference carries no angular-momentum integrals; it was "
                             "not built by the front-end")
        self.path = Path(path)
        self.title, self.include_l_s = str(title), bool(include_l_s)
        self.include_dipole = bool(include_dipole)
        self.comments, self.inactive_tol = tuple(comments), inactive_tol
        self.report = bool(report)

    def _execute(self) -> None:
        kwargs = {} if self.inactive_tol is None else {"inactive_tol": self.inactive_tol}
        matrices = _property_matrices(self.states_stage.reference_stage.reference,
                                      self.states_stage.states, comments=self.comments,
                                      **kwargs)
        if isinstance(self.source, NEVPT2):
            from ..pt.nevpt2 import corrected_property_matrices
            matrices = corrected_property_matrices(matrices, self.source.result)
        if self.report:
            out.section(log, "Property matrices")
            matrices.report(log)
        self.matrices = matrices
        matrices.write(self.path, title=self.title, include_l_s=self.include_l_s,
                       include_dipole=self.include_dipole)

    def assign(self, *, tol_cm: float = 1.0, report: bool = True):
        """The term assignment of these states, reusing the moment matrices already built.

        ⚠ Inference; see :meth:`CASSCF.assign`, which this forwards to with ``matrices=``
        already filled in — so it costs one ``<S^2>`` pass and no second transition-density
        pass.
        """
        self._check_ran()
        return self.states_stage.assign(matrices=self.matrices, tol_cm=tol_cm, report=report)

    def _summary_entries(self):
        entries = [
            ("file", str(self.path)),
            ("states", str(self.matrices.n_states)),
            ("energies", "NEVPT2-corrected (hybrid protocol, recorded)"
             if isinstance(self.source, NEVPT2)
             else type(self.states_stage).__name__),
        ]
        return entries

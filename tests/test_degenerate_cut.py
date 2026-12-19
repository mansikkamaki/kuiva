"""An active-space selection keeps degenerate orbital groups whole, or is refused.

⚠ **The mechanism, measured before it was fixed.** N2's pi_g pair is exactly degenerate, so
the SCF eigensolver may return any rotation of it, and which rotation it returns is fixed by
roundoff: at one and at four threads the two pi_g orbitals came back 36 degrees apart. The
index window 8..15 holds *one* of them, so it was a different active space at each thread
count, and the two CASSCF runs converged 2.9 mEh apart with every number plausible. The window
8..17 holds both, and its span is the operator's rather than the eigensolver's.

What is tested, in the order the argument needs it:

* the grouping primitive finds exactly the groups a partition splits;
* the eigensolver's freedom is real — rotating inside the pair moves a split selection's
  subspace by O(1) and leaves a whole-group one where it was — which is what makes the
  refusal necessary rather than fussy;
* every route that selects against an orbital spectrum refuses a split: explicit indices,
  the stage classes, AVAS's projection spectrum, the cheap CI's occupation window;
* ``allow_degenerate_cut=True`` is the one way past it, and a selection on orbitals that are
  not the reference's canonical set (``coeff=``, an inherited space) is not checked against
  the reference's spectrum, which is not theirs.
"""
from __future__ import annotations

import numpy as np
import pytest

import kuiva
from kuiva.interface import Molecule
from kuiva.interface.api import active_space_for, casci, spinor_reference
from kuiva.mcscf.casci import DegenerateCutError, active_space, check_whole_groups
from kuiva.util.degeneracy import degenerate_groups, split_groups

#: N2 spinors 8..15 are spatial 4..7: 3sigma_g, the pi_u pair and ONE of the pi_g pair.
SPLIT = list(range(8, 16))
#: ...and 8..17 takes the pi_g pair whole.
WHOLE = list(range(8, 18))


def n2_molecule():
    return Molecule(atoms=[("N", (0.0, 0.0, 0.55)), ("N", (0.0, 0.0, -0.55))],
                    basis="x2c-SVPall-2c")


@pytest.fixture(scope="module")
def n2():
    return spinor_reference(n2_molecule(), screening="none", memory_gb=2.0)


# --- the primitive ---------------------------------------------------------------------------

def test_groups_are_found_in_an_unsorted_spectrum():
    # 0.30000001 is 3.3e-8 relative from 0.3, inside the default 1e-6, so it joins that group;
    # at a 1e-9 tolerance it stands alone.
    values = np.array([0.3, -1.0, 0.3, 2.0, -1.0 + 1e-12, 0.30000001])
    groups = [g.tolist() for g in degenerate_groups(values) if g.size > 1]
    assert sorted(groups) == [[0, 2, 5], [1, 4]]
    groups = [g.tolist() for g in degenerate_groups(values, rtol=1e-9) if g.size > 1]
    assert sorted(groups) == [[0, 2], [1, 4]]


def test_a_partition_splits_a_group_only_when_its_members_differ():
    values = np.array([1.0, 1.0, 2.0, 2.0])
    assert split_groups(values, np.array([0, 0, 1, 1])) == []
    split = split_groups(values, np.array([0, 1, 1, 1]))
    assert len(split) == 1 and split[0][0].tolist() == [0, 1]


# --- why the refusal is necessary --------------------------------------------------------------

def test_the_eigensolver_freedom_moves_a_split_selection_and_not_a_whole_one(n2):
    """Rotate inside the pi_g pair, as a different eigensolver run may: the split window's
    active span moves by O(1), the whole-group window's span does not move at all."""
    e = np.asarray(n2.data.mo_energy)
    assert abs(e[7] - e[8]) < 1e-8 * abs(e[7]), "the premise: spatial 7 and 8 are pi_g"
    c = n2.spinors_in_ao()
    s2 = np.kron(np.eye(2), n2.data.s_ao)
    theta = 0.6
    rot = c.copy()
    for a, b in ((14, 16), (15, 17)):                    # the same rotation on both partners
        rot[:, a] = np.cos(theta) * c[:, a] + np.sin(theta) * c[:, b]
        rot[:, b] = -np.sin(theta) * c[:, a] + np.cos(theta) * c[:, b]

    def overlap(columns):
        sv = np.linalg.svd(c[:, columns].conj().T @ s2 @ rot[:, columns], compute_uv=False)
        return float(sv.min())

    assert overlap(SPLIT) == pytest.approx(np.cos(theta), abs=1e-10)   # a different space
    assert overlap(WHOLE) == pytest.approx(1.0, abs=1e-10)             # the same space


# --- every route refuses ---------------------------------------------------------------------

def test_explicit_indices_that_split_a_group_are_refused(n2):
    with pytest.raises(DegenerateCutError, match="degenerate orbital group") as err:
        active_space_for(n2, active=SPLIT, n_active_elec=6)
    assert "[14, 15, 16, 17]" in str(err.value)
    assert "allow_degenerate_cut=True" in str(err.value)
    assert active_space_for(n2, active=WHOLE, n_active_elec=6).n_active == 10


def test_the_opt_out_is_explicit_and_is_the_only_way_past(n2):
    space = active_space_for(n2, active=SPLIT, n_active_elec=6, allow_degenerate_cut=True)
    assert space.n_active == 8


def test_the_inactive_and_virtual_boundary_is_checked_too(n2):
    """The rule is on all three spaces, not only on the active one: a CAS(2, 2) on 3sigma_g
    leaves the pi_u pair whole in the inactive space and passes, while a CAS(2, 2) on one
    pi_u member leaves its partner inactive and is refused."""
    space = active_space([8, 9], n2.nspinor, n2.data.nelec_total, n_active_elec=2)
    check_whole_groups(space, n2.spinors.energy)
    bad = active_space([10, 11], n2.nspinor, n2.data.nelec_total, n_active_elec=2)
    with pytest.raises(DegenerateCutError):
        check_whole_groups(bad, n2.spinors.energy)        # one pi_u member active


def test_the_stage_classes_refuse_and_honour_the_opt_out():
    scf = kuiva.ScalarSCF(n2_molecule(), screening="none", memory_gb=2.0).run()
    ref = kuiva.Reference(scf).run()
    with pytest.raises(DegenerateCutError):
        kuiva.CASCI(ref, active=SPLIT, n_active_elec=6, n_states=1, report=False)
    with pytest.raises(DegenerateCutError):
        kuiva.CASSCF(ref, active=SPLIT, n_active_elec=6, n_states=1, report=False)
    with pytest.raises(DegenerateCutError):
        kuiva.CheapCI(ref, active=SPLIT, n_active_elec=6, report=False)
    kuiva.CASCI(ref, active=SPLIT, n_active_elec=6, n_states=1, report=False,
                allow_degenerate_cut=True)


def test_indices_into_other_orbitals_are_not_judged_by_the_references_spectrum(n2):
    """``coeff=`` orbitals are not the reference's canonical set: the reference's orbital
    energies are not their spectrum, so they cannot be checked against it."""
    out = casci(n2, active=SPLIT, n_active_elec=6, coeff=n2.spinors_in_ao(), report=False)
    assert out.energies.size == 1


def test_avas_refuses_a_count_inside_a_projection_group():
    from kuiva.mcscf.avas import _refuse_split_projection_groups
    eig = np.array([0.95, 0.95, 0.40, 0.95, 0.10])
    occ = np.array([2.0, 2.0, 2.0, 0.0, 0.0])
    _refuse_split_projection_groups(eig, occ, np.array([0, 1, 3]), "count")   # whole groups
    with pytest.raises(DegenerateCutError, match="projection spectrum"):
        _refuse_split_projection_groups(eig, occ, np.array([0, 3]), "count")
    # equal projections in DIFFERENT occupation blocks are not a group: AVAS never mixes them
    _refuse_split_projection_groups(eig, occ, np.array([0, 1]), "count")

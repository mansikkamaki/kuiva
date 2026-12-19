"""The compiled kernel backend: gate semantics, provenance, and per-kernel parity.

What is deliberately *not* here: functional coverage of the kernels themselves —
``kernels.backends_for`` parametrization runs the whole existing suite against the native
backend the moment it registers (that is the main acceptance machinery), and
``tests/test_kernel_contracts.py`` asserts the boundary behaviour on every backend. This
file holds only what nothing else states: the ``KUIVA_KERNELS`` gate's three modes, the
provenance tokens, and the **explicit** parity claims (bitwise, or 1e-13 with the
B10 note) on contract-test shapes and one production-shaped instance per kernel.

On a build-less clone every native-only test **skips** naming the build script — absence of
the build is a normal state of the default path, not a separate suite, so it carries no marker.
"""
import numpy as np
import pytest

from kuiva.ci import kernels
from kuiva.ci.strings import Determinants, connections
from kuiva.util import native

NEEDS_BUILD = "native extension not built (cd cpp && ./configure && make)"


def _native_or_skip():
    native.activate()
    if not native.available():
        pytest.skip(NEEDS_BUILD)


@pytest.fixture
def fresh_gate(monkeypatch):
    """A reset gate whose environment the test controls; restored afterwards.

    Restoration is automatic: the monkeypatched environment is undone by pytest, and the
    next ``kernels.spec()`` anywhere re-runs the gate against the real environment.
    """
    native._reset_for_testing()
    yield monkeypatch
    native._reset_for_testing()


# --- the switch ---------------------------------------------------------------------------

def test_the_default_mode_is_auto(fresh_gate):
    fresh_gate.delenv("KUIVA_KERNELS", raising=False)
    assert native.mode() == "auto"


def test_an_invalid_mode_is_refused(fresh_gate):
    fresh_gate.setenv("KUIVA_KERNELS", "fortran77")
    with pytest.raises(ValueError, match="KUIVA_KERNELS"):
        native.mode()


def test_numpy_mode_never_loads_the_extension(fresh_gate):
    """KUIVA_KERNELS=numpy is the reproducibility setting: pure NumPy even with a build."""
    fresh_gate.setenv("KUIVA_KERNELS", "numpy")
    native.activate()
    assert not native.available()
    assert kernels.preferred_backend() == kernels.DEFAULT_BACKEND
    assert native.fingerprint_token() == "numpy"
    assert native.banner_entry() == "compiled kernels: disabled (KUIVA_KERNELS=numpy)"


def test_auto_mode_registers_the_build_when_present(fresh_gate):
    fresh_gate.delenv("KUIVA_KERNELS", raising=False)
    native.activate()
    if not native.available():
        pytest.skip(NEEDS_BUILD)
    assert kernels.preferred_backend() == "native"
    assert native.fingerprint_token() == "native:{}".format(native.build_id())
    assert native.build_id() in native.banner_entry()
    # auto still resolves numpy-only kernels: preference, not a hard requirement
    assert kernels.spec("cas_rank").backend == "numpy"


def test_an_explicit_native_request_is_refused_without_a_build(fresh_gate):
    """The gate philosophy: an explicit request is refused, never degraded.

    Simulated by pointing the import at a module that cannot exist, so the test is
    meaningful on a machine that *does* have the build.
    """
    fresh_gate.setenv("KUIVA_KERNELS", "native")
    fresh_gate.setattr(native, "_import_extension",
                       lambda: (_ for _ in ()).throw(ImportError("no build")))
    with pytest.raises(ImportError, match="configure && make"):
        native.activate()
    # and it refuses on EVERY resolution, not only the first
    with pytest.raises(ImportError, match="configure && make"):
        kernels.spec("cas_rank")
    assert native.fingerprint_token() == "native:unavailable"


def test_a_stale_api_version_is_refused_under_native(fresh_gate):
    """A .so predating a kernel-signature change may not register (staleness)."""
    import types

    stale = types.SimpleNamespace(API_VERSION=native.API_VERSION - 1, BUILD_ID="stale")
    fresh_gate.setenv("KUIVA_KERNELS", "native")
    fresh_gate.setitem(__import__("sys").modules, "kuiva._native", stale)
    with pytest.raises(ImportError, match="API_VERSION"):
        native.activate()


def test_lazy_loading_import_kuiva_has_no_side_effects(fresh_gate):
    """The gate fires on first resolution, not at import."""
    fresh_gate.delenv("KUIVA_KERNELS", raising=False)
    assert not native._STATE["activated"]
    kernels.spec("cas_rank")
    assert native._STATE["activated"]


# --- the probe ----------------------------------------------------------------------------

def test_probe_numpy_backend_always_exists():
    assert "numpy" in kernels.backends_for("native_probe")
    x = np.arange(4.0)
    out = np.empty(4)
    kernels.resolve("native_probe", "numpy")(x, out)
    assert np.array_equal(out, x + 1.0)


def test_probe_native_matches_numpy():
    _native_or_skip()
    x = np.linspace(-3.0, 7.0, 17)
    a = np.empty(17)
    b = np.empty(17)
    kernels.resolve("native_probe", "numpy")(x, a)
    kernels.resolve("native_probe", "native")(x, b)
    assert np.array_equal(a, b)


# --- parity: connections_scan (bitwise, even threaded) ------------------------------------

def _random_determinants(rng, ndet, n_spinor=20, n_elec=10):
    seen = set()
    masks = []
    while len(masks) < ndet:
        occ = rng.choice(n_spinor, size=n_elec, replace=False)
        m = np.uint64(0)
        for p in occ:
            m |= np.uint64(1) << np.uint64(p)
        if int(m) not in seen:
            seen.add(int(m))
            masks.append(m)
    return Determinants(np.array(masks, dtype=np.uint64), n_spinor, n_elec)


CONNECTION_FIELDS = ("single_i", "single_j", "single_from", "single_to", "single_phase",
                     "double_i", "double_j", "double_from", "double_to", "double_phase")


@pytest.mark.parametrize("n_threads", [1, 2, 4])
def test_connections_native_is_bitwise_at_every_thread_count(n_threads):
    """No FP reduction anywhere in this kernel, so threading may not move a single bit —
    a deviation here is a defect, never a tolerance case."""
    _native_or_skip()
    dets = _random_determinants(np.random.default_rng(11), 700)
    ref = connections(dets, backend="numpy")
    got = connections(dets, backend="native", n_threads=n_threads)
    for field in CONNECTION_FIELDS:
        a, b = getattr(ref, field), getattr(got, field)
        assert a.dtype == b.dtype and np.array_equal(a, b), field


def test_connections_native_bitwise_rectangular_and_odd_blocks():
    """row_limit and a block size that does not divide the row count exercise the wrapper's
    re-call/overflow protocol against the compiled kernel."""
    _native_or_skip()
    dets = _random_determinants(np.random.default_rng(12), 400)
    for kwargs in ({"row_limit": 23}, {"block": 37}, {"row_limit": 399, "block": 64}):
        ref = connections(dets, backend="numpy", **kwargs)
        got = connections(dets, backend="native", **kwargs)
        for field in CONNECTION_FIELDS:
            assert np.array_equal(getattr(ref, field), getattr(got, field)), (field, kwargs)




def _with_backend(backend, fn):
    previous = kernels.set_preferred_backend(backend)
    try:
        return fn()
    finally:
        kernels.set_preferred_backend(previous)


# --- provenance reaches the stored products ----------------------------------------------

def test_checkpoint_metadata_carries_the_kernel_backend(tmp_path, kuiva_caplog):
    """Checkpoint metadata gains the backend token, and a cross-backend restart warns —
    a threaded reduction is only 1e-13-equal, so this is a source-change-grade event."""
    h5py = pytest.importorskip("h5py")
    from test_checkpoint import make_checkpoint
    from kuiva.io import checkpoint as ckpt

    token = ckpt._kernel_backend_token()
    assert token == "numpy" or token.startswith("native:")

    path = tmp_path / "run.h5"
    ckpt.write_checkpoint(path, make_checkpoint())
    with h5py.File(str(path), "r") as handle:
        assert str(handle.attrs["kernel_backend"]) == token

    # rewrite the stored token to simulate a restart under the other backend
    with h5py.File(str(path), "r+") as handle:
        handle.attrs["kernel_backend"] = "native:0000000000000000-00000000"
    ckpt.read_checkpoint(path)
    assert any("kernel backend" in r.getMessage() for r in kuiva_caplog.records
               if r.levelname == "WARNING")

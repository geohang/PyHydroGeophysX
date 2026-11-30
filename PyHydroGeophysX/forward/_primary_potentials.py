"""Primary potentials worked out once for the ERT operators of one run.

pyGIMLi's ERT operator removes the singularity at each electrode: it solves for
the secondary potential and adds the primary one, the potential of a
homogeneous ground. Over topography the primary potentials have no closed form
and are solved numerically at an operator's first solve, which takes seconds
where a later solve takes a third of one. They depend on the forward mesh and
the electrode positions only, so the operators of one profile (the surveys of
a time-lapse series, the geometric-factor check and the inversion after it)
need them once.

:class:`SharedPotentialERTModelling` is pyGIMLi's operator with that one
change. Inside :func:`shared_primary_potentials` the first operator of a
profile works its potentials out as pyGIMLi does and the run keeps a copy; the
later ones are handed a copy each. Outside the block, on a 3-D mesh, for
complex resistivities and without singularity removal it is pyGIMLi's operator
as it stands.

Each operator holds a copy of its own because pyGIMLi's core reads the matrix
it is handed in place and empties it when the operator's data or mesh change:
one matrix behind several operators would be emptied for all of them, and the
core then solves on with zeros (apparent resistivities half off, with a
console warning only). For the same reason every solve first checks that the
copy is still whole and replaces it when it is not.

Set ``PYHYDROGEOPHYSX_SHARE_PRIMARY_POTENTIALS=0`` to have every operator work
its potentials out itself, as before this module.
"""
from __future__ import annotations

import functools
import hashlib
import os
import threading
from collections import OrderedDict
from contextlib import contextmanager

import numpy as np
import pygimli as pg
from pygimli.physics import ert

__all__ = ["SharedPotentialERTModelling", "shared_primary_potentials",
           "sharing_primary_potentials"]

_SWITCH = "PYHYDROGEOPHYSX_SHARE_PRIMARY_POTENTIALS"

#: Profiles one run keeps the potentials of. A run works on one, or on a few
#: when an outlier pass or a repair changes the electrodes.
_KEPT_PROFILES = 4

_RUN = threading.local()


def _enabled() -> bool:
    return os.environ.get(_SWITCH, "1").strip().lower() not in ("0", "false", "no", "off")


@contextmanager
def shared_primary_potentials():
    """Operators first solved inside this block share their primary potentials.

    The potentials are kept for the length of the outermost block of the
    calling thread and dropped with it; the operators keep their own copies.
    """
    if getattr(_RUN, "kept", None) is not None or not _enabled():
        yield
        return
    _RUN.kept = OrderedDict()
    try:
        yield
    finally:
        _RUN.kept = None


def sharing_primary_potentials(run):
    """Decorator: ``run`` is one :func:`shared_primary_potentials` block."""
    @functools.wraps(run)
    def wrapper(*args, **kwargs):
        with shared_primary_potentials():
            return run(*args, **kwargs)
    return wrapper


def _shape(matrix) -> tuple:
    return (0, 0) if matrix is None else (int(matrix.rows()), int(matrix.cols()))


def _profile_key(fop) -> str:
    """What the primary potentials depend on: the forward mesh and the electrodes."""
    mesh = fop.mesh()
    digest = hashlib.sha1()
    digest.update(np.array([mesh.dim(), mesh.nodeCount(), mesh.cellCount(),
                            mesh.boundaryCount()], dtype=np.int64).tobytes())
    for values, kind in ((mesh.positions(), float), (mesh.cellSizes(), float),
                         (mesh.nodeMarkers(), np.int64), (mesh.boundaryMarkers(), np.int64),
                         (fop.data.sensors(), float)):
        digest.update(np.ascontiguousarray(np.array(values), dtype=kind).tobytes())
    return digest.hexdigest()


def _worked_out_afresh(fop):
    """The potentials of ``fop``'s present data and forward mesh, from an
    operator of pyGIMLi's own solved on that mesh as it is."""
    forward_mesh = fop.mesh()
    plain = ert.ERTModelling()
    plain.setData(fop.data)
    plain.setMesh(forward_mesh, ignoreRegionManager=True)
    plain.response(pg.Vector(forward_mesh.cellCount(), 1.0))
    return pg.Matrix(plain._core.primaryPotential())


class SharedPotentialERTModelling(ert.ERTModelling):
    """pyGIMLi's ERT operator, taking its primary potentials from the run's when it can."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        #: (profile key, this operator's copy of the potentials, the copy's shape)
        self._phgx_handed = None

    def response(self, mod):
        offer = self._phgx_before_solve()
        out = super().response(mod)
        if offer is not None:
            self._phgx_keep(*offer)
        return out

    def createJacobian(self, mod):
        self._phgx_before_solve()
        return super().createJacobian(mod)

    # -- the potentials --------------------------------------------------
    def _phgx_can_share(self) -> bool:
        core = self._core
        return (hasattr(core, "primaryPotential") and hasattr(core, "setPrimaryPotential")
                and not self.complex() and int(self.mesh().dim()) == 2)

    def _phgx_before_solve(self):
        """Hand this operator the run's potentials, or put a whole copy back.

        Returns ``(kept, key)`` when the operator is about to work its
        potentials out itself and the run has none for its profile yet.
        """
        if self._phgx_handed is not None:
            # mesh() first: a change of mesh reaches the core, which then
            # empties the copy, only when the forward mesh is asked for.
            self.mesh()
            key, mine, shape = self._phgx_handed
            if _shape(mine) == shape and _shape(self._core.primaryPotential()) == shape:
                return None
            self._phgx_hand_again()
            return None
        kept = getattr(_RUN, "kept", None)
        if kept is None:
            return None
        try:
            if not self._phgx_can_share() or self._core.primaryPotential() is not None:
                return None                  # not shared, or pyGIMLi has worked them out
            key = _profile_key(self)
            if key in kept and self._phgx_hand(key, kept[key]):
                kept.move_to_end(key)
                return None
        except Exception:  # noqa: BLE001 - nothing was handed: pyGIMLi works them out
            return None
        return kept, key

    def _phgx_hand(self, key, potentials) -> bool:
        mine = pg.Matrix(potentials)
        shape = _shape(mine)
        if shape[0] == 0 or shape[1] != int(self.mesh().nodeCount()):
            return False
        # The core is pointed at the new copy before the old one is let go.
        self._core.setPrimaryPotential(mine)
        self._phgx_handed = (key, mine, shape)
        return True

    def _phgx_hand_again(self) -> None:
        """This operator's data or mesh changed and its copy was emptied.

        The core will not work the potentials out again for an operator that
        was handed some, so it is handed those of its present profile: the
        run's when it has them, pyGIMLi's own otherwise.
        """
        key = _profile_key(self)
        kept = getattr(_RUN, "kept", None)
        if kept is not None and key in kept and self._phgx_hand(key, kept[key]):
            return
        if not self._phgx_hand(key, _worked_out_afresh(self)):
            raise RuntimeError(
                "The ERT operator's data or mesh changed after its primary potentials "
                "were set, and they could not be worked out again for the new ones. "
                "Build a new operator for this survey.")

    def _phgx_keep(self, kept, key) -> None:
        """Keep a copy of the potentials pyGIMLi just worked out, for the run's
        other operators on this profile."""
        try:
            own = self._core.primaryPotential()
            if key in kept or own is None:
                return
            if _shape(own)[0] == 0 or _shape(own)[1] != int(self.mesh().nodeCount()):
                return
            kept[key] = pg.Matrix(own)
            while len(kept) > _KEPT_PROFILES:
                kept.popitem(last=False)
        except Exception:  # noqa: BLE001 - the solve stands; the next operator solves its own
            return

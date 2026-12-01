"""PETSc MUMPS Schur access; real double precision only."""
import ctypes as C
import numpy as np
from petsc4py import PETSc


def _api():
    lib = C.CDLL(PETSc.__file__)
    ptr = C.c_void_p
    signatures = {
        "MatFactorSetSchurIS": [ptr, ptr],
        "MatFactorGetSchurComplement": [ptr, C.POINTER(ptr), C.POINTER(C.c_int)],
        "MatFactorRestoreSchurComplement": [ptr, C.POINTER(ptr), C.c_int],
        "MatDenseGetArrayRead": [ptr, C.POINTER(ptr)],
        "MatDenseGetLDA": [ptr, C.POINTER(C.c_int64 if np.dtype(PETSc.IntType).itemsize == 8 else C.c_int32)],
        "MatDenseRestoreArrayRead": [ptr, C.POINTER(ptr)],
    }
    for name, args in signatures.items():
        fn = getattr(lib, name)
        fn.argtypes = args
        fn.restype = C.c_int
    return lib


def _check(code, name):
    if code:
        raise RuntimeError(f"PETSc {name} failed with error code {code}")


def set_schur_indices(factor, global_dofs, comm):
    """Register the centralized MUMPS Schur list collectively.

    PETSc expects all Schur indices on rank 0 and an empty IS on every
    other rank. Replicating the same IS on each rank triggers PETSC_ERR_SUP.
    """
    local_dofs = global_dofs if comm.rank == 0 else np.empty(0, dtype=PETSc.IntType)
    indices = PETSc.IS().createGeneral(
        np.asarray(local_dofs, dtype=PETSc.IntType), comm=PETSc.COMM_SELF
    )
    try:
        api = _api()
        _check(
            api.MatFactorSetSchurIS(
                C.c_void_p(int(factor.handle)), C.c_void_p(int(indices.handle))
            ),
            "MatFactorSetSchurIS",
        )
    finally:
        indices.destroy()


def copy_schur(factor, size, comm):
    """Return the dense contact Schur complement on rank zero only.

    Calls to get/restore are collective. The dense-array access is local to
    rank zero, where MUMPS's centralized Schur matrix lives.
    """
    api = _api()
    f = C.c_void_p(int(factor.handle))
    s = C.c_void_p()
    status = C.c_int()
    _check(
        api.MatFactorGetSchurComplement(f, C.byref(s), C.byref(status)),
        "MatFactorGetSchurComplement",
    )
    try:
        if comm.rank != 0:
            return None
        data = C.c_void_p()
        _check(api.MatDenseGetArrayRead(s, C.byref(data)), "MatDenseGetArrayRead")
        try:
            lda = (C.c_int64 if np.dtype(PETSc.IntType).itemsize == 8 else C.c_int32)()
            _check(api.MatDenseGetLDA(s, C.byref(lda)), "MatDenseGetLDA")
            raw = np.ctypeslib.as_array(
                C.cast(data, C.POINTER(C.c_double)), shape=(lda.value * size,)
            )
            return np.array(raw.reshape((lda.value, size), order="F")[:size, :], order="C")
        finally:
            _check(
                api.MatDenseRestoreArrayRead(s, C.byref(data)),
                "MatDenseRestoreArrayRead",
            )
    finally:
        _check(
            api.MatFactorRestoreSchurComplement(f, C.byref(s), status),
            "MatFactorRestoreSchurComplement",
        )

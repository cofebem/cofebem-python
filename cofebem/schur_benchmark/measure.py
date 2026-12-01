import os
from pathlib import Path
import resource
import sys
import numpy as np


def memory():
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    peak /= 1024.0**2 if sys.platform == 'darwin' else 1024.0
    try:
        rss = int(Path('/proc/self/statm').read_text().split()[1]) * os.sysconf('SC_PAGE_SIZE') / 2**20
    except (OSError, ValueError, IndexError):
        try:
            import psutil
            rss = psutil.Process().memory_info().rss / 2**20
        except ImportError:
            rss = None
    return {'rss_mib': rss, 'peak_mib': peak}


class Measure:
    def __init__(self, comm):
        from mpi4py import MPI
        self.MPI = MPI
        self.comm = comm
        self.times, self.local, self.mem = {}, {}, {}

    def __call__(self, key, fn):
        self.comm.Barrier()
        start = self.MPI.Wtime()
        result = fn()
        elapsed = self.MPI.Wtime() - start
        self.local[key] = elapsed
        self.times[key] = self.comm.allreduce(elapsed, op=self.MPI.MAX)
        return result

    def snapshot(self, name):
        self.mem[name] = memory()


def kd_order(x):
    """Deterministic geometric order, independent of MPI's DOF numbering."""
    def split(ids):
        if len(ids) < 2:
            return ids
        axis = int(np.argmax(np.ptp(x[ids], axis=0)))
        # Coordinates provide deterministic tie-breaking on a structured mesh.
        keys = [x[ids, k] for k in reversed(range(x.shape[1])) if k != axis]
        ids = ids[np.lexsort(tuple(keys + [x[ids, axis]]))]
        middle = len(ids) // 2
        return np.concatenate((split(ids[:middle]), split(ids[middle:])))
    return split(np.arange(len(x), dtype=np.int64))


def breakdown(t):
    names = ('mesh_s', 'forms_s', 'normals_s', 'assembly_s', 'schur_build_s',
             'schur_copy_s', 'interior_setup_s', 'kc_input_s', 'kc_analysis_s',
             'hss_compress_s', 'kc_factor_s', 'release_s', 'load_assembly_s',
             'external_factor_s', 'external_solve_s', 'interior_release_s')
    d = {k: t.get(k, 0.0) for k in names}
    d['cg_matvec_s'] = t['matvec_cg_s']
    d['cg_other_s'] = max(0., t['cg_s'] - t['matvec_cg_s'])
    d['other_matvec_s'] = t['matvec_other_s']
    d['gpcg_other_s'] = max(0., t['gpcg_s'] - t['cg_s'] - t['matvec_other_s'])
    d['other_s'] = max(0., t['pipeline_s'] - sum(d.values()))
    return d

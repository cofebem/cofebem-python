# Schur-complement contact benchmark

This package extends the supplied Schur/GPCG example with collective `mumps4py` solves for `Kc`, repeated MPI rank sweeps, memory measurements, and nine sets of PNG/SVG plots. Every plot includes the mesh dimensions, global DOFs and contact-node count.

The STRUMPACK routes are experimental: the supplied C++ binding targets the documented STRUMPACK 7.2 HSS interface. Native MUMPS/PETSc/STRUMPACK execution and compilation could not be tested in the authoring environment. Local Python checks passed; run the included MPI integration checks on your solver installation before using the benchmark results.

## What each case does

Let `c` contain all three displacement components at contact nodes and `i` contain the remaining DOFs:

$$K_c=K_{cc}-K_{ci}K_{ii}^{-1}K_{ic},\qquad S_{nn}=N^T K_c^{-1}N.$$

`N` lifts nodal normal forces to Cartesian contact forces. `Sc_nn @ f` applies `S_nn` by solving with the stored factors of `Kc`. No explicit inverse or dense compliance matrix is formed.

| CLI case | Construction of Kc | Solver for Kc | Full dense Kc input? |
|---|---|---|---|
| `dense` | PETSc/MUMPS, BLR disabled | Distributed mumps4py LU, BLR disabled | Yes |
| `blr` | PETSc/MUMPS, BLR enabled | Distributed mumps4py BLR factors and solves | Yes |
| `blr-schur` | PETSc/MUMPS, BLR enabled | Distributed mumps4py LU, BLR disabled | Yes |
| `hss-dense` | PETSc/MUMPS, BLR disabled, then HSS compression | STRUMPACK HSS/ULV | Yes |
| `hss-mf` | HSS construction from Schur actions and selected blocks | STRUMPACK HSS/ULV | No explicit global dense input |

All ranks participate in the Kc factorization and solves. The MUMPS paths scatter the dense Kc into distributed, one-based COO input. Contact RHS vectors and solutions use root gather/scatter. The RHS buffer is registered with mumps4py once and reused. SciPy is used only for coordinate matching in validation, never for the Kc solve.

The factorization labels are **LU** for MUMPS and **ULV** for HSS; this code does not perform an LLᵀ factorization.

## Start with BLR versus no BLR

Use your existing FEniCSx environment, with real double-precision PETSc, MPI-enabled MUMPS, and [mumps4py](https://github.com/imadki/mumps4py). NumPy, SciPy and Matplotlib are also needed. `mumps4py`, PETSc and any STRUMPACK binding must use compatible MPI and native-library builds. No sudo is required by this package.

Extract the archive and enter its `schur_benchmark` directory. First check native Schur extraction, ordering and repeated Kc solves on small analytic matrices:

```bash
mpirun -n 1 python check_native.py --backend mumps
mpirun -n 4 python check_native.py --backend mumps
```

Then run a small FEM smoke check:

```bash
python schur_scaling.py sweep --mesh 8 8 3 \
  --cases dense blr --ranks 1 2 --repeats 1 --warmup-runs 0 \
  --out results/schur_smoke
```

For your previous mesh and the full BLR comparison:

```bash
python schur_scaling.py sweep --mesh 50 50 5 \
  --cases dense blr blr-schur --ranks 1 2 4 8 \
  --repeats 3 --warmup-runs 1 --threads 1 \
  --blr-tol 1e-8 --out results/schur_blr_50x50x5
```

Launch `sweep` with plain Python: it starts a separate MPI process group for every run. It always includes the one-rank case and the no-BLR case for validation and comparison. Runs are shuffled within each repeat with a fixed seed. Warm-up runs are excluded from results. Keep different meshes or tolerance choices in separate output directories.

`--mpi-command` selects the launcher; `--mpi-args` supplies additional launcher options. For example, on an Open MPI installation that supports these options: `--mpi-args='--bind-to core --map-by core'`. Select rank counts that fit your physical cores and allocation. The default timeout is 3600 seconds per run; `--timeout 0` disables it.

A single worker can also be launched directly:

```bash
mpirun -n 4 python schur_scaling.py run --case blr --mesh 50 50 5 \
  --out results/single_blr
```

Use `sweep` for automatic validation and plots. For a direct `run`, set thread environment variables yourself. The sweep sets OpenMP and common BLAS thread counts from `--threads`.

## STRUMPACK HSS comparison

The optional bridge requires a STRUMPACK installation with MPI, ScaLAPACK and installed HSS headers, plus a C++17 compiler, CMake and pybind11. Use shared libraries or position-independent static libraries. Build against the same Python/MPI environment used to run FEniCSx:

```bash
cmake -S . -B build \
  -DPython_EXECUTABLE="$(command -v python)" \
  -Dpybind11_DIR="$(python -m pybind11 --cmakedir)" \
  -DSTRUMPACK_DIR=/path/to/strumpack/lib/cmake/STRUMPACK
cmake --build build -j 4
```

Replace the STRUMPACK directory with the directory containing `STRUMPACKConfig.cmake`. The extension is written beside `schur_scaling.py`. The [official installation instructions](https://portal.nersc.gov/project/sparse/strumpack/master/installation.html) describe the native dependencies.

The integration checks exercise dense-to-HSS, operator-to-HSS, selected blocks, external-load condensation, permutations and repeated solves. Three ranks also exercises a process count that does not fill a square BLACS grid:

```bash
mpirun -n 1 python check_native.py --backend hss
mpirun -n 3 python check_native.py --backend hss
```

Run a small all-backend check first, with a small leaf size so the HSS tree has several leaves:

```bash
python schur_scaling.py sweep --mesh 8 8 3 \
  --cases dense blr hss-dense hss-mf --ranks 1 2 \
  --hss-leaf 16 --repeats 1 --warmup-runs 0 \
  --out results/schur_hss_smoke
```

Then compare all backends on the same mesh:

```bash
python schur_scaling.py sweep --mesh 50 50 5 \
  --cases dense blr blr-schur hss-dense hss-mf --ranks 1 2 4 8 \
  --repeats 3 --threads 1 --hss-tol 1e-8 --hss-leaf 128 \
  --hss-max-rank 1024 --rhs-block 32 --out results/schur_all_50x50x5
```

For `hss-mf`, the default interior solver factors `Kii` with PETSc/MUMPS without BLR. If PETSc was built with STRUMPACK, `--interior-solver strumpack` uses its sparse LU for `Kii`; this is an independent option from the HSS representation of `Kc`. Use a separate output directory when changing it. The `hss-dense` construction still uses MUMPS Schur extraction.

### What “without dense Kc” means

STRUMPACK's HSS constructor requires both an operator callback and selected-block extraction. The operator callback computes

$$K_cX=K_{cc}X-K_{ci}\bigl(K_{ii}^{-1}(K_{ic}X)\bigr).$$

The selected-block callback applies this expression to basis columns and returns the requested rows. It does not assume cheap per-entry evaluation of either `Kc` or `Sc`. `--rhs-block` limits the temporary basis-column batch size. Each RHS is currently solved separately with PETSc; block triangular solves are a possible optimization.

After HSS construction and ULV factorization, GPCG uses the HSS solves directly. The sparse `Kii` factors are released before GPCG, after condensing any external load. Synchronized HSS extraction keeps the Python/PETSc callbacks collective across MPI ranks. The binding uses sequential HSS on one rank and distributed HSS on multiple ranks. Compression uses one OpenMP thread per rank so callbacks run on the MPI main thread; factorization and solves restore the requested setting.

This avoids explicitly assembling the full global dense Schur matrix. It can still be expensive: block extraction may require order `nc` or more interior RHS solves, and randomized sample arrays are replicated on each rank with storage proportional to the Schur dimension times sampling width. HSS stores dense diagonal leaves; small problems may fit entirely in one leaf, and high HSS ranks can approach dense storage. This route therefore needs measurement, rather than an assumed memory or speed advantage. Construction RHS counts are saved and plotted.

This is a separate HSS construction from the Schur operator. It does not extract an HSS Schur matrix from STRUMPACK's sparse multifrontal factors. PETSc's `MatFactorSetSchurIS` interface currently supports MUMPS and MKL Pardiso, not STRUMPACK.

## Plots and recorded results

| Figure | Content |
|---|---|
| `01_wall_time` | Pipeline, Schur construction, Kc factorization, GPCG, contact matvec and HSS construction versus MPI ranks |
| `02_strong_scaling` | Pipeline/matvec speedup and parallel efficiency |
| `03_memory` | Largest rank peak RSS, sum of rank peaks, and summed RSS at pipeline end |
| `04_vs_no_blr` | Time and memory ratios relative to no BLR at the same rank count |
| `05_work` | CG iterations, GPCG matvecs, interior RHS solves for HSS construction, and HSS rank |
| `06_pipeline_breakdown` | Stacked wall-time bars for all major computation phases |
| `07_gpcg_breakdown` | CG matvecs, other CG work, other matvecs and remaining GPCG work |
| `08_memory_stages` | Summed RSS after forms, Schur/Kii construction, Kc factors, before GPCG and after GPCG |
| `09_accuracy` | Force and gap differences from the one-rank no-BLR reference |

Each figure is saved as PNG and editable SVG. `scaling.csv` contains the aggregate table; `scaling.json` also contains all run records. Each run has `result.json`, `contact.npz`, its command and a log. Failed runs remain in the results instead of becoming zero measurements.

Regenerate plots without loading MPI, PETSc or FEniCSx:

```bash
python schur_scaling.py plot --input results/schur_blr_50x50x5/scaling.json
```

### Timing and memory definitions

- Times are **wall time**. Each reported phase uses the maximum elapsed time across ranks. Repeated-run curves show the median and min–max whiskers. The pipeline includes mesh/forms, construction, factorization, external load and GPCG; it excludes imports, MPI startup, result export and the separate fixed-work matvec benchmark. `job_s` records the broader subprocess time.
- Stacked bars use all disjoint intervals from the same rank: the rank with the longest pipeline time in that run. They are averaged over repeats, so the stack remains additive. Independently maximized phase times would not generally add to the pipeline time. CG matvec time is separated from the remaining CG time.
- `kc_solve_s` and `contact_comm_s` record solve and gather/scatter time within GPCG contact actions. They are nested diagnostic timings, not extra stacked phases. For HSS, `kc_solve_s` also includes its internal RHS broadcast and data redistribution.
- Peak RSS is the process lifetime high-water mark through pipeline end, including imports. Summing rank peaks does **not** give a simultaneous job peak. Stage RSS values are process snapshots, include allocator retention, and can stay high after factors are released. MiB means 2²⁰ bytes.
- BLR compresses MUMPS factors; it does not eliminate the dense Schur output or the distributed dense COO input. For the `50×50×5` mesh, `nc=2601` gives a `7803×7803` Schur matrix: about 464.5 MiB for one double-precision dense copy, before COO indices, factor workspace and temporary copies.
- HSS statistics include stored representation bytes, maximum off-diagonal rank and a lower bound on ULV scalar storage. They are not substitutes for whole-process RSS. A reported HSS rank at the configured cap merits checking accuracy and increasing `--hss-max-rank`.

### Accuracy and tolerances

Every completed run is matched by contact coordinates against the first converged one-rank no-BLR result. The default acceptance threshold is `--check-rtol 1e-5` for both relative force L2 difference and maximum gap difference divided by indentation. GPCG must also converge. Invalid groups remain visible with red crosses but are excluded from speedup and compression-gain ratios. Any failed measured repeat invalidates its group; the sweep exits with code 2 if a run fails validation or execution.

MUMPS BLR uses `ICNTL(35)=2` to keep compressed factors and use compressed solves. `CNTL(7)`, controlled by `--blr-tol`, is an **absolute** threshold. HSS has a relative tolerance (`--hss-tol`) and an absolute tolerance (`--hss-atol`, default 0). Identical numeric values do not impose identical accuracy. Compression can perturb symmetry/positive definiteness relevant to CG; the script reports negative-curvature breakdown and solution differences. HSS “compressed” status alone is not an error bound.

## Files and local checks

`Sc_nn`, `MumpsKc`, `HssKc` and `SchurAction` each have their own module. `fem.py` contains forms, normals and the existing GPCG algorithm with local timers. `petsc_schur.py` retains the PETSc C Schur-access route and handles the dense leading dimension. The C++ bridge and CMake file are optional for MUMPS-only runs.

```bash
python check_local.py
python check_local.py --plots /tmp/schur_plot_check
```

Local validation completed during authoring: Python syntax/import checks, 40 known complementary GPCG solutions plus negative curvature, mocked MUMPS input/RHS reuse and HSS permutation/callback checks, coordinate-based validation, additive timing and failure handling, and rendering of all nine figure families. Plot test data are explicitly synthetic and are not supplied as performance measurements. These checks cannot establish native compilation, MPI correctness or actual performance; `check_native.py` and the FEM smoke sweeps provide those checks on your installation.

## Interface references

- [mumps4py source and installation](https://github.com/imadki/mumps4py)
- [MUMPS user guide](https://mumps-solver.org/doc/userguide_5.9.1.pdf): ICNTL(35), CNTL(7), distributed input and centralized RHS/solution.
- [STRUMPACK HSS construction](https://portal.nersc.gov/project/sparse/strumpack/master/hss_matrices.html): operator and selected-block callbacks; sequential versus MPI classes.
- [STRUMPACK HSSMatrixMPI API](https://portal.nersc.gov/project/sparse/strumpack/master/classstrumpack_1_1HSS_1_1HSSMatrixMPI.html)
- [PETSc MatFactorSetSchurIS](https://petsc.org/release/manualpages/Mat/MatFactorSetSchurIS/): supported Schur-extraction backends.
- [PETSc MATSOLVERSTRUMPACK](https://petsc.org/release/manualpages/Mat/MATSOLVERSTRUMPACK/): sparse solver integration.

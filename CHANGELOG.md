# Changelog

All notable changes to **SDFRefine** are documented in this file.

## [0.3.0] - 2026-12-03

### Added
- **Stage 3.5 — Optional Lipschitz-Safe 7-Point Barycentric Gauss-Newton Vertex Polish (`Flexi-GN Polish`)** (`src/mesh/FlexiCubesBench.cu`, `src/mesh/AdaptiveSDFEngine.cpp`, `src/main.cpp`):
  - Minimizes the exact 7-point barycentric FlexiCubes surface objective $\sum_T \frac{1}{7} \sum_q f(p_q)^2 + \lambda_{\text{dev}}\|v - v_0\|^2$ using damped diagonal Gauss-Newton with exact $\|\nabla f\|$ Hessian scaling (handles non-exact displaced/rippled SDFs cleanly without step-size overshoot on already-converged flat faces).
  - Scale-invariant per-vertex safety clamp (`0.35 * minIncidentEdgeLen`) guarantees zero fold-overs and zero topology errors.
  - Exposed in ImGui as **`Stage 3.5: Flexi-GN Polish`** checkbox (OFF by default) + **`Polish Steps`** slider (`0..80`, default `20`), and added to the 1-click A/B Benchmark table.
  - **RTX 4090 Results (~1.5–2.2 ms polish cost):**
    - **Scene 1 (`32^3`):** `MaxErr 0.00082`, `RMSErr 0.000088` (3.1× RMS drop) — beats 200-step `64^3` FlexiCubes on MaxErr, RMSErr, triangle count (37% fewer), and speed (2.4× faster).
    - **Scene 2 (`32^3`):** `MaxErr 0.00229`, `RMSErr 0.000162` (2.3× RMS drop) — beats 200-step `64^3` FlexiCubes on MaxErr, RMSErr, triangle count, and speed (2.6× faster).
    - **Scene 3 (`32^3`):** `MaxErr 0.00501`, `RMSErr 0.000183` (1.8× RMS drop) — 2.3× lower MaxErr and 1.6× lower RMSErr than `64^3` FlexiCubes, 2.55× faster.
    - **Scene 4 (`24^3`/`32^3`):** 1.5×–2.0× RMS drop (`0.00079 -> 0.00040` at `24^3`, `0.00046 -> 0.00031` at `32^3`).

## [0.2.2] - 2026-12-03

### Added
- **Interactive Live FlexiCubes A/B Mode** (`src/mesh/FlexiCubesBench.cu`, `src/mesh/AdaptiveSDFEngine.cpp`, `src/main.cpp`):
  - Added **FlexiCubes** as a 3rd live radio option alongside **Surface Nets** and **DC QEF**, feeding directly into the shared Stage 4 CUDA–GL VBO exporter (so SDF Color, Texture Array, Ground-Truth Error Heatmap, Wireframe Overlay, and OBJ Export all work seamlessly on FlexiCubes!).
  - Added live sliders for `FlexiCubes Grid Res`, `FlexiCubes Adam Steps (0..250)`, `FlexiCubes L_dev Weight`, and `Optimal Diagonal (gamma)` toggle, with persistent GPU scratch buffers for zero per-frame allocations during animation.
  - Added `FlexiCubes Forward (2x Grid)` and `FlexiCubes Opt 200 (2x Grid)` rows directly into the 1-click ImGui **Run A/B Benchmark** table.

## [0.2.1] - 2026-12-03

### Added
- **Native CUDA FlexiCubes Comparison Benchmark** (`src/mesh/FlexiCubesBench.cu`, `--compare-flexicubes` CLI flag):
  - Evaluates FlexiCubes Forward (0 opt steps, $32^3/64^3/96^3$), FlexiCubes Optimized (200 native CUDA Adam steps minimizing 7-point barycentric SDF loss + $L_{\text{dev}}$ + periodic optimal $\gamma$ diagonal re-selection, $32^3/48^3/64^3$), and SDFRefine (`v0.2.0`) apples-to-apples across all 4 scenes.
- **Technical & Empirical Comparison Report** (`docs/FLEXICUBES_COMPARISON.md`).

## [0.2.0] - 2026-12-03

### Added
- **Manifold Multi-Vertex Cells with Exact Asymptotic Decider** (`src/mesh/CoarseDualMesh.cu`, `src/mesh/AdaptiveMesh.cuh`, `src/main.cpp`):
  - Added 6-face Union-Find edge-component partitioning (`computeCellEdgeComponents`) that separates multi-sheet / close-shape / thin-wall coarse cells into 1–4 independent vertices instead of pinching them into a single shared vertex.
  - Added exact **Asymptotic Decider** disambiguation on saddle faces (`evalSDFDist(faceCenter)`), guaranteeing 100% consistent topology across adjacent cells for both thin solid bridges and thin air gaps.
  - Packed per-edge component tags into a single `uint32_t` per cell (`d_cellEdgeCompMask`) and wired quad emission to index exact sheet vertices per local cube edge (`0..11`).
  - Added live **`Manifold Multi-Vertex Cells`** toggle in Stage 1 of the ImGui panel (ON by default).
  - Benchmark impact (all 4 scenes at $24^3$ now beat $96^3$ uniform DC on Max SDF Error with 4.3×–6.7× fewer triangles and 0 topology errors):
    - Scene 3 (`Twisted Multi-Mat`): MaxErr dropped **5.5×** (`0.0479 -> 0.0088`).
    - Scene 4 (`Thin Torus + Cutouts`): Eliminated the `0.00°` degenerate pinch, dropped MaxErr to `0.0053`, and cut slivers from `409` down to `264` (nearly 3× fewer slivers than $96^3$ DC).

## [0.1.1] - 2026-12-03

### Fixed
- **Box UV Stretching & Triangulation-Dependent Flickering** (`src/sdf/SDFEval.cuh`):
  - Replaced position-ratio `approxLocalNormal` on `SDF_BOX` / `SDF_ROUNDED_BOX` with the triangle's canonical local-space geometric normal (after `DISP_TWIST`/`DISP_BEND`), fixing wrong face-axis selection on non-cubical boxes (e.g., flat slabs and tall twisted boxes).
  - Restricted periodic seam wrapping (`adjustUVForSeam`) strictly to periodic UV axes (`U` on spheres/cylinders/cones/prisms, `U` and `V` on torus) so large planar box triangles spanning `> 1.0` unit no longer wrap and flicker when triangulation changes.
- **Thin-Wall Crease Projection Spikes** (`src/sdf/SDFEval.cuh`):
  - Guarded the 2-plane intersection fallback in `projectPointToSurface()` to ignore nearly anti-parallel opposing thin-wall normals (`dot(n, prevN) <= -0.35`) and verify that the candidate intersection actually reduces `|f(p)|` before accepting it. Cut Scene 4 max SDF error from `0.042` to `0.0064` with zero regressions.

## [0.1.0] - 2026-12-03

### Added
- **Standalone CUDA 12.8 + OpenGL 3.3 Core Project**: CMake build with `FetchContent` for GLFW, GLAD, and Dear ImGui, targeting SM 8.9 (RTX 4090).
- **BVH-Accelerated SDF & Material Core** (`src/sdf/`):
  - Union/modifier BVH construction and traversal (`BVHBuilder.h`, `SDFEval.cuh`).
  - 13 analytical SDF primitives, CSG operations (union/subtract/intersect + smooth blends), displacements (`SINE`, `TWIST`, `BEND`, `RIPPLE`), dominant primitive ID tracking, and seam-aware primitive UV generation.
- **Stage 1 — Sparse Coarse Dual Mesh Extraction** (`src/mesh/CoarseDualMesh.cu`):
  - BVH-accelerated $8^3$ macro-block empty-space scouting (`kScoutActiveBlocks`).
  - Live A/B base-mesh toggle between **Surface Nets** and **Dual Contouring QEF**.
  - **FlexiCubes-inspired optimal quad triangulation** scoring both candidate diagonals against the BVH-SDF.
  - Exact topological sign-transition CCW quad winding and deterministic GPU edge adjacency construction via CUB `DeviceRadixSort`.
- **Stage 2 & 3 — Parallel Adaptive Refinement & Ohtake Optimization** (`src/mesh/AdaptiveRefine.cu`):
  - $K$-sample $\arg\max |f(p)|$ edge error evaluation with golden-section peak refinement, CSG `primID` material-seam bisection, and crease-aware surface projection.
  - Triangle centroid interior error check boosting the longest offending edge.
  - Lock-free independent-set **2-to-4 edge splitting** with Rivara longest-edge split priority (`kTriVoteSplit` -> `kConfirmSplits` -> CUB `ExclusiveSum` -> `kApplySplits`).
  - Parallel **Ohtake SDF-error + normal-matching + material-seam + Delaunay sliver-rescue edge flipping**, protected by an $O(1)$ GPU open-addressed edge hash set.
  - **Ohtake Dual–Primal centroid-plane QEF** vertex snapping and tangential relaxation with surface-error guards.
  - Optional Stage 3 flat-region independent-set edge collapse.
- **Stage 4 & 5 — CUDA–GL Interop, Telemetry & Workbench** (`src/mesh/RenderExport.cu`, `src/main.cpp`, `src/Shaders.h`):
  - Zero-copy CUDA–OpenGL VBO export with crease-split normals and `sampler2DArray` texture support.
  - Ground-truth BVH **SDF Error Heatmap** fragment shader, Feature Overlay, Wireframe Overlay, and OBJ export.
  - GPU 7-sample-per-triangle surface error metrics, minimum-angle / sliver metrics, and full topology integrity verifier (`TopoErr`).
  - Headless `--benchmark <scene_id>` CLI mode and interactive 1-click A/B benchmark table.
  - Live scene animations across all 4 test scenes (on by default, `Space` to pause/resume) and logarithmic `Tri Budget` slider down to `100` triangles (`Coarse Grid Res` down to `6`).

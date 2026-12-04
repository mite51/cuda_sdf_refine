# Changelog

All notable changes to **SDFRefine** are documented in this file.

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

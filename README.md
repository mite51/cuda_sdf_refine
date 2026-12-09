# SDFRefine

GPU adaptive surface extraction for signed distance fields, written in CUDA 12.8 with an OpenGL 3.3 / Dear ImGui workbench.

Grid-based extractors (Marching Cubes, Surface Nets, Dual Contouring, FlexiCubes) tie triangle density to the voxel grid, so capturing small details means a fine grid that oversamples flat areas. SDFRefine starts from a **coarse** dual mesh (e.g. 24³) and refines it on the GPU only where the surface needs it:

- **Sparse coarse extraction**: BVH-accelerated 8³ macro-block scouting, Surface Nets or Dual Contouring QEF base mesh, manifold multi-vertex cells with an asymptotic decider, and FlexiCubes-style optimal quad diagonals.
- **Adaptive edge refinement**: K-sample argmax |f| error per edge, triangle-centroid checks and CSG material-seam bisection, followed by lock-free independent-set 2-to-4 splits.
- **Ohtake mesh optimization**: parallel SDF-error / normal / Delaunay edge flips and dual-primal centroid-plane QEF vertex snapping that locks vertices onto sharp creases and corners.
- **Zero-copy output**: results go straight into OpenGL VBOs via CUDA–GL interop, with GPU error metrics and a topology verifier.

On an RTX 4090 a full rebuild takes about 5–7 ms. At 24³–32³ it matches or beats much finer uniform grids (and 200-step optimized FlexiCubes) on max SDF error with fewer triangles. See [docs/FLEXICUBES_COMPARISON.md](docs/FLEXICUBES_COMPARISON.md) for the numbers.

## Requirements

- NVIDIA GPU. The build targets **SM 8.9** (RTX 40-series); change `CUDA_ARCHITECTURES` in [CMakeLists.txt](CMakeLists.txt) for other GPUs.
- CUDA Toolkit 12.x (developed against 12.8)
- CMake ≥ 3.20
- A C++17 compiler (developed with MSVC / Visual Studio on Windows)
- Git (CMake `FetchContent` downloads GLFW 3.3.8, GLAD and Dear ImGui v1.91.5 on first configure)

## Building

```powershell
cmake -S . -B build
cmake --build build --config Release
```

The executable is written to `build/Release/SDFRefine.exe`. The `assets/` folder (debug textures) is copied next to it automatically.

## Running

### Interactive workbench

```powershell
.\build\Release\SDFRefine.exe
```

**Camera:** left-drag to orbit, middle/right-drag to pan, scroll to zoom. **Space** pauses or resumes scene animation, **Esc** quits.

The ImGui panel lets you:

- pick one of 4 test scenes: Sharp CSG, Sub-Voxel Micro-Detail on Flat Box, Twisted Multi-Material + Blend, Thin Torus + Sharp Cutouts
- switch the base mesh between **Surface Nets**, **DC QEF** and **FlexiCubes**
- tune refinement: coarse grid res, max rounds, error threshold, edge samples (K), min edge length, triangle budget
- toggle each stage: centroid check, material seams, Ohtake flips, Ohtake QEF, flat-region collapse (Stage 3), Flexi-GN polish (Stage 3.5)
- view the result as SDF colors, textures, a ground-truth **SDF error heatmap**, a feature overlay or a wireframe
- run a 1-click **A/B benchmark** table and **Export OBJ** (`refined_mesh.obj`)

### Headless modes

```powershell
.\build\Release\SDFRefine.exe --benchmark 0
```

Runs the refinement benchmark on one scene (`0`–`3`) at a 24³ coarse grid, error threshold 0.002, 8 rounds.

```powershell
.\build\Release\SDFRefine.exe --compare-flexicubes
```

Runs the native-CUDA FlexiCubes (forward and 200-step Adam-optimized) vs. SDFRefine comparison across all scenes.

## Project layout

| Path | Contents |
|---|---|
| `src/main.cpp` | Window, ImGui workbench, CLI modes |
| `src/Scenes.h` | The 4 test scenes |
| `src/Shaders.h`, `src/Camera.*` | Rendering shaders and orbit/pan camera |
| `src/sdf/` | SDF primitives, CSG ops, displacements, BVH build and traversal |
| `src/mesh/CoarseDualMesh.cu` | Stage 1: sparse coarse dual mesh and edge adjacency |
| `src/mesh/AdaptiveRefine.cu` | Stages 2–3: edge eval, splits, flips, QEF snapping, collapse |
| `src/mesh/FlexiCubesBench.cu` | FlexiCubes baseline and Stage 3.5 Flexi-GN polish |
| `src/mesh/RenderExport.cu` | Stages 4–5: CUDA–GL export, quality metrics, topology check |
| `src/mesh/AdaptiveSDFEngine.*` | Host-side pipeline orchestration |
| `docs/` | Technical overview and FlexiCubes comparison |

## Documentation

- [docs/TECHNICAL_OVERVIEW.md](docs/TECHNICAL_OVERVIEW.md): pipeline, GPU data structures and algorithms
- [docs/FLEXICUBES_COMPARISON.md](docs/FLEXICUBES_COMPARISON.md): benchmark method and results
- [CHANGELOG.md](CHANGELOG.md): version history

## Known limitations

- Features thinner than a coarse voxel that don't flip any coarse corner sign (tiny floating islands, hairline bridges) are not found by Stage 1; use a finer coarse grid.
- The mesh is rebuilt from scratch each frame, so triangulation can shift slightly between frames when primitives animate.

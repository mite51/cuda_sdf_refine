# SDFRefine — Technical Overview

## 1. Motivation & Core Idea

Grid-based SDF surface extractors (Marching Cubes, Surface Nets, Dual Contouring, FlexiCubes) couple triangle density directly to the voxel grid: capturing sub-voxel details forces fine grids that heavily oversample flat regions.

**SDFRefine** decouples geometric detail from voxel resolution on GPU by combining four complementary ideas into a single CUDA 12.8 pipeline:

1. **BVH & Sparse Macro-Block Backbone (from `CudaSDF`)**: Only $8^3$ macro-blocks intersecting the zero-level set are evaluated; every SDF query returns `(distance, color, dominantPrimID, preDispLocalPos)`.
2. **Adaptive Argmax Edge Refinement**: Starting from a coarse indexed surface mesh (e.g., $24^3$), sample $K$ points along each edge to locate $\arg\max_{t} |f(p(t))|$ (plus triangle centroid error and CSG material seams), project onto $f=0$, and split 2 triangles into 4 in parallel until all edges fall below an error threshold.
3. **FlexiCubes-Inspired Optimal Quad Triangulation**: When triangulating coarse dual quads, evaluate both candidate diagonals against the analytical BVH-SDF and pick the diagonal with lower surface error, better crease/material alignment, and healthier angles.
4. **Ohtake et al. Dynamic Mesh Optimization (Dual–Primal QEF + Edge Flips)**: Interleave parallel SDF-error/Delaunay edge flips and centroid-plane QEF vertex snapping between split rounds so existing vertices lock directly onto sharp CSG creases and corners instead of wasting triangles approximating sharp edges.

---

## 2. Pipeline Overview

```mermaid
flowchart TD
    A["Host Scene + Union/Modifier BVH"] --> B["Stage 1: Sparse Coarse Extraction\n8^3 Block Scout -> SurfaceNet / DC QEF"]
    B --> C["FlexiCubes Quad Diagonal Selection\n+ CUB RadixSort Edge Adjacency Table"]
    C --> D{"Stage 2: Parallel Refinement Rounds\n(0..16 Rounds)"}
    D --> E["2a. kEvalEdges (K-sample argmax |f| + Seam)\n+ kEvalTriInteriors (Centroid Boost)"]
    E --> F["2b. Independent-Set 2-to-4 Edge Splits\nRivara Tri-Vote -> CUB Scan -> Race-Free Apply"]
    F --> G["2c. Independent-Set Ohtake Edge Flips\nEdge Hash Guard + SDF/Normal/Delaunay Gain"]
    G --> H["2d. Ohtake Dual-Primal Vertex Snap & Relax\nCentroid Plane QEF Scatter -> 3x3 Solve"]
    H -->|"Not Converged & Under Tri Budget"| D
    H -->|"Done"| I["Stage 3 (Optional): Flat-Region Collapse"]
    I --> J["Stage 4: Zero-Copy CUDA-GL VBO Export\nDominant PrimID, Seam-Aware UVs, Crease Normals"]
    J --> K["Stage 5: GPU Quality Metrics & Topo Verifier"]
```

---

## 3. GPU Data Structures (`src/mesh/AdaptiveMesh.cuh`)

Rather than pointer-based half-edge structures (which fragment GPU memory and complicate parallel mutation), the mesh lives in pre-allocated flat Structure-of-Arrays (SoA) buffers:

- **Vertices (`maxVerts`)**: `d_vPos`, `d_vNormal`, `d_vPrimID`, `d_vFeature` (`SMOOTH`, `CREASE`, `CORNER`, `MAT_SEAM`), plus per-vertex symmetric $3\times 3$ QEF accumulators (`d_vQefA[6*V]`, `d_vQefB[3*V]`).
- **Triangles (`maxTris`)**: `d_tVerts` `(v0, v1, v2)` in strict CCW outward winding, `d_tEdges` `(e01, e12, e20)` where slot `s` always corresponds to edge `(v[s], v[(s+1)%3])`, and `d_tAlive`.
- **Edges (`maxEdges`)**: `d_eV0`, `d_eV1`, and **separate** `d_eT0`, `d_eT1` arrays (`int*`) alongside `d_eError`, `d_eSplitPos`, and `d_eFlags`.

### Why Separate `d_eT0` and `d_eT1` Arrays Matter
During parallel splits and flips, two independent operations may touch opposite sides of the same outer diamond edge `e_outer`. Because `t0` updates only the slot pointing to `t0` while `t_other` updates only the slot pointing to `t_other`, keeping `d_eT0` and `d_eT1` in separate 32-bit arrays makes concurrent outer-edge pointer updates **100% race-free without atomics**.

---

## 4. Key Algorithms

### Stage 1: Coarse Indexed Dual Mesh (`src/mesh/CoarseDualMesh.cu`)
1. `kScoutActiveBlocks` tests each $8^3$ macro-block center against the BVH-SDF (`|d| <= r_block`), skipping empty space.
2. `kMarkSurfaceCells` evaluates the 8 cell corners and, when `useManifoldCells` is enabled, runs **Manifold Multi-Vertex Cell partitioning** (`computeCellEdgeComponents`): a 6-face Union-Find partitions the cell's sign-changing cube edges into $1..4$ disconnected surface sheets, using an exact **Asymptotic Decider** (`evalSDFDist(faceCenter)`) on saddle faces so adjacent cells always agree on thin solid bridges vs. thin air gaps. Per-edge component IDs pack into a single `uint32_t` (`d_cellEdgeCompMask`), and CUB `ExclusiveSum` allocates $1..4$ contiguous vertex slots per cell.
3. `kSolveCoarseVertices` solves each sheet component independently (using only that sheet's edge crossings) with live A/B switching between:
   - **Surface Nets**: edge-crossing average + Newton projection clamped to cell bounds.
   - **Dual Contouring QEF**: normal-clustered 2/3-plane intersection with regularized QEF fallback.
4. `kEmitCoarseTriangles` emits 2 indexed triangles per sign-changing X/Y/Z grid edge, indexing each cell's exact sheet vertex via `(d_cellEdgeCompMask[p] >> (localEdge * 2)) & 3`, with **exact topological sign-transition CCW winding** (ensuring every interior edge is traversed forward in one triangle and backward in the other). When `useFlexiDiag` is enabled, `pickFlexiDiagonal` evaluates both diagonals at 3 edge points + 2 triangle centroids plus normal/material alignment and selects the better split.
5. **Deterministic Edge Table**: `kEmitHalfEdges` writes canonical 64-bit keys `(min(a,b) << 32) | max(a,b)` with `(triId << 2) | slot`; `cub::DeviceRadixSort::SortPairs` + `ExclusiveSum` deduplicates edges and populates `d_eT0`, `d_eT1`, and `d_tEdges`. Any edge with $>2$ incident triangles is flagged `EDGE_NON_MANIFOLD` and locked from mutation.

### Stage 2a: Edge & Interior Evaluation (`src/mesh/AdaptiveRefine.cu`)
- `kEvalEdges` samples $K$ interior points $t \in [0.15, 0.85]$ along each edge, refines the peak with 2 local search steps, checks `primID` transitions via 4-step bisection (to align edges along CSG material seams), and projects the peak onto $f=0$ using damped Newton steps with a 2-plane crease intersection fallback and triangle fold-over check.
- `kEvalTriInteriors` evaluates $|f|$ at every triangle centroid; if it exceeds `errorThreshold`, it boosts the triangle's longest edge via ordered float `atomicMax`.

### Stage 2b: Lock-Free Independent-Set 2-to-4 Edge Splitting
- `kTriVoteSplit`: each triangle votes for at most one qualifying edge, scored by `error * sqrt(edgeLen)` (Rivara longest-edge preference prevents sliver cascades).
- `kConfirmSplits`: an edge splits in this round iff both adjacent triangles voted for it.
- CUB `ExclusiveSum` assigns deterministic output slots (`+1 vert, +2 tris, +3 edges` per split), clamped to `maxTrisBudget` and buffer capacity.
- `kApplySplits` updates all confirmed diamonds in parallel with zero locks.

### Stage 2c: Parallel Ohtake Edge Flipping
- `kBuildEdgeHashTable` inserts all active canonical edge keys into an open-addressed GPU hash set (`O(1)` lookup prevents ever flipping into a pre-existing edge).
- `kEvalFlips` scores each interior edge flip `(u0, u1) -> (o1, o0)` combining:
  - SDF midpoint & centroid error reduction,
  - Ohtake normal-matching energy reduction,
  - Material-seam alignment (`primID` consistency),
  - Delaunay sliver-rescue rule (flips `< 25°` slivers when angle improves without hurting SDF fit or crossing creases).
- Both triangle voting (`kTriVoteFlip`) and opposite-vertex voting (`kVertVoteFlip`) guarantee that no two concurrent flips share a triangle or create the same new diagonal.

### Stage 2d: Ohtake Dual–Primal Vertex Snapping & Relaxation
- `kAccumulateOhtakeDualPlanes`: every triangle projects its centroid $c_T$ onto $f=0$, evaluates the true SDF normal $m_T = \nabla f(c_T)$, and atomically scatters area-weighted plane quadric $(m_T m_T^T, m_T (m_T \cdot c_T))$ to its 3 vertices.
- `kSolveOhtakeVertices`: solves the scale-invariant regularized $3\times 3$ QEF per vertex (anchored to tangentially relaxed position on smooth vertices, or current position on creases so vertices slide directly onto sharp edges/corners), guarded by local displacement clamping and a surface-error check.

### Stage 4 & 5: CUDA–GL Interop & Verification (`src/mesh/RenderExport.cu`)
- Alive triangles are compacted via CUB scan and written directly into OpenGL-registered VBOs (`pos`, `normal`, `color`, `uv`, `primID`) with zero CPU readback.
- `kComputeQualityMetrics` evaluates 7 barycentric SDF samples per triangle + minimum angles; `kVerifyTopology` checks every alive triangle/edge back-pointer invariant (`TopoErr` must be `0`).

---

## 5. Known Limitations & Future Directions

1. **Sub-Voxel Unsampled Thin Features**: Manifold Multi-Vertex Cells (`useManifoldCells`) cleanly separate multi-sheet cells whenever coarse corners capture the sign change (thin bridges, close cutouts, saddle faces). However, if a feature is completely thinner than a coarse voxel *without* flipping any coarse corner sign (e.g., a tiny floating island or hairline bridge between two same-sign corners), Stage 1 cannot see it without either a finer coarse grid or a targeted 1-level local octree split on cells where two primitives nearly touch.
2. **Temporal Coherence During Animation**: Rebuilding from scratch every frame runs in ~5–7 ms on an RTX 4090, which is interactive, though edge flips and triangulations can subtly shift frame-to-frame on moving primitives.
3. **Small Disconnected Topology**: Features completely smaller than a coarse cell (floating islands or pinholes that don't flip any coarse corner sign) cannot be discovered by edge refinement alone.

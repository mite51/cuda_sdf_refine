#pragma once

#include "../sdf/SDFTypes.cuh"
#include <cstdint>

#define SDF_BLOCK_SIZE 8
#define SDF_BLOCK_SIZE_CUBED (SDF_BLOCK_SIZE * SDF_BLOCK_SIZE * SDF_BLOCK_SIZE)

// Edge flags
enum EdgeFlags : uint8_t {
    EDGE_ALIVE        = 1 << 0,
    EDGE_NEEDS_SPLIT  = 1 << 1,
    EDGE_IS_CREASE    = 1 << 2,
    EDGE_IS_MAT_SEAM  = 1 << 3,
    EDGE_NON_MANIFOLD = 1 << 4
};

// Vertex feature tags
enum VertFeature : uint8_t {
    VERT_SMOOTH   = 0,
    VERT_CREASE   = 1,
    VERT_CORNER   = 2,
    VERT_MAT_SEAM = 3
};

// Stage 1 / Pipeline mode (live A/B testable)
enum class CoarseBaseMode : int {
    SurfaceNets = 0,
    DualContouringQEF = 1,
    FlexiCubes = 2
};

struct RefinementParams {
    CoarseBaseMode baseMode = CoarseBaseMode::SurfaceNets;
    int   coarseGridRes = 24;        // Coarse voxel grid resolution (or FlexiCubes grid res)
    float errorThreshold = 0.0025f;  // Target max |f(p)| error along edges & centroids
    int   maxRounds = 8;             // Max refinement rounds (0 = base mesh only)
    int   edgeSamples = 5;           // K samples along each edge
    int   maxTrisBudget = 400000;    // Safety cap on triangles
    float minEdgeLength = 0.003f;    // Stop splitting below this length

    // FlexiCubes A/B mode parameters
    int   flexiOptSteps = 100;       // 0 = raw FlexiCubes Forward (DMC), >0 = Adam optimized
    float flexiLambdaDev = 0.005f;   // L_dev regularization weight

    // Feature & algorithm toggles for live A/B comparison
    bool  useManifoldCells = true;   // Multi-vertex manifold cells w/ Asymptotic Decider (fixes close-shape pinches!)
    bool  useFlexiDiag = true;       // FlexiCubes-style optimal quad diagonal choice
    bool  useCentroidCheck = true;   // Split longest edge if triangle centroid error > threshold
    bool  useMaterialSeams = true;   // Refine & align edges at primID transitions
    bool  useOhtakeFlips = true;     // Parallel SDF-error + Delaunay edge flips
    int   flipsPerRound = 2;
    bool  useOhtakeQEF = true;       // Dual-Primal centroid-plane QEF vertex snap & relax
    float relaxStrength = 0.20f;     // Tangential smoothing on smooth vertices
    bool  useFlatCollapse = false;   // Optional Stage 3 flat-region edge collapse
    bool  useFlexiAdamPolish = false; // Optional Stage 3.5: scale-invariant 7-pt barycentric GN vertex polish (off by default)
    int   polishSteps = 20;          // Number of Adam polish steps (0..80)
    bool  creaseSplitNormals = true; // Sharp normals across creases in render export
    float creaseAngleDeg = 35.0f;    // Angle threshold for sharp normals
};

struct KernelTimings {
    float scoutMs = 0.0f;
    float coarseExtractMs = 0.0f;
    float buildEdgesMs = 0.0f;
    float evalEdgesMs = 0.0f;
    float splitMs = 0.0f;
    float flipMs = 0.0f;
    float ohtakeSnapMs = 0.0f;
    float collapseMs = 0.0f;
    float polishMs = 0.0f;
    float exportMs = 0.0f;
    float metricsMs = 0.0f;
    float totalMs = 0.0f;
    int   roundsExecuted = 0;
    int   totalSplits = 0;
    int   totalFlips = 0;
    int   totalCollapses = 0;
};

struct MeshQualityMetrics {
    int   numVerts = 0;
    int   numTris = 0;
    int   numEdges = 0;
    int   activeBlocks = 0;
    float maxSdfError = 0.0f;
    float rmsSdfError = 0.0f;
    float minAngleDeg = 0.0f;
    float avgMinAngleDeg = 0.0f;
    int   sliverCount = 0;      // triangles with min angle < 15 deg
    int   integrityErrors = 0;  // topology invariant violations (should be 0!)
};

// Coarse grid buffers (sparse 8^3 macro-blocks)
struct CoarseGridGPU {
    float3 origin;
    float  cellSize;
    unsigned int width, height, depth;
    int3   blocksDim;
    int    maxBlocks;
    int    maxActiveBlocks;

    int*          d_activeBlocks = nullptr;
    int*          d_activeBlockCount = nullptr;
    int*          d_blockToActiveId = nullptr;
    unsigned char* d_cornerMasks = nullptr;
    uint32_t*     d_cellEdgeCompMask = nullptr; // 2 bits per cube edge (0..11) -> sheet component ID (0..3)
    unsigned int* d_cellCounts = nullptr;
    unsigned int* d_cellVertexOffsets = nullptr;
    unsigned int* d_quadCounts = nullptr;
    unsigned int* d_quadOffsets = nullptr;
};

// Dynamic indexed manifold mesh stored in SoA device buffers
struct AdaptiveMeshGPU {
    int maxVerts = 0;
    int maxTris  = 0;
    int maxEdges = 0;

    int numVerts = 0;
    int numTris  = 0;
    int numEdges = 0;

    // Vertices
    float3*  d_vPos = nullptr;
    float3*  d_vNormal = nullptr;
    int*     d_vPrimID = nullptr;
    uint8_t* d_vFeature = nullptr;

    // Triangles: v=(v0,v1,v2) CCW; e=(e01,e12,e20)
    int3*    d_tVerts = nullptr;
    int3*    d_tEdges = nullptr;
    uint8_t* d_tAlive = nullptr;

    // Edges: separate t0/t1 arrays ensure race-free concurrent outer-edge updates!
    int*     d_eV0 = nullptr;
    int*     d_eV1 = nullptr;
    int*     d_eT0 = nullptr;
    int*     d_eT1 = nullptr;
    float*   d_eError = nullptr;
    float3*  d_eSplitPos = nullptr;
    uint8_t* d_eFlags = nullptr;

    // Split / Flip voting & scan scratch
    int*          d_triVote = nullptr;      // winning edge per triangle
    int*          d_vertVote = nullptr;     // winning edge per vertex (for flips & collapses)
    unsigned int* d_edgeConfirm = nullptr;  // 0/1 confirmed flag
    unsigned int* d_edgeScan = nullptr;     // exclusive scan of confirmed flags
    float*        d_flipGain = nullptr;

    // Ohtake Dual-Primal vertex plane QEF accumulators (per vertex)
    // A is symmetric 3x3: [a00, a01, a02, a11, a12, a22]
    float*   d_vQefA = nullptr;             // 6 * maxVerts
    float*   d_vQefB = nullptr;             // 3 * maxVerts
    float*   d_vRelaxSum = nullptr;         // 3 * maxVerts (neighbor position sum)
    float*   d_vWeightSum = nullptr;        // maxVerts (area weight sum)
    float*   d_vRelaxCount = nullptr;       // maxVerts
    float*   d_vMinNormalDot = nullptr;     // maxVerts (detects sharp creases)
    float*   d_vMaxEdgeLen = nullptr;       // maxVerts (safe displacement clamp)

    // Edge existence hash table (open addressing, power-of-2 capacity) for O(1) non-manifold flip guard
    uint64_t* d_edgeHashKeys = nullptr;
    int       edgeHashCapacity = 0;

    // Radix sort scratch for initial edge table construction
    uint64_t* d_halfEdgeKeysIn = nullptr;
    uint64_t* d_halfEdgeKeysOut = nullptr;
    uint32_t* d_halfEdgeValsIn = nullptr;
    uint32_t* d_halfEdgeValsOut = nullptr;
    unsigned int* d_heIsHead = nullptr;
    unsigned int* d_heEdgeIds = nullptr;

    // CUB temp storage
    void*  d_cubTemp = nullptr;
    size_t cubTempBytes = 0;
};

// Render VBO pointers (CUDA-GL interop targets)
struct RenderBuffersGPU {
    float4*       d_vertices = nullptr;
    float4*       d_normals = nullptr;
    float4*       d_colors = nullptr;
    float2*       d_uvs = nullptr;
    float*        d_primIDs = nullptr;
    unsigned int  maxRenderVerts = 0;
};

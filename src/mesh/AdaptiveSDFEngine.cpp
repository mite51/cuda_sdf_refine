#include "AdaptiveSDFEngine.h"
#include <iostream>
#include <fstream>
#include <algorithm>
#include <cstring>

static inline void checkCuda(cudaError_t err, const char* msg) {
    if (err != cudaSuccess) {
        std::cerr << "[CUDA ERROR] " << msg << ": " << cudaGetErrorString(err) << std::endl;
    }
}

extern "C" void cudaQueryCubTempBytes(int maxItems, int maxHalfEdges, size_t* outBytes);
extern "C" void launchStage1ScoutAndExtract(
    CoarseGridGPU& g, AdaptiveMeshGPU& mesh, const SDFSceneGPU& scene,
    const RefinementParams& params,
    int& outActiveBlocks, int& outVerts, int& outTris, int& outEdges,
    float& outScoutMs, float& outExtractMs, float& outBuildEdgesMs);
extern "C" void launchStage2And3Refine(
    AdaptiveMeshGPU& mesh, const SDFSceneGPU& scene, const RefinementParams& params,
    KernelTimings& timings);
extern "C" void launchStage4Export(
    AdaptiveMeshGPU& mesh, const SDFSceneGPU& scene, const RenderBuffersGPU& outBufs,
    const RefinementParams& params, unsigned int& outRenderVertCount, float& outExportMs);
extern "C" void launchStage5Metrics(
    AdaptiveMeshGPU& mesh, const SDFSceneGPU& scene, bool verifyTopo,
    MeshQualityMetrics& outMetrics, float& outMetricsMs);
extern "C" void launchFlexiCubesIntoMesh(
    CoarseGridGPU& g, AdaptiveMeshGPU& mesh, const SDFSceneGPU& scene,
    const RefinementParams& params, int& outActiveBlocks, KernelTimings& timings);
extern "C" void launchAdaptiveFlexiPolish(
    AdaptiveMeshGPU& mesh, const SDFSceneGPU& scene, const RefinementParams& params, float& outPolishMs);

AdaptiveSDFEngine::AdaptiveSDFEngine() {
    m_boundsMin = make_float3(-1.35f, -1.35f, -1.35f);
    m_boundsMax = make_float3( 1.35f,  1.35f,  1.35f);
}

AdaptiveSDFEngine::~AdaptiveSDFEngine() {
    FreeCoarseGrid();
    FreeMeshBuffers();
    if (d_primitives) cudaFree(d_primitives);
    if (d_bvhNodes) cudaFree(d_bvhNodes);
}

void AdaptiveSDFEngine::FreeMeshBuffers() {
    auto f = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
    f(m_mesh.d_vPos); f(m_mesh.d_vNormal); f(m_mesh.d_vPrimID); f(m_mesh.d_vFeature);
    f(m_mesh.d_tVerts); f(m_mesh.d_tEdges); f(m_mesh.d_tAlive);
    f(m_mesh.d_eV0); f(m_mesh.d_eV1); f(m_mesh.d_eT0); f(m_mesh.d_eT1);
    f(m_mesh.d_eError); f(m_mesh.d_eSplitPos); f(m_mesh.d_eFlags);
    f(m_mesh.d_triVote); f(m_mesh.d_vertVote);
    f(m_mesh.d_edgeConfirm); f(m_mesh.d_edgeScan); f(m_mesh.d_flipGain);
    f(m_mesh.d_vQefA); f(m_mesh.d_vQefB); f(m_mesh.d_vRelaxSum);
    f(m_mesh.d_vWeightSum); f(m_mesh.d_vRelaxCount);
    f(m_mesh.d_vMinNormalDot); f(m_mesh.d_vMaxEdgeLen);
    f(m_mesh.d_edgeHashKeys);
    f(m_mesh.d_halfEdgeKeysIn); f(m_mesh.d_halfEdgeKeysOut);
    f(m_mesh.d_halfEdgeValsIn); f(m_mesh.d_halfEdgeValsOut);
    f(m_mesh.d_heIsHead); f(m_mesh.d_heEdgeIds);
    f(m_mesh.d_cubTemp);
}

void AdaptiveSDFEngine::AllocateMeshBuffers(int maxVerts, int maxTris) {
    FreeMeshBuffers();
    int maxEdges = (maxTris * 3) / 2 + 65536;
    if (maxEdges < maxTris) maxEdges = maxTris;

    m_mesh.maxVerts = maxVerts;
    m_mesh.maxTris  = maxTris;
    m_mesh.maxEdges = maxEdges;

    // Power-of-2 hash capacity >= 3 * maxEdges
    int hashCap = 1;
    while (hashCap < maxEdges * 3) hashCap <<= 1;
    m_mesh.edgeHashCapacity = hashCap;

    int maxHalfEdges = maxTris * 3;
    int maxScanItems = std::max({maxEdges, maxHalfEdges, 64 * 64 * 64});
    cudaQueryCubTempBytes(maxScanItems, maxHalfEdges, &m_mesh.cubTempBytes);
    m_mesh.cubTempBytes = std::max(m_mesh.cubTempBytes, (size_t)(32 * 1024 * 1024));

    checkCuda(cudaMalloc(&m_mesh.d_vPos, maxVerts * sizeof(float3)), "d_vPos");
    checkCuda(cudaMalloc(&m_mesh.d_vNormal, maxVerts * sizeof(float3)), "d_vNormal");
    checkCuda(cudaMalloc(&m_mesh.d_vPrimID, maxVerts * sizeof(int)), "d_vPrimID");
    checkCuda(cudaMalloc(&m_mesh.d_vFeature, maxVerts * sizeof(uint8_t)), "d_vFeature");

    checkCuda(cudaMalloc(&m_mesh.d_tVerts, maxTris * sizeof(int3)), "d_tVerts");
    checkCuda(cudaMalloc(&m_mesh.d_tEdges, maxTris * sizeof(int3)), "d_tEdges");
    checkCuda(cudaMalloc(&m_mesh.d_tAlive, maxTris * sizeof(uint8_t)), "d_tAlive");

    checkCuda(cudaMalloc(&m_mesh.d_eV0, maxEdges * sizeof(int)), "d_eV0");
    checkCuda(cudaMalloc(&m_mesh.d_eV1, maxEdges * sizeof(int)), "d_eV1");
    checkCuda(cudaMalloc(&m_mesh.d_eT0, maxEdges * sizeof(int)), "d_eT0");
    checkCuda(cudaMalloc(&m_mesh.d_eT1, maxEdges * sizeof(int)), "d_eT1");
    checkCuda(cudaMalloc(&m_mesh.d_eError, maxEdges * sizeof(float)), "d_eError");
    checkCuda(cudaMalloc(&m_mesh.d_eSplitPos, maxEdges * sizeof(float3)), "d_eSplitPos");
    checkCuda(cudaMalloc(&m_mesh.d_eFlags, maxEdges * sizeof(uint8_t)), "d_eFlags");

    checkCuda(cudaMalloc(&m_mesh.d_triVote, maxTris * sizeof(int)), "d_triVote");
    checkCuda(cudaMalloc(&m_mesh.d_vertVote, maxVerts * sizeof(int)), "d_vertVote");
    checkCuda(cudaMalloc(&m_mesh.d_edgeConfirm, maxEdges * sizeof(unsigned int)), "d_edgeConfirm");
    checkCuda(cudaMalloc(&m_mesh.d_edgeScan, maxEdges * sizeof(unsigned int)), "d_edgeScan");
    checkCuda(cudaMalloc(&m_mesh.d_flipGain, maxEdges * sizeof(float)), "d_flipGain");

    checkCuda(cudaMalloc(&m_mesh.d_vQefA, maxVerts * 6 * sizeof(float)), "d_vQefA");
    checkCuda(cudaMalloc(&m_mesh.d_vQefB, maxVerts * 3 * sizeof(float)), "d_vQefB");
    checkCuda(cudaMalloc(&m_mesh.d_vRelaxSum, maxVerts * 3 * sizeof(float)), "d_vRelaxSum");
    checkCuda(cudaMalloc(&m_mesh.d_vWeightSum, maxVerts * sizeof(float)), "d_vWeightSum");
    checkCuda(cudaMalloc(&m_mesh.d_vRelaxCount, maxVerts * sizeof(float)), "d_vRelaxCount");
    checkCuda(cudaMalloc(&m_mesh.d_vMinNormalDot, maxVerts * sizeof(float)), "d_vMinNormalDot");
    checkCuda(cudaMalloc(&m_mesh.d_vMaxEdgeLen, maxVerts * sizeof(float)), "d_vMaxEdgeLen");

    checkCuda(cudaMalloc(&m_mesh.d_edgeHashKeys, (size_t)hashCap * sizeof(uint64_t)), "d_edgeHashKeys");

    checkCuda(cudaMalloc(&m_mesh.d_halfEdgeKeysIn,  (size_t)maxHalfEdges * sizeof(uint64_t)), "heKeysIn");
    checkCuda(cudaMalloc(&m_mesh.d_halfEdgeKeysOut, (size_t)maxHalfEdges * sizeof(uint64_t)), "heKeysOut");
    checkCuda(cudaMalloc(&m_mesh.d_halfEdgeValsIn,  (size_t)maxHalfEdges * sizeof(uint32_t)), "heValsIn");
    checkCuda(cudaMalloc(&m_mesh.d_halfEdgeValsOut, (size_t)maxHalfEdges * sizeof(uint32_t)), "heValsOut");
    checkCuda(cudaMalloc(&m_mesh.d_heIsHead,  (size_t)maxHalfEdges * sizeof(unsigned int)), "heIsHead");
    checkCuda(cudaMalloc(&m_mesh.d_heEdgeIds, (size_t)maxHalfEdges * sizeof(unsigned int)), "heEdgeIds");

    checkCuda(cudaMalloc(&m_mesh.d_cubTemp, m_mesh.cubTempBytes), "d_cubTemp");
}

void AdaptiveSDFEngine::FreeCoarseGrid() {
    auto f = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
    f(m_grid.d_activeBlocks); f(m_grid.d_activeBlockCount); f(m_grid.d_blockToActiveId);
    f(m_grid.d_cornerMasks); f(m_grid.d_cellEdgeCompMask); f(m_grid.d_cellCounts); f(m_grid.d_cellVertexOffsets);
    f(m_grid.d_quadCounts); f(m_grid.d_quadOffsets);
    m_currentGridRes = 0;
}

void AdaptiveSDFEngine::ConfigureCoarseGrid(int gridRes) {
    gridRes = std::max(6, std::min(192, gridRes));
    if (m_currentGridRes == gridRes && m_grid.d_activeBlocks != nullptr) return;

    FreeCoarseGrid();
    m_currentGridRes = gridRes;

    float3 size = m_boundsMax - m_boundsMin;
    float maxDim = std::max({size.x, size.y, size.z});
    m_grid.cellSize = maxDim / (float)gridRes;
    m_grid.origin = m_boundsMin;
    m_grid.width  = (unsigned int)ceilf(size.x / m_grid.cellSize) + 1;
    m_grid.height = (unsigned int)ceilf(size.y / m_grid.cellSize) + 1;
    m_grid.depth  = (unsigned int)ceilf(size.z / m_grid.cellSize) + 1;

    m_grid.blocksDim = make_int3(
        (m_grid.width  + SDF_BLOCK_SIZE - 1) / SDF_BLOCK_SIZE,
        (m_grid.height + SDF_BLOCK_SIZE - 1) / SDF_BLOCK_SIZE,
        (m_grid.depth  + SDF_BLOCK_SIZE - 1) / SDF_BLOCK_SIZE
    );
    m_grid.maxBlocks = m_grid.blocksDim.x * m_grid.blocksDim.y * m_grid.blocksDim.z;
    m_grid.maxActiveBlocks = std::min(m_grid.maxBlocks, 16384);
    int packedCells = m_grid.maxActiveBlocks * SDF_BLOCK_SIZE_CUBED;

    // Ensure CUB temp storage covers packedCells too
    size_t reqBytes = 0;
    cudaQueryCubTempBytes(packedCells, m_mesh.maxTris * 3, &reqBytes);
    if (reqBytes > m_mesh.cubTempBytes) {
        if (m_mesh.d_cubTemp) cudaFree(m_mesh.d_cubTemp);
        m_mesh.cubTempBytes = reqBytes;
        checkCuda(cudaMalloc(&m_mesh.d_cubTemp, m_mesh.cubTempBytes), "d_cubTemp grow");
    }

    checkCuda(cudaMalloc(&m_grid.d_activeBlocks, m_grid.maxActiveBlocks * sizeof(int)), "d_activeBlocks");
    checkCuda(cudaMalloc(&m_grid.d_activeBlockCount, sizeof(int)), "d_activeBlockCount");
    checkCuda(cudaMalloc(&m_grid.d_blockToActiveId, m_grid.maxBlocks * sizeof(int)), "d_blockToActiveId");
    checkCuda(cudaMalloc(&m_grid.d_cornerMasks, packedCells * sizeof(unsigned char)), "d_cornerMasks");
    checkCuda(cudaMalloc(&m_grid.d_cellEdgeCompMask, packedCells * sizeof(uint32_t)), "d_cellEdgeCompMask");
    checkCuda(cudaMalloc(&m_grid.d_cellCounts, packedCells * sizeof(unsigned int)), "d_cellCounts");
    checkCuda(cudaMalloc(&m_grid.d_cellVertexOffsets, packedCells * sizeof(unsigned int)), "d_cellVertexOffsets");
    checkCuda(cudaMalloc(&m_grid.d_quadCounts, packedCells * sizeof(unsigned int)), "d_quadCounts");
    checkCuda(cudaMalloc(&m_grid.d_quadOffsets, packedCells * sizeof(unsigned int)), "d_quadOffsets");
}

void AdaptiveSDFEngine::SetScene(const std::vector<SDFPrimitive>& prims, float3 boundsMin, float3 boundsMax) {
    m_primitives = prims;
    m_boundsMin = boundsMin;
    m_boundsMax = boundsMax;

    sortAndBuildBVH(m_primitives, m_bvhNodes, m_numBVHPrims);
    packPrimitivesUBO(m_primitives, m_gpuPrimsUBO);

    size_t pBytes = std::max(m_primitives.size() * sizeof(SDFPrimitive), (size_t)256);
    if (!d_primitives || m_primAllocBytes < pBytes) {
        if (d_primitives) cudaFree(d_primitives);
        m_primAllocBytes = pBytes * 2;
        checkCuda(cudaMalloc(&d_primitives, m_primAllocBytes), "d_primitives");
    }
    if (!m_primitives.empty()) {
        checkCuda(cudaMemcpy(d_primitives, m_primitives.data(), m_primitives.size() * sizeof(SDFPrimitive), cudaMemcpyHostToDevice), "cpy prims");
    }

    size_t bBytes = std::max(m_bvhNodes.size() * sizeof(BVHNode), (size_t)256);
    if (!d_bvhNodes || m_bvhAllocBytes < bBytes) {
        if (d_bvhNodes) cudaFree(d_bvhNodes);
        m_bvhAllocBytes = bBytes * 2;
        checkCuda(cudaMalloc(&d_bvhNodes, m_bvhAllocBytes), "d_bvhNodes");
    }
    if (!m_bvhNodes.empty()) {
        checkCuda(cudaMemcpy(d_bvhNodes, m_bvhNodes.data(), m_bvhNodes.size() * sizeof(BVHNode), cudaMemcpyHostToDevice), "cpy bvh");
    }
}

void AdaptiveSDFEngine::Rebuild(float time, const RefinementParams& params, const RenderBuffersGPU& outBufs, bool computeMetrics) {
    ConfigureCoarseGrid(params.coarseGridRes);
    m_timings = KernelTimings();
    m_metrics = MeshQualityMetrics();

    SDFSceneGPU scene{};
    scene.d_primitives = d_primitives;
    scene.numPrimitives = (unsigned int)m_primitives.size();
    scene.numBVHPrimitives = m_numBVHPrims;
    scene.d_bvhNodes = d_bvhNodes;
    scene.numBVHNodes = (unsigned int)m_bvhNodes.size();
    scene.time = time;

    int activeBlocks = 0;
    if (params.baseMode == CoarseBaseMode::FlexiCubes) {
        launchFlexiCubesIntoMesh(m_grid, m_mesh, scene, params, activeBlocks, m_timings);
    } else {
        // Stage 1: Scout + Coarse Indexed Dual Mesh + Edge Table
        launchStage1ScoutAndExtract(
            m_grid, m_mesh, scene, params,
            activeBlocks, m_mesh.numVerts, m_mesh.numTris, m_mesh.numEdges,
            m_timings.scoutMs, m_timings.coarseExtractMs, m_timings.buildEdgesMs
        );

        // Stage 2 + 3: Parallel Adaptive Refinement + Ohtake Flips + Dual-Primal QEF Snap + Optional Collapse
        launchStage2And3Refine(m_mesh, scene, params, m_timings);

        // Stage 3.5 (Optional): Scale-Invariant Flexi-Adam Vertex Polish
        if (params.useFlexiAdamPolish && params.polishSteps > 0) {
            launchAdaptiveFlexiPolish(m_mesh, scene, params, m_timings.polishMs);
        }
    }

    // Stage 4: Export into OpenGL VBOs
    launchStage4Export(m_mesh, scene, outBufs, params, m_renderVertCount, m_timings.exportMs);

    // Stage 5: Dense Error & Integrity Metrics
    if (computeMetrics) {
        bool verifyTopo = (params.baseMode != CoarseBaseMode::FlexiCubes) && !params.useFlatCollapse;
        launchStage5Metrics(m_mesh, scene, verifyTopo, m_metrics, m_timings.metricsMs);
    }
    m_metrics.activeBlocks = activeBlocks;

    m_timings.totalMs = m_timings.scoutMs + m_timings.coarseExtractMs + m_timings.buildEdgesMs
                      + m_timings.evalEdgesMs + m_timings.splitMs + m_timings.flipMs
                      + m_timings.ohtakeSnapMs + m_timings.collapseMs + m_timings.polishMs
                      + m_timings.exportMs;
}

std::vector<BenchmarkEntry> AdaptiveSDFEngine::RunABBenchmark(float time, const RefinementParams& baseParams, const RenderBuffersGPU& outBufs) {
    // Untimed warmup pass so CUDA context/JIT overhead doesn't skew the first row's timing
    Rebuild(time, baseParams, outBufs, false);

    std::vector<BenchmarkEntry> results;

    auto runCase = [&](const std::string& label, RefinementParams p) {
        Rebuild(time, p, outBufs, true);
        BenchmarkEntry e;
        e.label = label;
        e.coarseRes = p.coarseGridRes;
        e.numTris = m_metrics.numTris;
        e.maxErr = m_metrics.maxSdfError;
        e.rmsErr = m_metrics.rmsSdfError;
        e.minAngle = m_metrics.minAngleDeg;
        e.slivers = m_metrics.sliverCount;
        e.totalMs = m_timings.totalMs;
        e.integrityErrors = m_metrics.integrityErrors;
        results.push_back(e);
    };

    // 1. Coarse Base Surface Net only (0 rounds)
    {
        RefinementParams p = baseParams;
        p.baseMode = CoarseBaseMode::SurfaceNets;
        p.maxRounds = 0;
        p.useFlatCollapse = false;
        p.useFlexiAdamPolish = false;
        runCase("Base SurfaceNet (0 rounds)", p);
    }
    // 2. Pure Edge Split Only (no Ohtake flips/QEF, no FlexiDiag)
    {
        RefinementParams p = baseParams;
        p.baseMode = CoarseBaseMode::SurfaceNets;
        p.useFlexiDiag = false;
        p.useOhtakeFlips = false;
        p.useOhtakeQEF = false;
        p.useFlatCollapse = false;
        p.useFlexiAdamPolish = false;
        runCase("Pure Edge Splits Only", p);
    }
    // 3. Full Hybrid (SurfaceNet Base, no Adam polish)
    {
        RefinementParams p = baseParams;
        p.baseMode = CoarseBaseMode::SurfaceNets;
        p.useFlexiDiag = true;
        p.useOhtakeFlips = true;
        p.useOhtakeQEF = true;
        p.useFlexiAdamPolish = false;
        runCase("Hybrid (SurfaceNet, no polish)", p);
    }
    // 4. Full Hybrid + 20 Flexi-Adam Polish
    {
        RefinementParams p = baseParams;
        p.baseMode = CoarseBaseMode::SurfaceNets;
        p.useFlexiDiag = true;
        p.useOhtakeFlips = true;
        p.useOhtakeQEF = true;
        p.useFlexiAdamPolish = true;
        p.polishSteps = 20;
        runCase("Hybrid + 20 Flexi-GN Polish", p);
    }
    // 5. FlexiCubes Forward (2x Grid, 0 opt steps)
    {
        RefinementParams p = baseParams;
        p.baseMode = CoarseBaseMode::FlexiCubes;
        p.coarseGridRes = std::min(128, baseParams.coarseGridRes * 2);
        p.flexiOptSteps = 0;
        p.useFlexiDiag = true;
        runCase("FlexiCubes Forward (2x Grid)", p);
    }
    // 6. FlexiCubes Optimized (2x Grid, 200 Adam steps)
    {
        RefinementParams p = baseParams;
        p.baseMode = CoarseBaseMode::FlexiCubes;
        p.coarseGridRes = std::min(128, baseParams.coarseGridRes * 2);
        p.flexiOptSteps = 200;
        p.useFlexiDiag = true;
        runCase("FlexiCubes Opt 200 (2x Grid)", p);
    }
    // 7. Uniform Fine Dual Contouring (no refinement, 4x higher grid res)
    {
        RefinementParams p = baseParams;
        p.baseMode = CoarseBaseMode::DualContouringQEF;
        p.coarseGridRes = std::min(128, baseParams.coarseGridRes * 4);
        p.maxRounds = 0;
        p.useFlatCollapse = false;
        runCase("Uniform Fine DC (4x Grid)", p);
    }

    // Restore user's active params
    Rebuild(time, baseParams, outBufs, true);
    return results;
}

bool AdaptiveSDFEngine::ExportOBJ(const std::string& filename) const {
    if (m_mesh.numVerts <= 0 || m_mesh.numTris <= 0) return false;
    std::vector<float3> hVerts(m_mesh.numVerts);
    std::vector<int3> hTris(m_mesh.numTris);
    std::vector<uint8_t> hAlive(m_mesh.numTris);

    cudaMemcpy(hVerts.data(), m_mesh.d_vPos, m_mesh.numVerts * sizeof(float3), cudaMemcpyDeviceToHost);
    cudaMemcpy(hTris.data(),  m_mesh.d_tVerts, m_mesh.numTris * sizeof(int3), cudaMemcpyDeviceToHost);
    cudaMemcpy(hAlive.data(), m_mesh.d_tAlive, m_mesh.numTris * sizeof(uint8_t), cudaMemcpyDeviceToHost);

    std::ofstream out(filename);
    if (!out) return false;
    out << "# Exported by SDFRefine (CUDA Adaptive SDF Extraction)\n";
    for (int i = 0; i < m_mesh.numVerts; ++i) {
        out << "v " << hVerts[i].x << " " << hVerts[i].y << " " << hVerts[i].z << "\n";
    }
    for (int t = 0; t < m_mesh.numTris; ++t) {
        if (!hAlive[t]) continue;
        out << "f " << (hTris[t].x + 1) << " " << (hTris[t].y + 1) << " " << (hTris[t].z + 1) << "\n";
    }
    return true;
}

#pragma once

#include "AdaptiveMesh.cuh"
#include "../sdf/BVHBuilder.h"
#include <vector>
#include <string>

struct BenchmarkEntry {
    std::string label;
    int   coarseRes = 0;
    int   numTris = 0;
    float maxErr = 0.0f;
    float rmsErr = 0.0f;
    float minAngle = 0.0f;
    int   slivers = 0;
    float totalMs = 0.0f;
    int   integrityErrors = 0;
};

class AdaptiveSDFEngine {
public:
    AdaptiveSDFEngine();
    ~AdaptiveSDFEngine();

    void AllocateMeshBuffers(int maxVerts, int maxTris);
    void SetScene(const std::vector<SDFPrimitive>& prims, float3 boundsMin, float3 boundsMax);

    // Run full extraction + refinement + export into CUDA-GL interop buffers
    void Rebuild(float time, const RefinementParams& params, const RenderBuffersGPU& outBufs, bool computeMetrics = true);

    // Run automated A/B benchmark (Adaptive SurfaceNet vs Adaptive DC vs Uniform High-Res DC)
    std::vector<BenchmarkEntry> RunABBenchmark(float time, const RefinementParams& baseParams, const RenderBuffersGPU& outBufs);

    // Export current GPU mesh to Wavefront OBJ
    bool ExportOBJ(const std::string& filename) const;

    unsigned int GetRenderVertexCount() const { return m_renderVertCount; }
    const KernelTimings& GetTimings() const { return m_timings; }
    const MeshQualityMetrics& GetMetrics() const { return m_metrics; }

    // For OpenGL BVH + Primitives UBO upload
    const std::vector<BVHNode>& GetBVHNodes() const { return m_bvhNodes; }
    const std::vector<GPUPrimitiveUBO>& GetGPUPrimitives() const { return m_gpuPrimsUBO; }
    unsigned int GetNumBVHPrimitives() const { return m_numBVHPrims; }
    unsigned int GetNumTotalPrimitives() const { return (unsigned int)m_primitives.size(); }

private:
    void ConfigureCoarseGrid(int gridRes);
    void FreeCoarseGrid();
    void FreeMeshBuffers();

    float3 m_boundsMin;
    float3 m_boundsMax;

    std::vector<SDFPrimitive>    m_primitives;
    std::vector<BVHNode>         m_bvhNodes;
    std::vector<GPUPrimitiveUBO> m_gpuPrimsUBO;
    unsigned int                 m_numBVHPrims = 0;

    SDFPrimitive* d_primitives = nullptr;
    size_t        m_primAllocBytes = 0;
    BVHNode*      d_bvhNodes = nullptr;
    size_t        m_bvhAllocBytes = 0;

    CoarseGridGPU   m_grid{};
    int             m_currentGridRes = 0;
    AdaptiveMeshGPU m_mesh{};

    unsigned int       m_renderVertCount = 0;
    KernelTimings      m_timings{};
    MeshQualityMetrics m_metrics{};
};

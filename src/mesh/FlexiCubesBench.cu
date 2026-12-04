#include "AdaptiveMesh.cuh"
#include "../sdf/SDFEval.cuh"
#include <cub/cub.cuh>
#include <device_launch_parameters.h>
#include <vector>
#include <string>
#include <iostream>
#include <iomanip>
#include <cmath>

// Reuse exact Stage 1 scouting / manifold multi-vertex cell marking & Stage 5 quality metrics
extern "C" void launchStage5Metrics(
    AdaptiveMeshGPU& mesh, const SDFSceneGPU& scene, bool verifyTopo,
    MeshQualityMetrics& outMetrics, float& outMetricsMs);

// Forward declarations of kernels in CoarseDualMesh.cu (separate TU -> keep our minimal self-contained FlexiCubes kernels here!)
__constant__ int cFCCorners[8][3] = {
    {0, 0, 0}, {1, 0, 0}, {1, 1, 0}, {0, 1, 0},
    {0, 0, 1}, {1, 0, 1}, {1, 1, 1}, {0, 1, 1}
};
__constant__ int cFCEdges[12][2] = {
    {0, 1}, {1, 2}, {2, 3}, {3, 0},
    {4, 5}, {5, 6}, {6, 7}, {7, 4},
    {0, 4}, {1, 5}, {2, 6}, {3, 7}
};
__constant__ int cFCFaceCorners[6][4] = {
    {0, 1, 2, 3}, {4, 5, 6, 7}, {0, 1, 5, 4},
    {3, 2, 6, 7}, {0, 3, 7, 4}, {1, 2, 6, 5}
};
__constant__ int cFCFaceEdges[6][4] = {
    {0, 1, 2, 3}, {4, 5, 6, 7}, {0, 9, 4, 8},
    {2, 10, 6, 11}, {3, 11, 7, 8}, {1, 10, 5, 9}
};

__device__ __forceinline__ int4 fcCoordsFromBlock(int bIdx, int tid, const CoarseGridGPU& g) {
    int bx = bIdx % g.blocksDim.x;
    int tmp = bIdx / g.blocksDim.x;
    int by = tmp % g.blocksDim.y;
    int bz = tmp / g.blocksDim.y;
    int lz = tid / (SDF_BLOCK_SIZE * SDF_BLOCK_SIZE);
    int rem = tid % (SDF_BLOCK_SIZE * SDF_BLOCK_SIZE);
    int ly = rem / SDF_BLOCK_SIZE;
    int lx = rem % SDF_BLOCK_SIZE;
    return make_int4(bx * SDF_BLOCK_SIZE + lx, by * SDF_BLOCK_SIZE + ly, bz * SDF_BLOCK_SIZE + lz, 0);
}
__device__ __forceinline__ bool fcOOB(const CoarseGridGPU& g, int4 xyz) {
    return (xyz.x >= (int)g.width - 1 || xyz.y >= (int)g.height - 1 || xyz.z >= (int)g.depth - 1);
}
__device__ __forceinline__ float3 fcCorner(const CoarseGridGPU& g, int x, int y, int z) {
    return make_float3(g.origin.x + x * g.cellSize, g.origin.y + y * g.cellSize, g.origin.z + z * g.cellSize);
}
__device__ __forceinline__ bool fcLookup(const CoarseGridGPU& g, int cx, int cy, int cz, int& outP) {
    if (cx < 0 || cy < 0 || cz < 0) return false;
    if (cx >= (int)g.width - 1 || cy >= (int)g.height - 1 || cz >= (int)g.depth - 1) return false;
    int bx = cx / SDF_BLOCK_SIZE, by = cy / SDF_BLOCK_SIZE, bz = cz / SDF_BLOCK_SIZE;
    if (bx >= g.blocksDim.x || by >= g.blocksDim.y || bz >= g.blocksDim.z) return false;
    int ab = g.d_blockToActiveId[bx + by * g.blocksDim.x + bz * g.blocksDim.x * g.blocksDim.y];
    if (ab < 0) return false;
    int lx = cx - bx * SDF_BLOCK_SIZE, ly = cy - by * SDF_BLOCK_SIZE, lz = cz - bz * SDF_BLOCK_SIZE;
    outP = ab * SDF_BLOCK_SIZE_CUBED + (lx + ly * SDF_BLOCK_SIZE + lz * SDF_BLOCK_SIZE * SDF_BLOCK_SIZE);
    return true;
}

__global__ void kFCScout(CoarseGridGPU g, SDFSceneGPU scene) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = g.blocksDim.x * g.blocksDim.y * g.blocksDim.z;
    if (idx >= total) return;
    int bx = idx % g.blocksDim.x, tmp = idx / g.blocksDim.x, by = tmp % g.blocksDim.y, bz = tmp / g.blocksDim.y;
    float3 c = make_float3(
        (bx * SDF_BLOCK_SIZE + SDF_BLOCK_SIZE * 0.5f) * g.cellSize + g.origin.x,
        (by * SDF_BLOCK_SIZE + SDF_BLOCK_SIZE * 0.5f) * g.cellSize + g.origin.y,
        (bz * SDF_BLOCK_SIZE + SDF_BLOCK_SIZE * 0.5f) * g.cellSize + g.origin.z
    );
    float r = (SDF_BLOCK_SIZE * 0.5f * 1.73205f * 1.35f + 2.5f) * g.cellSize;
    if (fabsf(evalSDFDist(c, scene)) <= r) {
        int slot = atomicAdd(g.d_activeBlockCount, 1);
        if (slot < g.maxActiveBlocks) g.d_activeBlocks[slot] = idx;
    }
}

__global__ void kFCBlockMap(CoarseGridGPU g, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) g.d_blockToActiveId[g.d_activeBlocks[i]] = i;
}

__device__ inline int fcCellComps(unsigned char mask, const CoarseGridGPU& g, int4 xyz, const SDFSceneGPU& scene, uint32_t& packedOut) {
    int parent[12]; bool act[12];
    for (int e = 0; e < 12; ++e) {
        parent[e] = e;
        act[e] = (((mask >> cFCEdges[e][0]) & 1) != ((mask >> cFCEdges[e][1]) & 1));
    }
    auto findR = [&](int x) { while (parent[x] != x) { parent[x] = parent[parent[x]]; x = parent[x]; } return x; };
    auto unite = [&](int a, int b) { int ra = findR(a), rb = findR(b); if (ra != rb) parent[rb] = ra; };
    for (int f = 0; f < 6; ++f) {
        int fe[4] = {cFCFaceEdges[f][0], cFCFaceEdges[f][1], cFCFaceEdges[f][2], cFCFaceEdges[f][3]};
        int ids[4], cnt = 0;
        for (int i = 0; i < 4; ++i) if (act[fe[i]]) ids[cnt++] = fe[i];
        if (cnt == 2) unite(ids[0], ids[1]);
        else if (cnt == 4) {
            int fc0 = cFCFaceCorners[f][0], fc1 = cFCFaceCorners[f][1], fc2 = cFCFaceCorners[f][2], fc3 = cFCFaceCorners[f][3];
            float3 fc = (fcCorner(g, xyz.x + cFCCorners[fc0][0], xyz.y + cFCCorners[fc0][1], xyz.z + cFCCorners[fc0][2])
                       + fcCorner(g, xyz.x + cFCCorners[fc1][0], xyz.y + cFCCorners[fc1][1], xyz.z + cFCCorners[fc1][2])
                       + fcCorner(g, xyz.x + cFCCorners[fc2][0], xyz.y + cFCCorners[fc2][1], xyz.z + cFCCorners[fc2][2])
                       + fcCorner(g, xyz.x + cFCCorners[fc3][0], xyz.y + cFCCorners[fc3][1], xyz.z + cFCCorners[fc3][2])) * 0.25f;
            bool cOut = (evalSDFDist(fc, scene) > 0.0f);
            bool s0Out = (((mask >> fc0) & 1) != 0);
            if (cOut != s0Out) { unite(fe[3], fe[0]); unite(fe[1], fe[2]); }
            else               { unite(fe[0], fe[1]); unite(fe[2], fe[3]); }
        }
    }
    int rmap[12]; for (int i = 0; i < 12; ++i) rmap[i] = -1;
    int nc = 0; uint32_t pk = 0;
    for (int e = 0; e < 12; ++e) {
        if (!act[e]) continue;
        int r = findR(e);
        if (rmap[r] < 0) { rmap[r] = (nc < 4) ? nc : 3; if (nc < 4) nc++; }
        pk |= ((uint32_t)(rmap[r] & 3) << (e * 2));
    }
    packedOut = pk;
    return nc;
}

__global__ void kFCMarkCells(CoarseGridGPU g, SDFSceneGPU scene, int numActive) {
    int ab = blockIdx.x; if (ab >= numActive) return;
    int tid = threadIdx.x, pIdx = ab * SDF_BLOCK_SIZE_CUBED + tid;
    int4 xyz = fcCoordsFromBlock(g.d_activeBlocks[ab], tid, g);
    if (fcOOB(g, xyz)) { g.d_cornerMasks[pIdx] = 0; g.d_cellEdgeCompMask[pIdx] = 0; g.d_cellCounts[pIdx] = 0; return; }
    unsigned char mask = 0;
    for (int i = 0; i < 8; ++i) {
        float d = evalSDFDist(fcCorner(g, xyz.x + cFCCorners[i][0], xyz.y + cFCCorners[i][1], xyz.z + cFCCorners[i][2]), scene);
        if (d > 0.0f) mask |= (1u << i);
    }
    g.d_cornerMasks[pIdx] = mask;
    if (mask == 0 || mask == 0xFF) { g.d_cellEdgeCompMask[pIdx] = 0; g.d_cellCounts[pIdx] = 0; }
    else {
        uint32_t pk = 0;
        int nc = fcCellComps(mask, g, xyz, scene, pk);
        g.d_cellEdgeCompMask[pIdx] = pk;
        g.d_cellCounts[pIdx] = (unsigned int)nc;
    }
}

// FlexiCubes initial dual vertices: unweighted average of zero crossings per DMC sheet (alpha=1, beta=1, delta=0)
// Also stores anchor u_bar and cell bounds for L_dev regularization & bounded deformation during optimization.
__global__ void kFCInitDualVerts(
    CoarseGridGPU g, SDFSceneGPU scene, int numActive,
    float3* d_vPos, float3* d_vAnchor, float3* d_vCellMin, int maxVerts)
{
    int ab = blockIdx.x; if (ab >= numActive) return;
    int tid = threadIdx.x, pIdx = ab * SDF_BLOCK_SIZE_CUBED + tid;
    unsigned int nc = g.d_cellCounts[pIdx];
    if (nc == 0) return;
    int4 xyz = fcCoordsFromBlock(g.d_activeBlocks[ab], tid, g);
    if (fcOOB(g, xyz)) return;
    unsigned int vBase = g.d_cellVertexOffsets[pIdx];
    if ((int)(vBase + nc - 1) >= maxVerts) return;

    float cv[8]; unsigned char mask = 0;
    for (int i = 0; i < 8; ++i) {
        cv[i] = evalSDFDist(fcCorner(g, xyz.x + cFCCorners[i][0], xyz.y + cFCCorners[i][1], xyz.z + cFCCorners[i][2]), scene);
        if (cv[i] > 0.0f) mask |= (1u << i);
    }
    uint32_t pk = g.d_cellEdgeCompMask[pIdx];
    float3 cellMin = fcCorner(g, xyz.x, xyz.y, xyz.z);

    float3 ePts[12]; bool eCross[12];
    for (int e = 0; e < 12; ++e) {
        int c1 = cFCEdges[e][0], c2 = cFCEdges[e][1];
        eCross[e] = (((mask >> c1) & 1) != ((mask >> c2) & 1));
        if (!eCross[e]) continue;
        float denom = cv[c2] - cv[c1];
        float t = clampf((fabsf(denom) > 1e-12f) ? (-cv[c1] / denom) : 0.5f, 1e-4f, 1.0f - 1e-4f);
        float3 p1 = fcCorner(g, xyz.x + cFCCorners[c1][0], xyz.y + cFCCorners[c1][1], xyz.z + cFCCorners[c1][2]);
        float3 p2 = fcCorner(g, xyz.x + cFCCorners[c2][0], xyz.y + cFCCorners[c2][1], xyz.z + cFCCorners[c2][2]);
        ePts[e] = mix3(p1, p2, t);
    }

    for (unsigned int comp = 0; comp < nc; ++comp) {
        float3 sum = make_float3(0, 0, 0); int m = 0;
        for (int e = 0; e < 12; ++e) {
            if (!eCross[e]) continue;
            if (nc > 1 && (((pk >> (e * 2)) & 3u) != comp)) continue;
            sum = sum + ePts[e]; m++;
        }
        float3 uBar = (m > 0) ? (sum * (1.0f / (float)m)) : (cellMin + make_float3(0.5f, 0.5f, 0.5f) * g.cellSize);
        d_vPos[vBase + comp]     = uBar;
        d_vAnchor[vBase + comp]  = uBar;
        d_vCellMin[vBase + comp] = cellMin;
    }
}

__global__ void kFCCountQuads(CoarseGridGPU g, int numActive) {
    int ab = blockIdx.x; if (ab >= numActive) return;
    int tid = threadIdx.x, pIdx = ab * SDF_BLOCK_SIZE_CUBED + tid;
    int4 xyz = fcCoordsFromBlock(g.d_activeBlocks[ab], tid, g);
    if (fcOOB(g, xyz)) { g.d_quadCounts[pIdx] = 0; return; }
    unsigned char mask = g.d_cornerMasks[pIdx];
    bool s0 = (mask & 1) != 0;
    auto isS = [&](int p) { unsigned char m = g.d_cornerMasks[p]; return m != 0 && m != 0xFF; };
    unsigned int q = 0;
    if ((((mask >> 1) & 1) != (unsigned char)s0) && xyz.y > 0 && xyz.z > 0) {
        int a, b, c, d;
        if (fcLookup(g, xyz.x, xyz.y, xyz.z, a) && fcLookup(g, xyz.x, xyz.y-1, xyz.z, b) &&
            fcLookup(g, xyz.x, xyz.y, xyz.z-1, c) && fcLookup(g, xyz.x, xyz.y-1, xyz.z-1, d) &&
            isS(a) && isS(b) && isS(c) && isS(d)) q++;
    }
    if ((((mask >> 3) & 1) != (unsigned char)s0) && xyz.x > 0 && xyz.z > 0) {
        int a, b, c, d;
        if (fcLookup(g, xyz.x, xyz.y, xyz.z, a) && fcLookup(g, xyz.x-1, xyz.y, xyz.z, b) &&
            fcLookup(g, xyz.x, xyz.y, xyz.z-1, c) && fcLookup(g, xyz.x-1, xyz.y, xyz.z-1, d) &&
            isS(a) && isS(b) && isS(c) && isS(d)) q++;
    }
    if ((((mask >> 4) & 1) != (unsigned char)s0) && xyz.x > 0 && xyz.y > 0) {
        int a, b, c, d;
        if (fcLookup(g, xyz.x, xyz.y, xyz.z, a) && fcLookup(g, xyz.x-1, xyz.y, xyz.z, b) &&
            fcLookup(g, xyz.x, xyz.y-1, xyz.z, c) && fcLookup(g, xyz.x-1, xyz.y-1, xyz.z, d) &&
            isS(a) && isS(b) && isS(c) && isS(d)) q++;
    }
    g.d_quadCounts[pIdx] = q;
}

__global__ void kFCEmitQuads(CoarseGridGPU g, int numActive, int4* d_quads, int maxQuads) {
    int ab = blockIdx.x; if (ab >= numActive) return;
    int tid = threadIdx.x, pIdx = ab * SDF_BLOCK_SIZE_CUBED + tid;
    if (g.d_quadCounts[pIdx] == 0) return;
    int4 xyz = fcCoordsFromBlock(g.d_activeBlocks[ab], tid, g);
    if (fcOOB(g, xyz)) return;
    unsigned char mask = g.d_cornerMasks[pIdx];
    bool s0 = (mask & 1) != 0;
    auto isS = [&](int p) { unsigned char m = g.d_cornerMasks[p]; return m != 0 && m != 0xFF; };
    unsigned int w = g.d_quadOffsets[pIdx];

    auto writeQ = [&](int p0, int e0, int p1, int e1, int p2, int e2, int p3, int e3) {
        if (!isS(p0) || !isS(p1) || !isS(p2) || !isS(p3) || (int)w >= maxQuads) return;
        int i0 = (int)g.d_cellVertexOffsets[p0] + (int)((g.d_cellEdgeCompMask[p0] >> (e0 * 2)) & 3u);
        int i1 = (int)g.d_cellVertexOffsets[p1] + (int)((g.d_cellEdgeCompMask[p1] >> (e1 * 2)) & 3u);
        int i2 = (int)g.d_cellVertexOffsets[p2] + (int)((g.d_cellEdgeCompMask[p2] >> (e2 * 2)) & 3u);
        int i3 = (int)g.d_cellVertexOffsets[p3] + (int)((g.d_cellEdgeCompMask[p3] >> (e3 * 2)) & 3u);
        d_quads[w++] = make_int4(i0, i1, i2, i3);
    };

    if ((((mask >> 1) & 1) != (unsigned char)s0) && xyz.y > 0 && xyz.z > 0) {
        int a, b, c, d;
        if (fcLookup(g, xyz.x, xyz.y, xyz.z, a) && fcLookup(g, xyz.x, xyz.y-1, xyz.z, b) &&
            fcLookup(g, xyz.x, xyz.y, xyz.z-1, c) && fcLookup(g, xyz.x, xyz.y-1, xyz.z-1, d)) {
            if (!s0) writeQ(a, 0, b, 2, d, 6, c, 4); else writeQ(a, 0, c, 4, d, 6, b, 2);
        }
    }
    if ((((mask >> 3) & 1) != (unsigned char)s0) && xyz.x > 0 && xyz.z > 0) {
        int a, b, c, d;
        if (fcLookup(g, xyz.x, xyz.y, xyz.z, a) && fcLookup(g, xyz.x-1, xyz.y, xyz.z, b) &&
            fcLookup(g, xyz.x, xyz.y, xyz.z-1, c) && fcLookup(g, xyz.x-1, xyz.y, xyz.z-1, d)) {
            if (!s0) writeQ(a, 3, c, 7, d, 5, b, 1); else writeQ(a, 3, b, 1, d, 5, c, 7);
        }
    }
    if ((((mask >> 4) & 1) != (unsigned char)s0) && xyz.x > 0 && xyz.y > 0) {
        int a, b, c, d;
        if (fcLookup(g, xyz.x, xyz.y, xyz.z, a) && fcLookup(g, xyz.x-1, xyz.y, xyz.z, b) &&
            fcLookup(g, xyz.x, xyz.y-1, xyz.z, c) && fcLookup(g, xyz.x-1, xyz.y-1, xyz.z, d)) {
            if (!s0) writeQ(a, 8, b, 9, d, 10, c, 11); else writeQ(a, 8, c, 11, d, 10, b, 9);
        }
    }
}

// FlexiCubes gamma quad triangulation: choose diagonal (0-2 vs 1-3) minimizing SDF error
__global__ void kFCTriangulateQuads(
    const int4* d_quads, const float3* d_vPos, SDFSceneGPU scene, int numQuads,
    int3* d_tVerts, uint8_t* d_tAlive, bool optimalGamma)
{
    int q = blockIdx.x * blockDim.x + threadIdx.x;
    if (q >= numQuads) return;
    int4 idx = d_quads[q];
    bool useB = false;
    if (optimalGamma) {
        float3 v0 = d_vPos[idx.x], v1 = d_vPos[idx.y], v2 = d_vPos[idx.z], v3 = d_vPos[idx.w];
        float cA = fabsf(evalSDFDist(mix3(v0, v2, 0.5f), scene))
                 + 0.5f * (fabsf(evalSDFDist((v0 + v1 + v2) * (1.0f / 3.0f), scene))
                         + fabsf(evalSDFDist((v0 + v2 + v3) * (1.0f / 3.0f), scene)));
        float cB = fabsf(evalSDFDist(mix3(v1, v3, 0.5f), scene))
                 + 0.5f * (fabsf(evalSDFDist((v1 + v2 + v3) * (1.0f / 3.0f), scene))
                         + fabsf(evalSDFDist((v1 + v3 + v0) * (1.0f / 3.0f), scene)));
        useB = (cB < cA);
    }
    if (!useB) {
        d_tVerts[q * 2]     = make_int3(idx.x, idx.y, idx.z);
        d_tVerts[q * 2 + 1] = make_int3(idx.x, idx.z, idx.w);
    } else {
        d_tVerts[q * 2]     = make_int3(idx.y, idx.z, idx.w);
        d_tVerts[q * 2 + 1] = make_int3(idx.y, idx.w, idx.x);
    }
    d_tAlive[q * 2]     = 1;
    d_tAlive[q * 2 + 1] = 1;
}

// FlexiCubes gradient accumulation: exact d/dv of sum_{q=1..7} f(p_q)^2 across all triangles
__global__ void kFCZeroGrads(float* d_grad, int numVerts) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < numVerts * 3) d_grad[i] = 0.0f;
}

__global__ void kFCAccumSurfaceGrad(
    const int3* d_tVerts, const float3* d_vPos, SDFSceneGPU scene, int numTris,
    float cellSize, float* d_grad)
{
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= numTris) return;
    int3 tv = d_tVerts[t];
    float3 p0 = d_vPos[tv.x], p1 = d_vPos[tv.y], p2 = d_vPos[tv.z];

    // 7 barycentric sample weights matching ground-truth evaluation
    const float w0[7] = {0.5f, 0.0f, 0.5f, 0.333333f, 0.6f, 0.2f, 0.2f};
    const float w1[7] = {0.5f, 0.5f, 0.0f, 0.333333f, 0.2f, 0.6f, 0.2f};
    const float w2[7] = {0.0f, 0.5f, 0.5f, 0.333333f, 0.2f, 0.2f, 0.6f};

    float3 g0 = make_float3(0,0,0), g1 = make_float3(0,0,0), g2 = make_float3(0,0,0);
    float eps = fmaxf(cellSize * 0.002f, 1e-5f);

    #pragma unroll
    for (int s = 0; s < 7; ++s) {
        float3 pq = p0 * w0[s] + p1 * w1[s] + p2 * w2[s];
        float d = evalSDFDist(pq, scene);
        float3 n = evalSDFGradient(pq, scene, eps);
        float3 df = n * (2.0f * d * (1.0f / 7.0f));
        g0 = g0 + df * w0[s];
        g1 = g1 + df * w1[s];
        g2 = g2 + df * w2[s];
    }

    atomicAdd(&d_grad[tv.x * 3 + 0], g0.x); atomicAdd(&d_grad[tv.x * 3 + 1], g0.y); atomicAdd(&d_grad[tv.x * 3 + 2], g0.z);
    atomicAdd(&d_grad[tv.y * 3 + 0], g1.x); atomicAdd(&d_grad[tv.y * 3 + 1], g1.y); atomicAdd(&d_grad[tv.y * 3 + 2], g1.z);
    atomicAdd(&d_grad[tv.z * 3 + 0], g2.x); atomicAdd(&d_grad[tv.z * 3 + 1], g2.y); atomicAdd(&d_grad[tv.z * 3 + 2], g2.z);
}

// FlexiCubes Adam update + L_dev regularizer (||v - u_bar||^2) + deformed-cell clamp
__global__ void kFCAdamStep(
    float3* d_vPos, const float3* d_vAnchor, const float3* d_vCellMin,
    const float* d_grad, float3* d_adamM, float3* d_adamV,
    int numVerts, float cellSize, float lr, float lambdaDev, int step)
{
    int v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v >= numVerts) return;

    float3 pos = d_vPos[v];
    float3 anc = d_vAnchor[v];
    float3 g = make_float3(d_grad[v * 3 + 0], d_grad[v * 3 + 1], d_grad[v * 3 + 2]);
    // Add L_dev gradient: 2 * lambdaDev * (pos - anchor)
    g = g + (pos - anc) * (2.0f * lambdaDev);

    const float b1 = 0.9f, b2 = 0.999f, eps = 1e-8f;
    float3 m = d_adamM[v] * b1 + g * (1.0f - b1);
    float3 vv = make_float3(
        d_adamV[v].x * b2 + g.x * g.x * (1.0f - b2),
        d_adamV[v].y * b2 + g.y * g.y * (1.0f - b2),
        d_adamV[v].z * b2 + g.z * g.z * (1.0f - b2)
    );
    d_adamM[v] = m;
    d_adamV[v] = vv;

    float bc1 = 1.0f - powf(b1, (float)step);
    float bc2 = 1.0f - powf(b2, (float)step);
    float3 mHat = m * (1.0f / bc1);
    float3 vHat = vv * (1.0f / bc2);

    pos.x -= lr * mHat.x / (sqrtf(vHat.x) + eps);
    pos.y -= lr * mHat.y / (sqrtf(vHat.y) + eps);
    pos.z -= lr * mHat.z / (sqrtf(vHat.z) + eps);

    // FlexiCubes deformed-cell domain bound (allows dual vertex to shift with corner deformation delta)
    float3 cmin = d_vCellMin[v] - make_float3(0.15f, 0.15f, 0.15f) * cellSize;
    float3 cmax = d_vCellMin[v] + make_float3(1.15f, 1.15f, 1.15f) * cellSize;
    d_vPos[v] = clamp3(pos, cmin, cmax);
}

__global__ void kFCFinalizeVertexAttribs(AdaptiveMeshGPU mesh, SDFSceneGPU scene, float cellSize, int numVerts) {
    int v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v >= numVerts) return;
    float3 p = mesh.d_vPos[v];
    float d; float3 col, lp; int pid;
    evalSDF(p, scene, d, col, pid, lp);
    mesh.d_vNormal[v] = evalSDFGradient(p, scene, fmaxf(cellSize * 0.002f, 1e-5f));
    mesh.d_vPrimID[v] = pid;
    mesh.d_vFeature[v] = VERT_SMOOTH;
}

// Persistent scratch so live animated FlexiCubes mode has zero per-frame cudaMalloc overhead
struct FlexiScratch {
    int capVerts = 0;
    int capQuads = 0;
    float3* d_vAnc = nullptr;
    float3* d_vCMin = nullptr;
    int4*   d_quads = nullptr;
    float*  d_grad = nullptr;
    float3* d_m = nullptr;
    float3* d_v = nullptr;

    void ensure(int nv, int nq) {
        if (nv > capVerts) {
            if (d_vAnc) cudaFree(d_vAnc);
            if (d_vCMin) cudaFree(d_vCMin);
            if (d_grad) cudaFree(d_grad);
            if (d_m) cudaFree(d_m);
            if (d_v) cudaFree(d_v);
            capVerts = (nv * 3) / 2 + 4096;
            cudaMalloc(&d_vAnc,  capVerts * sizeof(float3));
            cudaMalloc(&d_vCMin, capVerts * sizeof(float3));
            cudaMalloc(&d_grad,  capVerts * 3 * sizeof(float));
            cudaMalloc(&d_m,     capVerts * sizeof(float3));
            cudaMalloc(&d_v,     capVerts * sizeof(float3));
        }
        if (nq > capQuads) {
            if (d_quads) cudaFree(d_quads);
            capQuads = (nq * 3) / 2 + 4096;
            cudaMalloc(&d_quads, capQuads * sizeof(int4));
        }
    }
};
static FlexiScratch g_flexiScratch;

// Direct interactive FlexiCubes pipeline writing into AdaptiveMeshGPU (feeds Stage 4 RenderExport & Stage 5 Metrics!)
extern "C" void launchFlexiCubesIntoMesh(
    CoarseGridGPU& g, AdaptiveMeshGPU& mesh, const SDFSceneGPU& scene,
    const RefinementParams& params, int& outActiveBlocks, KernelTimings& timings)
{
    cudaEvent_t ev0, ev1, ev2;
    cudaEventCreate(&ev0); cudaEventCreate(&ev1); cudaEventCreate(&ev2);

    cudaMemset(g.d_activeBlockCount, 0, sizeof(int));
    cudaMemset(g.d_blockToActiveId, 0xFF, g.maxBlocks * sizeof(int));

    cudaEventRecord(ev0);
    kFCScout<<<(g.maxBlocks + 255) / 256, 256>>>(g, scene);
    cudaEventRecord(ev1);
    cudaEventSynchronize(ev1);
    cudaEventElapsedTime(&timings.scoutMs, ev0, ev1);

    int active = 0;
    cudaMemcpy(&active, g.d_activeBlockCount, sizeof(int), cudaMemcpyDeviceToHost);
    if (active > g.maxActiveBlocks) active = g.maxActiveBlocks;
    outActiveBlocks = active;

    if (active <= 0) {
        mesh.numVerts = mesh.numTris = mesh.numEdges = 0;
        cudaEventDestroy(ev0); cudaEventDestroy(ev1); cudaEventDestroy(ev2);
        return;
    }

    int totalCells = active * SDF_BLOCK_SIZE_CUBED;
    cudaEventRecord(ev1);
    kFCBlockMap<<<(active + 255) / 256, 256>>>(g, active);
    kFCMarkCells<<<active, SDF_BLOCK_SIZE_CUBED>>>(g, scene, active);
    cub::DeviceScan::ExclusiveSum(mesh.d_cubTemp, mesh.cubTempBytes, g.d_cellCounts, g.d_cellVertexOffsets, totalCells);

    unsigned int lc = 0, lo = 0;
    cudaMemcpy(&lc, g.d_cellCounts + totalCells - 1, sizeof(unsigned int), cudaMemcpyDeviceToHost);
    cudaMemcpy(&lo, g.d_cellVertexOffsets + totalCells - 1, sizeof(unsigned int), cudaMemcpyDeviceToHost);
    int numVerts = (int)(lc + lo);
    if (numVerts > mesh.maxVerts) numVerts = mesh.maxVerts;

    kFCCountQuads<<<active, SDF_BLOCK_SIZE_CUBED>>>(g, active);
    cub::DeviceScan::ExclusiveSum(mesh.d_cubTemp, mesh.cubTempBytes, g.d_quadCounts, g.d_quadOffsets, totalCells);
    unsigned int lq = 0, lqo = 0;
    cudaMemcpy(&lq,  g.d_quadCounts + totalCells - 1, sizeof(unsigned int), cudaMemcpyDeviceToHost);
    cudaMemcpy(&lqo, g.d_quadOffsets + totalCells - 1, sizeof(unsigned int), cudaMemcpyDeviceToHost);
    int numQuads = (int)(lq + lqo);
    if (numQuads * 2 > mesh.maxTris) numQuads = mesh.maxTris / 2;
    int numTris = numQuads * 2;

    if (numVerts <= 0 || numTris <= 0) {
        mesh.numVerts = mesh.numTris = mesh.numEdges = 0;
        cudaEventDestroy(ev0); cudaEventDestroy(ev1); cudaEventDestroy(ev2);
        return;
    }

    g_flexiScratch.ensure(numVerts, numQuads);
    kFCInitDualVerts<<<active, SDF_BLOCK_SIZE_CUBED>>>(
        g, scene, active, mesh.d_vPos, g_flexiScratch.d_vAnc, g_flexiScratch.d_vCMin, numVerts);
    kFCEmitQuads<<<active, SDF_BLOCK_SIZE_CUBED>>>(g, active, g_flexiScratch.d_quads, numQuads);
    kFCTriangulateQuads<<<(numQuads + 255) / 256, 256>>>(
        g_flexiScratch.d_quads, mesh.d_vPos, scene, numQuads, mesh.d_tVerts, mesh.d_tAlive, params.useFlexiDiag);
    cudaEventRecord(ev2);
    cudaEventSynchronize(ev2);
    cudaEventElapsedTime(&timings.coarseExtractMs, ev1, ev2);

    if (params.flexiOptSteps > 0) {
        cudaEventRecord(ev1);
        cudaMemset(g_flexiScratch.d_m, 0, numVerts * sizeof(float3));
        cudaMemset(g_flexiScratch.d_v, 0, numVerts * sizeof(float3));
        float lr = 0.04f * g.cellSize;
        for (int step = 1; step <= params.flexiOptSteps; ++step) {
            kFCZeroGrads<<<(numVerts * 3 + 255) / 256, 256>>>(g_flexiScratch.d_grad, numVerts);
            kFCAccumSurfaceGrad<<<(numTris + 255) / 256, 256>>>(
                mesh.d_tVerts, mesh.d_vPos, scene, numTris, g.cellSize, g_flexiScratch.d_grad);
            kFCAdamStep<<<(numVerts + 255) / 256, 256>>>(
                mesh.d_vPos, g_flexiScratch.d_vAnc, g_flexiScratch.d_vCMin,
                g_flexiScratch.d_grad, g_flexiScratch.d_m, g_flexiScratch.d_v,
                numVerts, g.cellSize, lr, params.flexiLambdaDev, step);
            if (params.useFlexiDiag && (step % 25 == 0 || step == params.flexiOptSteps)) {
                kFCTriangulateQuads<<<(numQuads + 255) / 256, 256>>>(
                    g_flexiScratch.d_quads, mesh.d_vPos, scene, numQuads, mesh.d_tVerts, mesh.d_tAlive, true);
            }
        }
        cudaEventRecord(ev2);
        cudaEventSynchronize(ev2);
        cudaEventElapsedTime(&timings.ohtakeSnapMs, ev1, ev2);
        timings.roundsExecuted = params.flexiOptSteps;
    }

    kFCFinalizeVertexAttribs<<<(numVerts + 255) / 256, 256>>>(mesh, scene, g.cellSize, numVerts);
    mesh.numVerts = numVerts;
    mesh.numTris  = numTris;
    mesh.numEdges = 0;

    cudaEventDestroy(ev0); cudaEventDestroy(ev1); cudaEventDestroy(ev2);
}

// ============================================================================
// Stage 3.5 (Optional): Scale-Invariant Flexi-Adam Vertex Polish on Adaptive Mesh
// ============================================================================

__global__ void kInitAdaptivePolish(const AdaptiveMeshGPU mesh, float3* d_anchor, float* d_minScale, int numVerts) {
    int v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v >= numVerts) return;
    d_anchor[v] = mesh.d_vPos[v];
    d_minScale[v] = 1e6f;
}

__global__ void kAccumMinEdgeScale(const AdaptiveMeshGPU mesh, float* d_minScale, int numTris) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= numTris || !mesh.d_tAlive[t]) return;
    int3 tv = mesh.d_tVerts[t];
    float3 p0 = mesh.d_vPos[tv.x], p1 = mesh.d_vPos[tv.y], p2 = mesh.d_vPos[tv.z];
    float l01 = len3(p1 - p0);
    float l12 = len3(p2 - p1);
    float l20 = len3(p0 - p2);
    float s0 = fmaxf(fminf(l01, l20), 1e-4f);
    float s1 = fmaxf(fminf(l01, l12), 1e-4f);
    float s2 = fmaxf(fminf(l12, l20), 1e-4f);
    atomicMin((int*)&d_minScale[tv.x], __float_as_int(s0));
    atomicMin((int*)&d_minScale[tv.y], __float_as_int(s1));
    atomicMin((int*)&d_minScale[tv.z], __float_as_int(s2));
}

__global__ void kAdaptiveZeroGradAndHess(float* d_grad, float* d_hess, int numVerts) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < numVerts * 3) d_grad[i] = 0.0f;
    if (i < numVerts) d_hess[i] = 0.0f;
}

// Exact 7-point barycentric Gauss-Newton gradient & diagonal Hessian:
// L(v) = sum_T (1/7) sum_q f(p_q)^2  =>  grad_v = sum (2/7) w_q f(p_q) grad_f,  H_vv = sum (2/7) w_q^2
// Because |grad_f| ~= 1 for SDFs, grad_v / H_vv has exact distance units (zero overshoot on converged flat faces!).
__global__ void kAdaptiveAccumGaussNewton(
    const AdaptiveMeshGPU mesh, SDFSceneGPU scene, int numTris, float* d_grad, float* d_hess)
{
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= numTris || !mesh.d_tAlive[t]) return;
    int3 tv = mesh.d_tVerts[t];
    float3 p0 = mesh.d_vPos[tv.x], p1 = mesh.d_vPos[tv.y], p2 = mesh.d_vPos[tv.z];
    float triScale = fmaxf(len3(p1 - p0), fmaxf(len3(p2 - p1), len3(p0 - p2)));
    if (triScale < 1e-7f) return;

    const float w0[7] = {0.5f, 0.0f, 0.5f, 0.333333f, 0.6f, 0.2f, 0.2f};
    const float w1[7] = {0.5f, 0.5f, 0.0f, 0.333333f, 0.2f, 0.6f, 0.2f};
    const float w2[7] = {0.0f, 0.5f, 0.5f, 0.333333f, 0.2f, 0.2f, 0.6f};

    float3 g0 = make_float3(0,0,0), g1 = make_float3(0,0,0), g2 = make_float3(0,0,0);
    float h0 = 0.0f, h1 = 0.0f, h2 = 0.0f;
    float eps = fmaxf(triScale * 0.002f, 1e-5f);

    #pragma unroll
    for (int s = 0; s < 7; ++s) {
        float3 pq = p0 * w0[s] + p1 * w1[s] + p2 * w2[s];
        float d = evalSDFDist(pq, scene);
        float gMag = 1.0f;
        float3 n = evalSDFRawGrad(pq, scene, eps, gMag);
        // Exact Gauss-Newton for arbitrary Lipschitz |grad f| (crucial for displaced/rippled SDFs!)
        gMag = fmaxf(gMag, 0.25f);
        float sw = 2.0f / 7.0f;
        float3 df = n * (sw * d * gMag);
        float hScale = sw * gMag * gMag;
        g0 = g0 + df * w0[s]; h0 += hScale * w0[s] * w0[s];
        g1 = g1 + df * w1[s]; h1 += hScale * w1[s] * w1[s];
        g2 = g2 + df * w2[s]; h2 += hScale * w2[s] * w2[s];
    }

    atomicAdd(&d_grad[tv.x * 3 + 0], g0.x); atomicAdd(&d_grad[tv.x * 3 + 1], g0.y); atomicAdd(&d_grad[tv.x * 3 + 2], g0.z);
    atomicAdd(&d_grad[tv.y * 3 + 0], g1.x); atomicAdd(&d_grad[tv.y * 3 + 1], g1.y); atomicAdd(&d_grad[tv.y * 3 + 2], g1.z);
    atomicAdd(&d_grad[tv.z * 3 + 0], g2.x); atomicAdd(&d_grad[tv.z * 3 + 1], g2.y); atomicAdd(&d_grad[tv.z * 3 + 2], g2.z);
    atomicAdd(&d_hess[tv.x], h0);
    atomicAdd(&d_hess[tv.y], h1);
    atomicAdd(&d_hess[tv.z], h2);
}

__global__ void kAdaptiveGaussNewtonStep(
    float3* d_vPos, const float3* d_anchor, const float* d_minScale,
    const float* d_grad, const float* d_hess,
    int numVerts, float lambdaDev)
{
    int v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v >= numVerts) return;

    float scale = d_minScale[v];
    float H = d_hess[v];
    if (scale > 1e5f || scale < 1e-6f || H < 1e-8f) return;

    float3 pos = d_vPos[v];
    float3 anc = d_anchor[v];
    float3 g = make_float3(d_grad[v * 3 + 0], d_grad[v * 3 + 1], d_grad[v * 3 + 2]);
    // Levenberg-Marquardt damped Gauss-Newton step with gentle L_dev anchor regularization
    float reg = lambdaDev * H;
    g = g + (pos - anc) * reg;
    float3 step = g * (0.65f / (H + reg + 1e-6f));

    // Per-step safety clamp & total anchor clamp to guarantee zero fold-overs
    float sLen = len3(step);
    float maxStep = 0.15f * scale;
    if (sLen > maxStep && sLen > 1e-7f) {
        step = step * (maxStep / sLen);
    }
    pos = pos - step;

    float3 delta = pos - anc;
    float dLen = len3(delta);
    float maxMove = 0.35f * scale;
    if (dLen > maxMove && dLen > 1e-7f) {
        pos = anc + delta * (maxMove / dLen);
    }

    if (isFinite3(pos)) {
        d_vPos[v] = pos;
    }
}

__global__ void kAdaptiveRefreshVerts(AdaptiveMeshGPU mesh, SDFSceneGPU scene, const float* d_minScale, int numVerts) {
    int v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v >= numVerts) return;
    float s = d_minScale[v];
    if (s > 1e5f) return;
    float3 p = mesh.d_vPos[v];
    float d; float3 col, lp; int pid;
    evalSDF(p, scene, d, col, pid, lp);
    mesh.d_vNormal[v] = evalSDFGradient(p, scene, fmaxf(s * 0.002f, 1e-5f));
    mesh.d_vPrimID[v] = pid;
}

extern "C" void launchAdaptiveFlexiPolish(
    AdaptiveMeshGPU& mesh, const SDFSceneGPU& scene, const RefinementParams& params, float& outPolishMs)
{
    if (mesh.numVerts <= 0 || mesh.numTris <= 0 || params.polishSteps <= 0) {
        outPolishMs = 0.0f;
        return;
    }

    cudaEvent_t ev0, ev1;
    cudaEventCreate(&ev0); cudaEventCreate(&ev1);
    cudaEventRecord(ev0);

    g_flexiScratch.ensure(mesh.numVerts, 1);
    // Reuse mesh.d_vMaxEdgeLen as d_minScale and mesh.d_vWeightSum as d_hess (both already allocated to maxVerts!)
    float* d_minScale = mesh.d_vMaxEdgeLen;
    float* d_hess     = mesh.d_vWeightSum;

    kInitAdaptivePolish<<<(mesh.numVerts + 255) / 256, 256>>>(mesh, g_flexiScratch.d_vAnc, d_minScale, mesh.numVerts);
    kAccumMinEdgeScale<<<(mesh.numTris + 255) / 256, 256>>>(mesh, d_minScale, mesh.numTris);

    for (int step = 1; step <= params.polishSteps; ++step) {
        kAdaptiveZeroGradAndHess<<<(mesh.numVerts * 3 + 255) / 256, 256>>>(g_flexiScratch.d_grad, d_hess, mesh.numVerts);
        kAdaptiveAccumGaussNewton<<<(mesh.numTris + 255) / 256, 256>>>(mesh, scene, mesh.numTris, g_flexiScratch.d_grad, d_hess);
        kAdaptiveGaussNewtonStep<<<(mesh.numVerts + 255) / 256, 256>>>(
            mesh.d_vPos, g_flexiScratch.d_vAnc, d_minScale,
            g_flexiScratch.d_grad, d_hess, mesh.numVerts, params.flexiLambdaDev);
    }

    kAdaptiveRefreshVerts<<<(mesh.numVerts + 255) / 256, 256>>>(mesh, scene, d_minScale, mesh.numVerts);

    cudaEventRecord(ev1);
    cudaEventSynchronize(ev1);
    cudaEventElapsedTime(&outPolishMs, ev0, ev1);
    cudaEventDestroy(ev0); cudaEventDestroy(ev1);
}

struct FlexiResult {
    int   gridRes;
    int   optSteps;
    int   numTris;
    float maxErr;
    float rmsErr;
    float minAngle;
    int   slivers;
    float timeMs;
};

extern "C" void runFlexiCubesCase(
    const SDFSceneGPU& scene, float3 boundsMin, float3 boundsMax,
    int gridRes, int optSteps, float lambdaDev, FlexiResult& outRes)
{
    CoarseGridGPU g{};
    float3 size = boundsMax - boundsMin;
    float maxDim = fmaxf(size.x, fmaxf(size.y, size.z));
    g.cellSize = maxDim / (float)gridRes;
    g.origin = boundsMin;
    g.width  = (unsigned int)ceilf(size.x / g.cellSize) + 1;
    g.height = (unsigned int)ceilf(size.y / g.cellSize) + 1;
    g.depth  = (unsigned int)ceilf(size.z / g.cellSize) + 1;
    g.blocksDim = make_int3((g.width + 7) / 8, (g.height + 7) / 8, (g.depth + 7) / 8);
    g.maxBlocks = g.blocksDim.x * g.blocksDim.y * g.blocksDim.z;
    g.maxActiveBlocks = (g.maxBlocks < 16384) ? g.maxBlocks : 16384;
    int packed = g.maxActiveBlocks * SDF_BLOCK_SIZE_CUBED;

    cudaMalloc(&g.d_activeBlocks, g.maxActiveBlocks * sizeof(int));
    cudaMalloc(&g.d_activeBlockCount, sizeof(int));
    cudaMalloc(&g.d_blockToActiveId, g.maxBlocks * sizeof(int));
    cudaMalloc(&g.d_cornerMasks, packed * sizeof(unsigned char));
    cudaMalloc(&g.d_cellEdgeCompMask, packed * sizeof(uint32_t));
    cudaMalloc(&g.d_cellCounts, packed * sizeof(unsigned int));
    cudaMalloc(&g.d_cellVertexOffsets, packed * sizeof(unsigned int));
    cudaMalloc(&g.d_quadCounts, packed * sizeof(unsigned int));
    cudaMalloc(&g.d_quadOffsets, packed * sizeof(unsigned int));

    size_t scanBytes = 0;
    cub::DeviceScan::ExclusiveSum(nullptr, scanBytes, g.d_cellCounts, g.d_cellVertexOffsets, packed);
    void* d_tmp = nullptr;
    cudaMalloc(&d_tmp, scanBytes);

    cudaEvent_t ev0, ev1;
    cudaEventCreate(&ev0); cudaEventCreate(&ev1);
    cudaEventRecord(ev0);

    cudaMemset(g.d_activeBlockCount, 0, sizeof(int));
    cudaMemset(g.d_blockToActiveId, 0xFF, g.maxBlocks * sizeof(int));
    kFCScout<<<(g.maxBlocks + 255) / 256, 256>>>(g, scene);

    int active = 0;
    cudaMemcpy(&active, g.d_activeBlockCount, sizeof(int), cudaMemcpyDeviceToHost);
    if (active > g.maxActiveBlocks) active = g.maxActiveBlocks;

    int totalCells = active * SDF_BLOCK_SIZE_CUBED;
    kFCBlockMap<<<(active + 255) / 256, 256>>>(g, active);
    kFCMarkCells<<<active, SDF_BLOCK_SIZE_CUBED>>>(g, scene, active);
    cub::DeviceScan::ExclusiveSum(d_tmp, scanBytes, g.d_cellCounts, g.d_cellVertexOffsets, totalCells);

    unsigned int lc = 0, lo = 0;
    cudaMemcpy(&lc, g.d_cellCounts + totalCells - 1, sizeof(unsigned int), cudaMemcpyDeviceToHost);
    cudaMemcpy(&lo, g.d_cellVertexOffsets + totalCells - 1, sizeof(unsigned int), cudaMemcpyDeviceToHost);
    int numVerts = (int)(lc + lo);

    kFCCountQuads<<<active, SDF_BLOCK_SIZE_CUBED>>>(g, active);
    cub::DeviceScan::ExclusiveSum(d_tmp, scanBytes, g.d_quadCounts, g.d_quadOffsets, totalCells);
    unsigned int lq = 0, lqo = 0;
    cudaMemcpy(&lq,  g.d_quadCounts + totalCells - 1, sizeof(unsigned int), cudaMemcpyDeviceToHost);
    cudaMemcpy(&lqo, g.d_quadOffsets + totalCells - 1, sizeof(unsigned int), cudaMemcpyDeviceToHost);
    int numQuads = (int)(lq + lqo);
    int numTris = numQuads * 2;

    float3 *d_vPos = nullptr, *d_vAnc = nullptr, *d_vCMin = nullptr;
    int4* d_quads = nullptr;
    int3* d_tVerts = nullptr;
    uint8_t* d_tAlive = nullptr;
    cudaMalloc(&d_vPos, numVerts * sizeof(float3));
    cudaMalloc(&d_vAnc, numVerts * sizeof(float3));
    cudaMalloc(&d_vCMin, numVerts * sizeof(float3));
    cudaMalloc(&d_quads, numQuads * sizeof(int4));
    cudaMalloc(&d_tVerts, numTris * sizeof(int3));
    cudaMalloc(&d_tAlive, numTris * sizeof(uint8_t));

    kFCInitDualVerts<<<active, SDF_BLOCK_SIZE_CUBED>>>(g, scene, active, d_vPos, d_vAnc, d_vCMin, numVerts);
    kFCEmitQuads<<<active, SDF_BLOCK_SIZE_CUBED>>>(g, active, d_quads, numQuads);
    kFCTriangulateQuads<<<(numQuads + 255) / 256, 256>>>(d_quads, d_vPos, scene, numQuads, d_tVerts, d_tAlive, true);

    if (optSteps > 0 && numTris > 0) {
        float* d_grad = nullptr;
        float3 *d_m = nullptr, *d_v = nullptr;
        cudaMalloc(&d_grad, numVerts * 3 * sizeof(float));
        cudaMalloc(&d_m, numVerts * sizeof(float3));
        cudaMalloc(&d_v, numVerts * sizeof(float3));
        cudaMemset(d_m, 0, numVerts * sizeof(float3));
        cudaMemset(d_v, 0, numVerts * sizeof(float3));

        float lr = 0.04f * g.cellSize;
        for (int step = 1; step <= optSteps; ++step) {
            kFCZeroGrads<<<(numVerts * 3 + 255) / 256, 256>>>(d_grad, numVerts);
            kFCAccumSurfaceGrad<<<(numTris + 255) / 256, 256>>>(d_tVerts, d_vPos, scene, numTris, g.cellSize, d_grad);
            kFCAdamStep<<<(numVerts + 255) / 256, 256>>>(
                d_vPos, d_vAnc, d_vCMin, d_grad, d_m, d_v, numVerts, g.cellSize, lr, lambdaDev, step);
            // Re-evaluate optimal FlexiCubes gamma diagonal periodically during optimization
            if (step % 25 == 0 || step == optSteps) {
                kFCTriangulateQuads<<<(numQuads + 255) / 256, 256>>>(d_quads, d_vPos, scene, numQuads, d_tVerts, d_tAlive, true);
            }
        }
        cudaFree(d_grad); cudaFree(d_m); cudaFree(d_v);
    }

    cudaEventRecord(ev1);
    cudaEventSynchronize(ev1);
    float elapsedMs = 0.0f;
    cudaEventElapsedTime(&elapsedMs, ev0, ev1);

    // Evaluate with exact same 7-point barycentric ground-truth metrics kernel as SDFRefine!
    AdaptiveMeshGPU evalMesh{};
    evalMesh.numVerts = numVerts;
    evalMesh.numTris  = numTris;
    evalMesh.d_vPos   = d_vPos;
    evalMesh.d_tVerts = d_tVerts;
    evalMesh.d_tAlive = d_tAlive;

    MeshQualityMetrics m{};
    float mMs = 0.0f;
    launchStage5Metrics(evalMesh, scene, false, m, mMs);

    outRes.gridRes  = gridRes;
    outRes.optSteps = optSteps;
    outRes.numTris  = m.numTris;
    outRes.maxErr   = m.maxSdfError;
    outRes.rmsErr   = m.rmsSdfError;
    outRes.minAngle = m.minAngleDeg;
    outRes.slivers  = m.sliverCount;
    outRes.timeMs   = elapsedMs;

    cudaFree(d_vPos); cudaFree(d_vAnc); cudaFree(d_vCMin);
    cudaFree(d_quads); cudaFree(d_tVerts); cudaFree(d_tAlive);
    cudaFree(d_tmp);
    cudaFree(g.d_activeBlocks); cudaFree(g.d_activeBlockCount); cudaFree(g.d_blockToActiveId);
    cudaFree(g.d_cornerMasks); cudaFree(g.d_cellEdgeCompMask); cudaFree(g.d_cellCounts);
    cudaFree(g.d_cellVertexOffsets); cudaFree(g.d_quadCounts); cudaFree(g.d_quadOffsets);
    cudaEventDestroy(ev0); cudaEventDestroy(ev1);
}

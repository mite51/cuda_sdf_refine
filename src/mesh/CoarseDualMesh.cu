#include "AdaptiveMesh.cuh"
#include "../sdf/SDFEval.cuh"
#include <cub/cub.cuh>
#include <device_launch_parameters.h>
#include <cstdio>

__constant__ int cCubeCorners[8][3] = {
    {0, 0, 0}, {1, 0, 0}, {1, 1, 0}, {0, 1, 0},
    {0, 0, 1}, {1, 0, 1}, {1, 1, 1}, {0, 1, 1}
};

__constant__ int cCubeEdges[12][2] = {
    {0, 1}, {1, 2}, {2, 3}, {3, 0},
    {4, 5}, {5, 6}, {6, 7}, {7, 4},
    {0, 4}, {1, 5}, {2, 6}, {3, 7}
};

// 6 cube faces in cyclic corner order and matching edge IDs (for Manifold Multi-Vertex Cells)
__constant__ int cCubeFaceCorners[6][4] = {
    {0, 1, 2, 3}, // Z=0
    {4, 5, 6, 7}, // Z=1
    {0, 1, 5, 4}, // Y=0
    {3, 2, 6, 7}, // Y=1
    {0, 3, 7, 4}, // X=0
    {1, 2, 6, 5}  // X=1
};

__constant__ int cCubeFaceEdges[6][4] = {
    {0, 1, 2, 3},
    {4, 5, 6, 7},
    {0, 9, 4, 8},
    {2, 10, 6, 11},
    {3, 11, 7, 8},
    {1, 10, 5, 9}
};

__device__ __forceinline__ float3 getCornerPos(const CoarseGridGPU& g, int x, int y, int z) {
    return make_float3(g.origin.x + x * g.cellSize,
                       g.origin.y + y * g.cellSize,
                       g.origin.z + z * g.cellSize);
}

// Partition a cell's sign-changing cube edges into 1..4 manifold surface sheets using
// 6-face Union-Find + exact Asymptotic Decider (evalSDFDist at face center) on saddle faces.
__device__ inline int computeCellEdgeComponents(
    unsigned char mask, const CoarseGridGPU& g, int4 xyz, const SDFSceneGPU& scene,
    uint32_t& outPackedEdgeComp)
{
    int parent[12];
    bool active[12];
    #pragma unroll
    for (int e = 0; e < 12; ++e) {
        parent[e] = e;
        int c1 = cCubeEdges[e][0], c2 = cCubeEdges[e][1];
        active[e] = (((mask >> c1) & 1) != ((mask >> c2) & 1));
    }

    auto findRoot = [&](int x) {
        while (parent[x] != x) {
            parent[x] = parent[parent[x]];
            x = parent[x];
        }
        return x;
    };
    auto unite = [&](int a, int b) {
        int ra = findRoot(a), rb = findRoot(b);
        if (ra != rb) parent[rb] = ra;
    };

    #pragma unroll
    for (int f = 0; f < 6; ++f) {
        int fe[4] = { cCubeFaceEdges[f][0], cCubeFaceEdges[f][1], cCubeFaceEdges[f][2], cCubeFaceEdges[f][3] };
        int actIdx[4];
        int cnt = 0;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (active[fe[i]]) actIdx[cnt++] = fe[i];
        }
        if (cnt == 2) {
            unite(actIdx[0], actIdx[1]);
        } else if (cnt == 4) {
            // Face saddle: disambiguate consistently between both adjacent cells using exact SDF at face center!
            int fc0 = cCubeFaceCorners[f][0], fc1 = cCubeFaceCorners[f][1];
            int fc2 = cCubeFaceCorners[f][2], fc3 = cCubeFaceCorners[f][3];
            float3 p0 = getCornerPos(g, xyz.x + cCubeCorners[fc0][0], xyz.y + cCubeCorners[fc0][1], xyz.z + cCubeCorners[fc0][2]);
            float3 p1 = getCornerPos(g, xyz.x + cCubeCorners[fc1][0], xyz.y + cCubeCorners[fc1][1], xyz.z + cCubeCorners[fc1][2]);
            float3 p2 = getCornerPos(g, xyz.x + cCubeCorners[fc2][0], xyz.y + cCubeCorners[fc2][1], xyz.z + cCubeCorners[fc2][2]);
            float3 p3 = getCornerPos(g, xyz.x + cCubeCorners[fc3][0], xyz.y + cCubeCorners[fc3][1], xyz.z + cCubeCorners[fc3][2]);
            float3 faceCenter = (p0 + p1 + p2 + p3) * 0.25f;
            bool centerOut = (evalSDFDist(faceCenter, scene) > 0.0f);
            bool c0Out = (((mask >> fc0) & 1) != 0);
            if (centerOut != c0Out) {
                // Isolate corners c0 and c2
                unite(fe[3], fe[0]);
                unite(fe[1], fe[2]);
            } else {
                // Isolate corners c1 and c3
                unite(fe[0], fe[1]);
                unite(fe[2], fe[3]);
            }
        }
    }

    int rootMap[12];
    #pragma unroll
    for (int i = 0; i < 12; ++i) rootMap[i] = -1;

    int numComps = 0;
    uint32_t packed = 0;
    #pragma unroll
    for (int e = 0; e < 12; ++e) {
        if (!active[e]) continue;
        int r = findRoot(e);
        if (rootMap[r] < 0) {
            rootMap[r] = (numComps < 4) ? numComps : 3;
            if (numComps < 4) numComps++;
        }
        packed |= ((uint32_t)(rootMap[r] & 3) << (e * 2));
    }

    outPackedEdgeComp = packed;
    return numComps;
}

__device__ __forceinline__ int4 getGlobalCoordsFromBlock(int blockIndex, int tid, const CoarseGridGPU& g) {
    int bx = blockIndex % g.blocksDim.x;
    int tmp = blockIndex / g.blocksDim.x;
    int by = tmp % g.blocksDim.y;
    int bz = tmp / g.blocksDim.y;

    int lz = tid / (SDF_BLOCK_SIZE * SDF_BLOCK_SIZE);
    int rem = tid % (SDF_BLOCK_SIZE * SDF_BLOCK_SIZE);
    int ly = rem / SDF_BLOCK_SIZE;
    int lx = rem % SDF_BLOCK_SIZE;

    return make_int4(bx * SDF_BLOCK_SIZE + lx, by * SDF_BLOCK_SIZE + ly, bz * SDF_BLOCK_SIZE + lz, 0);
}

__device__ __forceinline__ bool cellOutOfBounds(const CoarseGridGPU& g, int4 xyz) {
    return (xyz.x >= (int)g.width - 1 || xyz.y >= (int)g.height - 1 || xyz.z >= (int)g.depth - 1);
}

__device__ __forceinline__ bool lookupPackedCell(const CoarseGridGPU& g, int cx, int cy, int cz, int& outPacketIdx) {
    if (cx < 0 || cy < 0 || cz < 0) return false;
    if (cx >= (int)g.width - 1 || cy >= (int)g.height - 1 || cz >= (int)g.depth - 1) return false;
    int bx = cx / SDF_BLOCK_SIZE;
    int by = cy / SDF_BLOCK_SIZE;
    int bz = cz / SDF_BLOCK_SIZE;
    if (bx >= g.blocksDim.x || by >= g.blocksDim.y || bz >= g.blocksDim.z) return false;

    int blockIdx = bx + by * g.blocksDim.x + bz * g.blocksDim.x * g.blocksDim.y;
    int ab = g.d_blockToActiveId[blockIdx];
    if (ab < 0) return false;

    int lx = cx - bx * SDF_BLOCK_SIZE;
    int ly = cy - by * SDF_BLOCK_SIZE;
    int lz = cz - bz * SDF_BLOCK_SIZE;
    outPacketIdx = ab * SDF_BLOCK_SIZE_CUBED + (lx + ly * SDF_BLOCK_SIZE + lz * SDF_BLOCK_SIZE * SDF_BLOCK_SIZE);
    return true;
}

__device__ __forceinline__ float safeEdgeT(float v0, float v1) {
    float denom = v1 - v0;
    float t = (fabsf(denom) > 1e-12f) ? (-v0 / denom) : 0.5f;
    return clampf(t, 1e-4f, 1.0f - 1e-4f);
}

// 1. BVH-accelerated macro-block scouting (skip empty space)
__global__ void kScoutActiveBlocks(CoarseGridGPU g, SDFSceneGPU scene) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int totalBlocks = g.blocksDim.x * g.blocksDim.y * g.blocksDim.z;
    if (idx >= totalBlocks) return;

    int bx = idx % g.blocksDim.x;
    int tmp = idx / g.blocksDim.x;
    int by = tmp % g.blocksDim.y;
    int bz = tmp / g.blocksDim.y;

    float3 center = make_float3(
        (bx * SDF_BLOCK_SIZE + SDF_BLOCK_SIZE * 0.5f) * g.cellSize + g.origin.x,
        (by * SDF_BLOCK_SIZE + SDF_BLOCK_SIZE * 0.5f) * g.cellSize + g.origin.y,
        (bz * SDF_BLOCK_SIZE + SDF_BLOCK_SIZE * 0.5f) * g.cellSize + g.origin.z
    );

    // Extra margin handles non-exact SDFs (twist/bend/ripple/non-uniform scale) safely
    float r = (SDF_BLOCK_SIZE * 0.5f * 1.73205f * 1.35f + 2.5f) * g.cellSize;
    float d = evalSDFDist(center, scene);
    if (fabsf(d) <= r) {
        int slot = atomicAdd(g.d_activeBlockCount, 1);
        if (slot < g.maxActiveBlocks) {
            g.d_activeBlocks[slot] = idx;
        }
    }
}

__global__ void kBuildBlockToActiveMap(CoarseGridGPU g, int numActiveBlocks) {
    int ab = blockIdx.x * blockDim.x + threadIdx.x;
    if (ab >= numActiveBlocks) return;
    int bIdx = g.d_activeBlocks[ab];
    if (bIdx >= 0 && bIdx < g.maxBlocks) {
        g.d_blockToActiveId[bIdx] = ab;
    }
}

// 2. Mark sign-changing cells in active blocks (and partition into 1..4 manifold sheets if enabled)
__global__ void kMarkSurfaceCells(CoarseGridGPU g, SDFSceneGPU scene, int numActiveBlocks, bool useManifoldCells) {
    int ab = blockIdx.x;
    if (ab >= numActiveBlocks) return;
    int tid = threadIdx.x;
    int packetIdx = ab * SDF_BLOCK_SIZE_CUBED + tid;
    int4 xyz = getGlobalCoordsFromBlock(g.d_activeBlocks[ab], tid, g);

    if (cellOutOfBounds(g, xyz)) {
        g.d_cornerMasks[packetIdx] = 0;
        g.d_cellEdgeCompMask[packetIdx] = 0;
        g.d_cellCounts[packetIdx] = 0;
        return;
    }

    unsigned char mask = 0;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        float3 p = getCornerPos(g, xyz.x + cCubeCorners[i][0], xyz.y + cCubeCorners[i][1], xyz.z + cCubeCorners[i][2]);
        float d = evalSDFDist(p, scene);
        if (d > 0.0f) mask |= (1u << i);
    }

    g.d_cornerMasks[packetIdx] = mask;
    if (mask == 0x00 || mask == 0xFF) {
        g.d_cellEdgeCompMask[packetIdx] = 0;
        g.d_cellCounts[packetIdx] = 0u;
    } else if (!useManifoldCells) {
        g.d_cellEdgeCompMask[packetIdx] = 0;
        g.d_cellCounts[packetIdx] = 1u;
    } else {
        uint32_t packed = 0;
        int numComps = computeCellEdgeComponents(mask, g, xyz, scene, packed);
        g.d_cellEdgeCompMask[packetIdx] = packed;
        g.d_cellCounts[packetIdx] = (unsigned int)numComps;
    }
}

// Regularized QEF solver (ported from CudaSDF)
__device__ inline bool solveCellQEF(const float3* pts, const float3* ns, int m, float alpha, float3 anchor, float3& outX) {
    if (m <= 0) return false;
    float M[9] = {0};
    float rhs[3] = {0, 0, 0};

    for (int i = 0; i < m; ++i) {
        float3 n = normalize3(ns[i]);
        float d = dot3(n, pts[i]);
        M[0] += n.x * n.x; M[1] += n.x * n.y; M[2] += n.x * n.z;
        M[3] += n.y * n.x; M[4] += n.y * n.y; M[5] += n.y * n.z;
        M[6] += n.z * n.x; M[7] += n.z * n.y; M[8] += n.z * n.z;
        rhs[0] += n.x * d; rhs[1] += n.y * d; rhs[2] += n.z * d;
    }

    M[0] += alpha + 1e-6f; M[4] += alpha + 1e-6f; M[8] += alpha + 1e-6f;
    rhs[0] += alpha * anchor.x; rhs[1] += alpha * anchor.y; rhs[2] += alpha * anchor.z;

    float sol[3];
    if (!solve3x3(M, rhs, sol)) return false;
    outX = make_float3(sol[0], sol[1], sol[2]);
    return true;
}

// 3. Solve coarse vertex positions per manifold sheet component (A/B mode: Surface Nets vs Dual Contouring QEF)
__global__ void kSolveCoarseVertices(CoarseGridGPU g, AdaptiveMeshGPU mesh, SDFSceneGPU scene, int numActiveBlocks, int baseMode) {
    int ab = blockIdx.x;
    if (ab >= numActiveBlocks) return;
    int tid = threadIdx.x;
    int packetIdx = ab * SDF_BLOCK_SIZE_CUBED + tid;
    unsigned int numComps = g.d_cellCounts[packetIdx];
    if (numComps == 0) return;

    int4 xyz = getGlobalCoordsFromBlock(g.d_activeBlocks[ab], tid, g);
    if (cellOutOfBounds(g, xyz)) return;

    unsigned int vBase = g.d_cellVertexOffsets[packetIdx];
    if ((int)(vBase + numComps - 1) >= mesh.maxVerts) return;

    float cubeVal[8];
    unsigned char mask = 0;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        float3 p = getCornerPos(g, xyz.x + cCubeCorners[i][0], xyz.y + cCubeCorners[i][1], xyz.z + cCubeCorners[i][2]);
        float d = evalSDFDist(p, scene);
        cubeVal[i] = d;
        if (d > 0.0f) mask |= (1u << i);
    }

    uint32_t edgeCompMask = g.d_cellEdgeCompMask[packetIdx];
    float3 cellMin = getCornerPos(g, xyz.x, xyz.y, xyz.z);
    float3 cellMax = cellMin + make_float3(g.cellSize, g.cellSize, g.cellSize);

    // Precompute edge crossings once for all components in this cell
    float3 edgePts[12], edgeNs[12];
    bool edgeCross[12];
    #pragma unroll
    for (int e = 0; e < 12; ++e) {
        int c1 = cCubeEdges[e][0], c2 = cCubeEdges[e][1];
        edgeCross[e] = (((mask >> c1) & 1) != ((mask >> c2) & 1));
        if (!edgeCross[e]) continue;
        float t = safeEdgeT(cubeVal[c1], cubeVal[c2]);
        float3 p1 = getCornerPos(g, xyz.x + cCubeCorners[c1][0], xyz.y + cCubeCorners[c1][1], xyz.z + cCubeCorners[c1][2]);
        float3 p2 = getCornerPos(g, xyz.x + cCubeCorners[c2][0], xyz.y + cCubeCorners[c2][1], xyz.z + cCubeCorners[c2][2]);
        edgePts[e] = mix3(p1, p2, t);
        if (baseMode == (int)CoarseBaseMode::DualContouringQEF) {
            edgeNs[e] = evalSDFGradient(edgePts[e], scene, g.cellSize * 0.002f);
        }
    }

    // Solve each sheet component independently so close shapes never merge or pinch!
    for (unsigned int comp = 0; comp < numComps; ++comp) {
        float3 pts[12], ns[12];
        int m = 0;
        float3 sumP = make_float3(0, 0, 0);

        #pragma unroll
        for (int e = 0; e < 12; ++e) {
            if (!edgeCross[e]) continue;
            unsigned int ec = (edgeCompMask >> (e * 2)) & 3u;
            if (numComps > 1 && ec != comp) continue;
            pts[m] = edgePts[e];
            ns[m]  = edgeNs[e];
            sumP = sumP + edgePts[e];
            m++;
        }

        float3 centroid = (m > 0) ? (sumP * (1.0f / (float)m)) : (cellMin + make_float3(0.5f, 0.5f, 0.5f) * g.cellSize);
        float3 x = centroid;

        if (baseMode == (int)CoarseBaseMode::SurfaceNets) {
            x = projectPointToSurface(centroid, scene, g.cellSize * 0.45f, 3, g.cellSize * 0.002f);
            x = clamp3(x, cellMin, cellMax);
        } else {
            float3 clusterN[3] = {make_float3(0,0,0), make_float3(0,0,0), make_float3(0,0,0)};
            float3 clusterP[3] = {make_float3(0,0,0), make_float3(0,0,0), make_float3(0,0,0)};
            int clusterC[3] = {0, 0, 0};
            int k = 0;

            for (int i = 0; i < m; ++i) {
                float3 n = normalize3(ns[i]);
                int best = -1;
                float bestDot = -1.0f;
                for (int ci = 0; ci < k; ++ci) {
                    float d = fabsf(dot3(normalize3(clusterN[ci]), n));
                    if (d > bestDot) { bestDot = d; best = ci; }
                }
                if (best >= 0 && bestDot > 0.92f) {
                    clusterN[best] = clusterN[best] + n;
                    clusterP[best] = clusterP[best] + pts[i];
                    clusterC[best]++;
                } else if (k < 3) {
                    clusterN[k] = n; clusterP[k] = pts[i]; clusterC[k] = 1; k++;
                } else {
                    clusterN[best] = clusterN[best] + n;
                    clusterP[best] = clusterP[best] + pts[i];
                    clusterC[best]++;
                }
            }

            bool solved = false;
            if (k >= 2 && clusterC[0] >= 2 && clusterC[1] >= 2) {
                float3 n1 = normalize3(clusterN[0]);
                float3 n2 = normalize3(clusterN[1]);
                float d12 = fabsf(dot3(n1, n2));
                if (k >= 3 && clusterC[2] >= 2) {
                    float3 n3 = normalize3(clusterN[2]);
                    if (d12 < 0.80f && fabsf(dot3(n1, n3)) < 0.80f && fabsf(dot3(n2, n3)) < 0.80f) {
                        float A[9] = {n1.x, n1.y, n1.z, n2.x, n2.y, n2.z, n3.x, n3.y, n3.z};
                        float b[3] = {dot3(n1, clusterP[0] * (1.0f / clusterC[0])),
                                      dot3(n2, clusterP[1] * (1.0f / clusterC[1])),
                                      dot3(n3, clusterP[2] * (1.0f / clusterC[2]))};
                        float sol[3];
                        if (solve3x3(A, b, sol)) { x = make_float3(sol[0], sol[1], sol[2]); solved = true; }
                    }
                }
                if (!solved && d12 < 0.75f) {
                    float3 nEdge = cross3(n1, n2);
                    if (len3(nEdge) > 1e-5f) {
                        nEdge = normalize3(nEdge);
                        float A[9] = {n1.x, n1.y, n1.z, n2.x, n2.y, n2.z, nEdge.x, nEdge.y, nEdge.z};
                        float b[3] = {dot3(n1, clusterP[0] * (1.0f / clusterC[0])),
                                      dot3(n2, clusterP[1] * (1.0f / clusterC[1])),
                                      dot3(nEdge, centroid)};
                        float sol[3];
                        if (solve3x3(A, b, sol)) { x = make_float3(sol[0], sol[1], sol[2]); solved = true; }
                    }
                }
            }
            if (!solved) {
                solveCellQEF(pts, ns, m, 0.05f, centroid, x);
            }
            x = clamp3(x, cellMin, cellMax);
        }

        unsigned int vIdx = vBase + comp;
        float dOut; float3 colOut, lpOut; int pidOut;
        evalSDF(x, scene, dOut, colOut, pidOut, lpOut);

        mesh.d_vPos[vIdx] = x;
        mesh.d_vNormal[vIdx] = evalSDFGradient(x, scene, g.cellSize * 0.002f);
        mesh.d_vPrimID[vIdx] = pidOut;
        mesh.d_vFeature[vIdx] = VERT_SMOOTH;
    }
}

// 4. Count quads per active cell
__global__ void kCountCoarseQuads(CoarseGridGPU g, int numActiveBlocks) {
    int ab = blockIdx.x;
    if (ab >= numActiveBlocks) return;
    int tid = threadIdx.x;
    int packetIdx = ab * SDF_BLOCK_SIZE_CUBED + tid;
    int4 xyz = getGlobalCoordsFromBlock(g.d_activeBlocks[ab], tid, g);

    if (cellOutOfBounds(g, xyz)) {
        g.d_quadCounts[packetIdx] = 0;
        return;
    }

    unsigned char mask = g.d_cornerMasks[packetIdx];
    bool s0 = (mask & 1) != 0;
    auto isSurf = [&](int p) { unsigned char m = g.d_cornerMasks[p]; return (m != 0x00 && m != 0xFF); };
    unsigned int qCount = 0;

    // X edge (0-1)
    if ((((mask >> 1) & 1) != (unsigned char)s0) && xyz.y > 0 && xyz.z > 0) {
        int pA, pB, pC, pD;
        if (lookupPackedCell(g, xyz.x, xyz.y, xyz.z, pA) &&
            lookupPackedCell(g, xyz.x, xyz.y - 1, xyz.z, pB) &&
            lookupPackedCell(g, xyz.x, xyz.y, xyz.z - 1, pC) &&
            lookupPackedCell(g, xyz.x, xyz.y - 1, xyz.z - 1, pD) &&
            isSurf(pA) && isSurf(pB) && isSurf(pC) && isSurf(pD)) {
            qCount++;
        }
    }
    // Y edge (0-3)
    if ((((mask >> 3) & 1) != (unsigned char)s0) && xyz.x > 0 && xyz.z > 0) {
        int pA, pB, pC, pD;
        if (lookupPackedCell(g, xyz.x, xyz.y, xyz.z, pA) &&
            lookupPackedCell(g, xyz.x - 1, xyz.y, xyz.z, pB) &&
            lookupPackedCell(g, xyz.x, xyz.y, xyz.z - 1, pC) &&
            lookupPackedCell(g, xyz.x - 1, xyz.y, xyz.z - 1, pD) &&
            isSurf(pA) && isSurf(pB) && isSurf(pC) && isSurf(pD)) {
            qCount++;
        }
    }
    // Z edge (0-4)
    if ((((mask >> 4) & 1) != (unsigned char)s0) && xyz.x > 0 && xyz.y > 0) {
        int pA, pB, pC, pD;
        if (lookupPackedCell(g, xyz.x, xyz.y, xyz.z, pA) &&
            lookupPackedCell(g, xyz.x - 1, xyz.y, xyz.z, pB) &&
            lookupPackedCell(g, xyz.x, xyz.y - 1, xyz.z, pC) &&
            lookupPackedCell(g, xyz.x - 1, xyz.y - 1, xyz.z, pD) &&
            isSurf(pA) && isSurf(pB) && isSurf(pC) && isSurf(pD)) {
            qCount++;
        }
    }

    g.d_quadCounts[packetIdx] = qCount;
}

// FlexiCubes-inspired diagonal scoring for a CCW quad (v0, v1, v2, v3)
__device__ inline bool pickFlexiDiagonal(
    const float3& v0, const float3& v1, const float3& v2, const float3& v3,
    int p0, int p1, int p2, int p3,
    const float3& n0, const float3& n1, const float3& n2, const float3& n3,
    const SDFSceneGPU& scene, float cellSize)
{
    auto evalDiagCost = [&](const float3& a, const float3& b, const float3& c, const float3& d,
                            int pa, int pc, const float3& na, const float3& nc) -> float
    {
        // Tri 1 = (a, b, c), Tri 2 = (a, c, d), diagonal = (a, c)
        float3 nT1 = cross3(b - a, c - a);
        float3 nT2 = cross3(c - a, d - a);
        float a1 = len3(nT1), a2 = len3(nT2);
        if (a1 < 1e-10f || a2 < 1e-10f) return 1e6f;

        // SDF error along diagonal + 2 triangle centroids
        float e1 = fabsf(evalSDFDist(mix3(a, c, 0.25f), scene));
        float e2 = fabsf(evalSDFDist(mix3(a, c, 0.50f), scene));
        float e3 = fabsf(evalSDFDist(mix3(a, c, 0.75f), scene));
        float ec1 = fabsf(evalSDFDist((a + b + c) * (1.0f / 3.0f), scene));
        float ec2 = fabsf(evalSDFDist((a + c + d) * (1.0f / 3.0f), scene));
        float sdfCost = fmaxf(fmaxf(e1, e2), e3) + 0.5f * (ec1 + ec2);

        // Crease & material seam alignment: reward diagonals connecting matching normals / primIDs
        float alignPenalty = (1.0f - clampf(dot3(na, nc), -1.0f, 1.0f)) * cellSize * 0.08f;
        if (pa != pc) alignPenalty += cellSize * 0.04f;

        // Aspect ratio regularization (prefer shorter diagonal slightly when SDF error ties)
        float diagLen = len3(c - a);
        float shapePenalty = diagLen * 0.015f;

        // Fold-over penalty if triangle normal opposes diagonal vertices' average SDF normal
        float3 nAvg = normalize3(na + nc);
        if (dot3(nT1 * (1.0f / a1), nAvg) < 0.0f || dot3(nT2 * (1.0f / a2), nAvg) < 0.0f) {
            shapePenalty += cellSize * 2.0f;
        }
        return sdfCost + alignPenalty + shapePenalty;
    };

    // Diag A: (0,1,2) + (0,2,3), diagonal 0-2
    float costA = evalDiagCost(v0, v1, v2, v3, p0, p2, n0, n2);
    // Diag B: (1,2,3) + (1,3,0), diagonal 1-3
    float costB = evalDiagCost(v1, v2, v3, v0, p1, p3, n1, n3);
    return (costB < costA); // true => use Diag B (1-3), false => use Diag A (0-2)
}

// 5. Emit indexed triangles from coarse quads with exact topological CCW winding + FlexiCubes diagonal choice
__global__ void kEmitCoarseTriangles(CoarseGridGPU g, AdaptiveMeshGPU mesh, SDFSceneGPU scene, int numActiveBlocks, bool useFlexiDiag) {
    int ab = blockIdx.x;
    if (ab >= numActiveBlocks) return;
    int tid = threadIdx.x;
    int packetIdx = ab * SDF_BLOCK_SIZE_CUBED + tid;
    if (g.d_quadCounts[packetIdx] == 0) return;

    int4 xyz = getGlobalCoordsFromBlock(g.d_activeBlocks[ab], tid, g);
    if (cellOutOfBounds(g, xyz)) return;

    unsigned char mask = g.d_cornerMasks[packetIdx];
    bool s0 = (mask & 1) != 0;
    auto isSurf = [&](int p) { unsigned char m = g.d_cornerMasks[p]; return (m != 0x00 && m != 0xFF); };

    unsigned int triWrite = g.d_quadOffsets[packetIdx] * 2;

    auto emitQuad = [&](int p0, int e0, int p1, int e1, int p2, int e2, int p3, int e3) {
        if (!isSurf(p0) || !isSurf(p1) || !isSurf(p2) || !isSurf(p3)) return;
        int i0 = (int)g.d_cellVertexOffsets[p0] + (int)((g.d_cellEdgeCompMask[p0] >> (e0 * 2)) & 3u);
        int i1 = (int)g.d_cellVertexOffsets[p1] + (int)((g.d_cellEdgeCompMask[p1] >> (e1 * 2)) & 3u);
        int i2 = (int)g.d_cellVertexOffsets[p2] + (int)((g.d_cellEdgeCompMask[p2] >> (e2 * 2)) & 3u);
        int i3 = (int)g.d_cellVertexOffsets[p3] + (int)((g.d_cellEdgeCompMask[p3] >> (e3 * 2)) & 3u);
        if ((int)triWrite + 1 >= mesh.maxTris) return;

        bool useDiagB = false;
        if (useFlexiDiag) {
            useDiagB = pickFlexiDiagonal(
                mesh.d_vPos[i0], mesh.d_vPos[i1], mesh.d_vPos[i2], mesh.d_vPos[i3],
                mesh.d_vPrimID[i0], mesh.d_vPrimID[i1], mesh.d_vPrimID[i2], mesh.d_vPrimID[i3],
                mesh.d_vNormal[i0], mesh.d_vNormal[i1], mesh.d_vNormal[i2], mesh.d_vNormal[i3],
                scene, g.cellSize
            );
        }

        if (!useDiagB) {
            mesh.d_tVerts[triWrite]     = make_int3(i0, i1, i2);
            mesh.d_tVerts[triWrite + 1] = make_int3(i0, i2, i3);
        } else {
            mesh.d_tVerts[triWrite]     = make_int3(i1, i2, i3);
            mesh.d_tVerts[triWrite + 1] = make_int3(i1, i3, i0);
        }
        mesh.d_tEdges[triWrite]     = make_int3(-1, -1, -1);
        mesh.d_tEdges[triWrite + 1] = make_int3(-1, -1, -1);
        mesh.d_tAlive[triWrite]     = 1;
        mesh.d_tAlive[triWrite + 1] = 1;
        triWrite += 2;
    };

    // X edge (0-1): pA->edge 0, pB->edge 2, pC->edge 4, pD->edge 6
    if ((((mask >> 1) & 1) != (unsigned char)s0) && xyz.y > 0 && xyz.z > 0) {
        int pA, pB, pC, pD;
        if (lookupPackedCell(g, xyz.x, xyz.y, xyz.z, pA) &&
            lookupPackedCell(g, xyz.x, xyz.y - 1, xyz.z, pB) &&
            lookupPackedCell(g, xyz.x, xyz.y, xyz.z - 1, pC) &&
            lookupPackedCell(g, xyz.x, xyz.y - 1, xyz.z - 1, pD)) {
            if (!s0) emitQuad(pA, 0, pB, 2, pD, 6, pC, 4);
            else     emitQuad(pA, 0, pC, 4, pD, 6, pB, 2);
        }
    }
    // Y edge (0-3): pA->edge 3, pB->edge 1, pC->edge 7, pD->edge 5
    if ((((mask >> 3) & 1) != (unsigned char)s0) && xyz.x > 0 && xyz.z > 0) {
        int pA, pB, pC, pD;
        if (lookupPackedCell(g, xyz.x, xyz.y, xyz.z, pA) &&
            lookupPackedCell(g, xyz.x - 1, xyz.y, xyz.z, pB) &&
            lookupPackedCell(g, xyz.x, xyz.y, xyz.z - 1, pC) &&
            lookupPackedCell(g, xyz.x - 1, xyz.y, xyz.z - 1, pD)) {
            if (!s0) emitQuad(pA, 3, pC, 7, pD, 5, pB, 1);
            else     emitQuad(pA, 3, pB, 1, pD, 5, pC, 7);
        }
    }
    // Z edge (0-4): pA->edge 8, pB->edge 9, pC->edge 11, pD->edge 10
    if ((((mask >> 4) & 1) != (unsigned char)s0) && xyz.x > 0 && xyz.y > 0) {
        int pA, pB, pC, pD;
        if (lookupPackedCell(g, xyz.x, xyz.y, xyz.z, pA) &&
            lookupPackedCell(g, xyz.x - 1, xyz.y, xyz.z, pB) &&
            lookupPackedCell(g, xyz.x, xyz.y - 1, xyz.z, pC) &&
            lookupPackedCell(g, xyz.x - 1, xyz.y - 1, xyz.z, pD)) {
            if (!s0) emitQuad(pA, 8, pB, 9, pD, 10, pC, 11);
            else     emitQuad(pA, 8, pC, 11, pD, 10, pB, 9);
        }
    }
}

// --- 6. Deterministic GPU Edge Table Builder via Radix Sort ---

__global__ void kEmitHalfEdges(AdaptiveMeshGPU mesh, int numTris) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= numTris) return;
    int3 v = mesh.d_tVerts[t];
    int vs[3] = {v.x, v.y, v.z};

    #pragma unroll
    for (int s = 0; s < 3; ++s) {
        int a = vs[s];
        int b = vs[(s + 1) % 3];
        uint32_t lo = (uint32_t)(a < b ? a : b);
        uint32_t hi = (uint32_t)(a < b ? b : a);
        mesh.d_halfEdgeKeysIn[t * 3 + s] = ((uint64_t)lo << 32) | (uint64_t)hi;
        mesh.d_halfEdgeValsIn[t * 3 + s] = ((uint32_t)t << 2) | (uint32_t)s;
    }
}

__global__ void kMarkUniqueHalfEdges(const uint64_t* keys, unsigned int* isHead, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    isHead[i] = (i == 0 || keys[i] != keys[i - 1]) ? 1u : 0u;
}

__global__ void kBuildUniqueEdges(AdaptiveMeshGPU mesh, int numHalfEdges) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= numHalfEdges) return;
    if (mesh.d_heIsHead[i] == 0) return;

    int eId = (int)mesh.d_heEdgeIds[i];
    if (eId >= mesh.maxEdges) return;

    uint64_t key = mesh.d_halfEdgeKeysOut[i];
    int v0 = (int)(key >> 32);
    int v1 = (int)(key & 0xFFFFFFFFULL);

    // Count run length for this canonical edge (1=boundary, 2=manifold interior, >2=non-manifold)
    int count = 1;
    while (i + count < numHalfEdges && mesh.d_halfEdgeKeysOut[i + count] == key) {
        count++;
    }

    uint32_t val0 = mesh.d_halfEdgeValsOut[i];
    int t0 = (int)(val0 >> 2);
    int s0 = (int)(val0 & 3u);

    int t1 = -1;
    int s1 = -1;
    uint8_t flags = EDGE_ALIVE;

    if (count >= 2) {
        uint32_t val1 = mesh.d_halfEdgeValsOut[i + 1];
        t1 = (int)(val1 >> 2);
        s1 = (int)(val1 & 3u);
    }
    if (count > 2) {
        flags |= EDGE_NON_MANIFOLD;
    }

    mesh.d_eV0[eId] = v0;
    mesh.d_eV1[eId] = v1;
    mesh.d_eT0[eId] = t0;
    mesh.d_eT1[eId] = t1;
    mesh.d_eError[eId] = 0.0f;
    mesh.d_eFlags[eId] = flags;

    // Assign back-pointers into triangles (write to distinct slot components)
    auto setTriEdgeSlot = [&](int tri, int slot, int edgeIdx) {
        int* ptr = (int*)&mesh.d_tEdges[tri];
        ptr[slot] = edgeIdx;
    };
    setTriEdgeSlot(t0, s0, eId);
    if (t1 >= 0) setTriEdgeSlot(t1, s1, eId);

    // If non-manifold, still point extra triangles to eId so they never read -1
    for (int k = 2; k < count; ++k) {
        uint32_t vk = mesh.d_halfEdgeValsOut[i + k];
        setTriEdgeSlot((int)(vk >> 2), (int)(vk & 3u), eId);
    }
}

// --- Host C wrappers ---

extern "C" void cudaQueryCubTempBytes(int maxItems, int maxHalfEdges, size_t* outBytes) {
    size_t scanBytes = 0, sortBytes = 0;
    unsigned int* d_u = nullptr;
    uint64_t* d_k = nullptr;
    uint32_t* d_v = nullptr;
    cub::DeviceScan::ExclusiveSum(nullptr, scanBytes, d_u, d_u, maxItems);
    cub::DeviceRadixSort::SortPairs(nullptr, sortBytes, d_k, d_k, d_v, d_v, maxHalfEdges);
    *outBytes = (scanBytes > sortBytes) ? scanBytes : sortBytes;
}

extern "C" void cudaExclusiveScan(unsigned int* d_in, unsigned int* d_out, int n, void* d_temp, size_t tempBytes) {
    if (n <= 0) return;
    cub::DeviceScan::ExclusiveSum(d_temp, tempBytes, d_in, d_out, n);
}

extern "C" void launchStage1ScoutAndExtract(
    CoarseGridGPU& g, AdaptiveMeshGPU& mesh, const SDFSceneGPU& scene,
    const RefinementParams& params,
    int& outActiveBlocks, int& outVerts, int& outTris, int& outEdges,
    float& outScoutMs, float& outExtractMs, float& outBuildEdgesMs)
{
    cudaEvent_t ev0, ev1, ev2, ev3;
    cudaEventCreate(&ev0); cudaEventCreate(&ev1); cudaEventCreate(&ev2); cudaEventCreate(&ev3);

    cudaMemset(g.d_activeBlockCount, 0, sizeof(int));
    cudaMemset(g.d_blockToActiveId, 0xFF, g.maxBlocks * sizeof(int));

    int totalBlocks = g.blocksDim.x * g.blocksDim.y * g.blocksDim.z;
    cudaEventRecord(ev0);
    kScoutActiveBlocks<<<(totalBlocks + 255) / 256, 256>>>(g, scene);
    cudaEventRecord(ev1);
    cudaEventSynchronize(ev1);
    cudaEventElapsedTime(&outScoutMs, ev0, ev1);

    int activeBlocks = 0;
    cudaMemcpy(&activeBlocks, g.d_activeBlockCount, sizeof(int), cudaMemcpyDeviceToHost);
    if (activeBlocks > g.maxActiveBlocks) activeBlocks = g.maxActiveBlocks;
    outActiveBlocks = activeBlocks;

    if (activeBlocks <= 0) {
        outVerts = outTris = outEdges = 0;
        outExtractMs = outBuildEdgesMs = 0.0f;
        cudaEventDestroy(ev0); cudaEventDestroy(ev1); cudaEventDestroy(ev2); cudaEventDestroy(ev3);
        return;
    }

    int totalCells = activeBlocks * SDF_BLOCK_SIZE_CUBED;

    cudaEventRecord(ev1);
    kBuildBlockToActiveMap<<<(activeBlocks + 255) / 256, 256>>>(g, activeBlocks);
    kMarkSurfaceCells<<<activeBlocks, SDF_BLOCK_SIZE_CUBED>>>(g, scene, activeBlocks, params.useManifoldCells);
    cub::DeviceScan::ExclusiveSum(mesh.d_cubTemp, mesh.cubTempBytes, g.d_cellCounts, g.d_cellVertexOffsets, totalCells);

    unsigned int lastCount = 0, lastOff = 0;
    cudaMemcpy(&lastCount, g.d_cellCounts + totalCells - 1, sizeof(unsigned int), cudaMemcpyDeviceToHost);
    cudaMemcpy(&lastOff,   g.d_cellVertexOffsets + totalCells - 1, sizeof(unsigned int), cudaMemcpyDeviceToHost);
    int numVerts = (int)(lastOff + lastCount);
    if (numVerts > mesh.maxVerts) numVerts = mesh.maxVerts;

    kSolveCoarseVertices<<<activeBlocks, SDF_BLOCK_SIZE_CUBED>>>(g, mesh, scene, activeBlocks, (int)params.baseMode);
    kCountCoarseQuads<<<activeBlocks, SDF_BLOCK_SIZE_CUBED>>>(g, activeBlocks);
    cub::DeviceScan::ExclusiveSum(mesh.d_cubTemp, mesh.cubTempBytes, g.d_quadCounts, g.d_quadOffsets, totalCells);

    unsigned int lastQ = 0, lastQOff = 0;
    cudaMemcpy(&lastQ,    g.d_quadCounts + totalCells - 1, sizeof(unsigned int), cudaMemcpyDeviceToHost);
    cudaMemcpy(&lastQOff, g.d_quadOffsets + totalCells - 1, sizeof(unsigned int), cudaMemcpyDeviceToHost);
    int numQuads = (int)(lastQOff + lastQ);
    int numTris = numQuads * 2;
    if (numTris > mesh.maxTris) numTris = mesh.maxTris;

    if (numTris > 0) {
        kEmitCoarseTriangles<<<activeBlocks, SDF_BLOCK_SIZE_CUBED>>>(g, mesh, scene, activeBlocks, params.useFlexiDiag);
    }
    cudaEventRecord(ev2);
    cudaEventSynchronize(ev2);
    cudaEventElapsedTime(&outExtractMs, ev1, ev2);

    int numEdges = 0;
    cudaEventRecord(ev2);
    if (numTris > 0) {
        int numHE = numTris * 3;
        kEmitHalfEdges<<<(numTris + 255) / 256, 256>>>(mesh, numTris);
        cub::DeviceRadixSort::SortPairs(
            mesh.d_cubTemp, mesh.cubTempBytes,
            mesh.d_halfEdgeKeysIn, mesh.d_halfEdgeKeysOut,
            mesh.d_halfEdgeValsIn, mesh.d_halfEdgeValsOut,
            numHE
        );
        kMarkUniqueHalfEdges<<<(numHE + 255) / 256, 256>>>(mesh.d_halfEdgeKeysOut, mesh.d_heIsHead, numHE);
        cub::DeviceScan::ExclusiveSum(mesh.d_cubTemp, mesh.cubTempBytes, mesh.d_heIsHead, mesh.d_heEdgeIds, numHE);

        unsigned int lastH = 0, lastE = 0;
        cudaMemcpy(&lastH, mesh.d_heIsHead + numHE - 1, sizeof(unsigned int), cudaMemcpyDeviceToHost);
        cudaMemcpy(&lastE, mesh.d_heEdgeIds + numHE - 1, sizeof(unsigned int), cudaMemcpyDeviceToHost);
        numEdges = (int)(lastE + lastH);
        if (numEdges > mesh.maxEdges) numEdges = mesh.maxEdges;

        kBuildUniqueEdges<<<(numHE + 255) / 256, 256>>>(mesh, numHE);
    }
    cudaEventRecord(ev3);
    cudaEventSynchronize(ev3);
    cudaEventElapsedTime(&outBuildEdgesMs, ev2, ev3);

    outVerts = numVerts;
    outTris  = numTris;
    outEdges = numEdges;

    cudaEventDestroy(ev0); cudaEventDestroy(ev1); cudaEventDestroy(ev2); cudaEventDestroy(ev3);
}

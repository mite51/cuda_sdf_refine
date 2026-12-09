#include "AdaptiveMesh.cuh"
#include "../sdf/SDFEval.cuh"
#include <cub/cub.cuh>
#include <device_launch_parameters.h>

// Helper: ordered float atomicMax for non-negative floats
__device__ __forceinline__ void atomicMaxNonNegFloat(float* addr, float val) {
    if (val <= 0.0f) return;
    atomicMax((int*)addr, __float_as_int(val));
}

// Helper: canonical 64-bit edge key (lo << 32 | hi)
__device__ __forceinline__ uint64_t makeEdgeKey(int a, int b) {
    uint32_t lo = (uint32_t)(a < b ? a : b);
    uint32_t hi = (uint32_t)(a < b ? b : a);
    return ((uint64_t)lo << 32) | (uint64_t)hi;
}

// Helper: find which local edge slot (0,1,2) in triangle t equals edge e
__device__ __forceinline__ int findEdgeSlot(int3 tEdges, int e) {
    if (tEdges.x == e) return 0;
    if (tEdges.y == e) return 1;
    if (tEdges.z == e) return 2;
    return -1;
}

__device__ __forceinline__ int getComp(int3 v, int i) {
    return (i == 0) ? v.x : ((i == 1) ? v.y : v.z);
}

// Helper: compute minimum angle cosine (smaller cos = larger min angle; returns max cos of the 3 corners, or 1.0 if degenerate)
__device__ __forceinline__ float triMaxCosAngle(const float3& a, const float3& b, const float3& c) {
    float3 ab = b - a, ac = c - a, bc = c - b;
    float lab = len3(ab), lac = len3(ac), lbc = len3(bc);
    if (lab < 1e-8f || lac < 1e-8f || lbc < 1e-8f) return 1.0f;
    float cA = dot3(ab, ac) / (lab * lac);
    float cB = dot3(-ab, bc) / (lab * lbc);
    float cC = dot3(-ac, -bc) / (lac * lbc);
    return fmaxf(cA, fmaxf(cB, cC));
}

// ============================================================================
// Stage 2a: Edge Error Evaluation (K-sample argmax |f| + Material Seam + Crease Projection)
// ============================================================================

__global__ void kEvalEdges(AdaptiveMeshGPU mesh, SDFSceneGPU scene, RefinementParams params, int numEdges) {
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= numEdges) return;

    uint8_t flags = mesh.d_eFlags[e];
    if (!(flags & EDGE_ALIVE) || (flags & EDGE_NON_MANIFOLD)) {
        mesh.d_eError[e] = 0.0f;
        return;
    }

    int v0 = mesh.d_eV0[e];
    int v1 = mesh.d_eV1[e];
    float3 p0 = mesh.d_vPos[v0];
    float3 p1 = mesh.d_vPos[v1];
    float edgeLen = len3(p1 - p0);

    // Clear per-round split flag; preserve alive
    flags &= ~(EDGE_NEEDS_SPLIT | EDGE_IS_CREASE | EDGE_IS_MAT_SEAM);

    if (edgeLen <= params.minEdgeLength) {
        mesh.d_eError[e] = 0.0f;
        mesh.d_eSplitPos[e] = (p0 + p1) * 0.5f;
        mesh.d_eFlags[e] = flags;
        return;
    }

    int K = params.edgeSamples;
    if (K < 1) K = 1;
    if (K > 15) K = 15;

    float maxAbsD = 0.0f;
    float bestT = 0.5f;
    int pid0 = mesh.d_vPrimID[v0];
    int pid1 = mesh.d_vPrimID[v1];
    bool hasSeam = (pid0 != pid1);
    float seamT = 0.5f;

    // Sample K points strictly inside [0.15, 0.85] to avoid creating razor-thin slivers at endpoints
    for (int k = 0; k < K; ++k) {
        float u = (K == 1) ? 0.5f : (0.15f + 0.70f * ((float)k / (float)(K - 1)));
        float3 pk = mix3(p0, p1, u);
        float d; float3 col, lp; int pid;
        evalSDF(pk, scene, d, col, pid, lp);
        float ad = fabsf(d);
        if (ad > maxAbsD) {
            maxAbsD = ad;
            bestT = u;
        }
        if (pid != pid0) hasSeam = true;
    }

    // 2-step local parabolic / golden refinement around bestT to catch narrow peaks
    if (K >= 3 && maxAbsD > params.errorThreshold * 0.35f) {
        float step = 0.35f / (float)(K - 1);
        for (int r = 0; r < 2; ++r) {
            float tL = clampf(bestT - step, 0.15f, 0.85f);
            float tR = clampf(bestT + step, 0.15f, 0.85f);
            float dL = fabsf(evalSDFDist(mix3(p0, p1, tL), scene));
            float dR = fabsf(evalSDFDist(mix3(p0, p1, tR), scene));
            if (dL > maxAbsD) { maxAbsD = dL; bestT = tL; }
            if (dR > maxAbsD) { maxAbsD = dR; bestT = tR; }
            step *= 0.5f;
        }
    }

    // Material seam bisection (CudaSDF synergy: pinpoint CSG primitive boundary along edge!)
    float effectiveError = maxAbsD;
    if (params.useMaterialSeams && hasSeam && pid0 != pid1 && edgeLen > params.minEdgeLength * 2.0f) {
        float lo = 0.0f, hi = 1.0f;
        for (int b = 0; b < 5; ++b) {
            float mid = 0.5f * (lo + hi);
            float d; float3 col, lp; int pid;
            evalSDF(mix3(p0, p1, mid), scene, d, col, pid, lp);
            if (pid == pid0) lo = mid;
            else             hi = mid;
        }
        float rawT = 0.5f * (lo + hi);
        // Only split if the material seam lies genuinely inside the edge (not already sitting on an endpoint!)
        if (rawT >= 0.08f && rawT <= 0.92f) {
            flags |= EDGE_IS_MAT_SEAM;
            seamT = clampf(rawT, 0.12f, 0.88f);
            float seamErr = edgeLen * 0.25f;
            if (seamErr > effectiveError) {
                effectiveError = seamErr;
                bestT = seamT;
            }
        }
    }

    // Crease normal-divergence check (catches sharp ridges where |f| is small at samples)
    float3 n0 = mesh.d_vNormal[v0];
    float3 n1 = mesh.d_vNormal[v1];
    if (dot3(n0, n1) < 0.75f && edgeLen > params.minEdgeLength * 3.0f) {
        flags |= EDGE_IS_CREASE;
        // Estimate chordal error across sharp normal turn
        float creaseErr = (1.0f - clampf(dot3(n0, n1), -1.0f, 1.0f)) * edgeLen * 0.08f;
        if (creaseErr > effectiveError && maxAbsD > params.errorThreshold * 0.25f) {
            effectiveError = creaseErr;
        }
    }

    // Clamp split parameter slightly away from endpoints to protect triangle aspect ratio
    if (!(flags & EDGE_IS_MAT_SEAM)) {
        bestT = clampf(bestT, 0.22f, 0.78f);
    }
    float3 pStart = mix3(p0, p1, bestT);

    // Project target split point onto f=0 with crease-aware fallback
    bool hitCrease = false;
    float3 pProj = projectPointToSurface(pStart, scene, edgeLen * 0.45f, 5, fmaxf(edgeLen * 0.002f, 1e-5f), &hitCrease);
    if (hitCrease) flags |= EDGE_IS_CREASE;

    // Fold-over check against incident triangles' outward orientation
    int t0 = mesh.d_eT0[e];
    int t1 = mesh.d_eT1[e];
    float3 nMid = evalSDFGradient(pProj, scene, fmaxf(edgeLen * 0.002f, 1e-5f));
    bool validProj = isFinite3(pProj);

    auto checkTriOrient = [&](int triIdx) -> bool {
        if (triIdx < 0 || !mesh.d_tAlive[triIdx]) return true;
        int3 tv = mesh.d_tVerts[triIdx];
        int3 te = mesh.d_tEdges[triIdx];
        int s = findEdgeSlot(te, e);
        if (s < 0) return false;
        int u0 = getComp(tv, s);
        int u1 = getComp(tv, (s + 1) % 3);
        int opp = getComp(tv, (s + 2) % 3);
        float3 pu0 = mesh.d_vPos[u0], pu1 = mesh.d_vPos[u1], popp = mesh.d_vPos[opp];
        float3 nA = cross3(pProj - pu0, popp - pu0);
        float3 nB = cross3(pu1 - pProj, popp - pProj);
        float lA = len3(nA), lB = len3(nB);
        if (lA < 1e-11f || lB < 1e-11f) return false;
        if (dot3(nA * (1.0f / lA), nMid) < -0.2f || dot3(nB * (1.0f / lB), nMid) < -0.2f) return false;
        return true;
    };

    if (!validProj || !checkTriOrient(t0) || !checkTriOrient(t1)) {
        // Fallback: gently damped projection, re-snapped closer to f=0 if needed
        float3 pBlend = mix3(pStart, pProj, 0.35f);
        pProj = projectPointToSurface(pBlend, scene, edgeLen * 0.20f, 2, fmaxf(edgeLen * 0.002f, 1e-5f));
        if (!isFinite3(pProj)) pProj = pStart;
    }

    // Encourage Rivara-style longest-edge preference on slivers: slightly weight error by edge length
    // so triangles split their longest offending edge rather than subdividing a tiny short edge further.
    if (effectiveError > params.errorThreshold) {
        flags |= EDGE_NEEDS_SPLIT;
    }

    mesh.d_eError[e] = effectiveError;
    mesh.d_eSplitPos[e] = pProj;
    mesh.d_eFlags[e] = flags;
}

// Check triangle interior centroid error; if > threshold, boost longest edge so face gets split
__global__ void kEvalTriInteriors(AdaptiveMeshGPU mesh, SDFSceneGPU scene, RefinementParams params, int numTris) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= numTris) return;
    if (!mesh.d_tAlive[t]) return;

    int3 tv = mesh.d_tVerts[t];
    int3 te = mesh.d_tEdges[t];
    float3 p0 = mesh.d_vPos[tv.x];
    float3 p1 = mesh.d_vPos[tv.y];
    float3 p2 = mesh.d_vPos[tv.z];

    float3 centroid = (p0 + p1 + p2) * (1.0f / 3.0f);
    float err = fabsf(evalSDFDist(centroid, scene));
    if (err <= params.errorThreshold) return;

    // Pick longest alive manifold edge of this triangle
    float l0 = len3(p1 - p0);
    float l1 = len3(p2 - p1);
    float l2 = len3(p0 - p2);

    int bestE = te.x;
    float bestL = l0;
    if (l1 > bestL) { bestL = l1; bestE = te.y; }
    if (l2 > bestL) { bestL = l2; bestE = te.z; }

    if (bestE >= 0 && bestL > params.minEdgeLength && !(mesh.d_eFlags[bestE] & EDGE_NON_MANIFOLD)) {
        atomicMaxNonNegFloat(&mesh.d_eError[bestE], err);
    }
}

// ============================================================================
// Stage 2b: Lock-Free Independent-Set 2-to-4 Edge Splitting
// ============================================================================

__global__ void kTriVoteSplit(AdaptiveMeshGPU mesh, float errorThreshold, int numTris) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= numTris) return;
    if (!mesh.d_tAlive[t]) { mesh.d_triVote[t] = -1; return; }

    int3 te = mesh.d_tEdges[t];
    int es[3] = {te.x, te.y, te.z};
    int bestE = -1;
    float bestScore = 0.0f;

    #pragma unroll
    for (int i = 0; i < 3; ++i) {
        int e = es[i];
        if (e < 0) continue;
        uint8_t fl = mesh.d_eFlags[e];
        if (!(fl & EDGE_ALIVE) || (fl & EDGE_NON_MANIFOLD)) continue;
        float err = mesh.d_eError[e];
        if (err <= errorThreshold) continue;
        // Rivara-inspired score: favor longer qualifying edges to prevent sliver cascades
        float elen = len3(mesh.d_vPos[mesh.d_eV1[e]] - mesh.d_vPos[mesh.d_eV0[e]]);
        float score = err * sqrtf(fmaxf(elen, 1e-6f));
        if (score > bestScore || (score == bestScore && bestE >= 0 && e > bestE)) {
            bestScore = score;
            bestE = e;
        }
    }
    mesh.d_triVote[t] = bestE;
}

__global__ void kConfirmSplits(AdaptiveMeshGPU mesh, float errorThreshold, int numEdges) {
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= numEdges) return;

    uint8_t fl = mesh.d_eFlags[e];
    if (!(fl & EDGE_ALIVE) || (fl & EDGE_NON_MANIFOLD) || mesh.d_eError[e] <= errorThreshold) {
        mesh.d_edgeConfirm[e] = 0;
        return;
    }

    int t0 = mesh.d_eT0[e];
    int t1 = mesh.d_eT1[e];
    bool ok0 = (t0 >= 0 && mesh.d_triVote[t0] == e);
    bool ok1 = (t1 < 0 || mesh.d_triVote[t1] == e);
    mesh.d_edgeConfirm[e] = (ok0 && ok1) ? 1u : 0u;
}

__global__ void kApplySplits(
    AdaptiveMeshGPU mesh, SDFSceneGPU scene,
    int numEdgesOld, int numVertsOld, int numTrisOld, int allowedSplits)
{
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= numEdgesOld) return;
    if (mesh.d_edgeConfirm[e] == 0) return;

    int k = (int)mesh.d_edgeScan[e];
    if (k >= allowedSplits) return;

    int a = mesh.d_eV0[e];
    int b = mesh.d_eV1[e];
    int t0 = mesh.d_eT0[e];
    int t1 = mesh.d_eT1[e];

    int vNew  = numVertsOld + k;
    int tNew0 = numTrisOld + 2 * k;
    int tNew1 = numTrisOld + 2 * k + 1;
    int e_mb  = numEdgesOld + 3 * k;
    int e_m0  = numEdgesOld + 3 * k + 1;
    int e_m1  = numEdgesOld + 3 * k + 2;

    // 1. Write new vertex
    float3 pNew = mesh.d_eSplitPos[e];
    float dOut; float3 colOut, lpOut; int pidOut;
    evalSDF(pNew, scene, dOut, colOut, pidOut, lpOut);
    mesh.d_vPos[vNew]     = pNew;
    mesh.d_vNormal[vNew]  = evalSDFGradient(pNew, scene, 1e-4f);
    mesh.d_vPrimID[vNew]  = pidOut;
    mesh.d_vFeature[vNew] = (mesh.d_eFlags[e] & EDGE_IS_CREASE) ? VERT_CREASE
                          : ((mesh.d_eFlags[e] & EDGE_IS_MAT_SEAM) ? VERT_MAT_SEAM : VERT_SMOOTH);

    auto replaceOuterTriRef = [&](int outerEdge, int oldTri, int newTri) {
        if (outerEdge < 0) return;
        if (mesh.d_eT0[outerEdge] == oldTri)      mesh.d_eT0[outerEdge] = newTri;
        else if (mesh.d_eT1[outerEdge] == oldTri) mesh.d_eT1[outerEdge] = newTri;
    };

    // 2. Split t0 = (u0, u1, opp0) into t0' = (u0, vNew, opp0) and tNew0 = (vNew, u1, opp0)
    int3 tv0 = mesh.d_tVerts[t0];
    int3 te0 = mesh.d_tEdges[t0];
    int s0 = findEdgeSlot(te0, e);
    int u0   = getComp(tv0, s0);
    int u1   = getComp(tv0, (s0 + 1) % 3);
    int opp0 = getComp(tv0, (s0 + 2) % 3);
    int e_u1_opp0 = getComp(te0, (s0 + 1) % 3);
    int e_opp0_u0 = getComp(te0, (s0 + 2) % 3);

    int e_u0_m = (u0 == a) ? e : e_mb;
    int e_m_u1 = (u0 == a) ? e_mb : e;

    mesh.d_tVerts[t0]    = make_int3(u0, vNew, opp0);
    mesh.d_tEdges[t0]    = make_int3(e_u0_m, e_m0, e_opp0_u0);
    mesh.d_tAlive[t0]    = 1;

    mesh.d_tVerts[tNew0] = make_int3(vNew, u1, opp0);
    mesh.d_tEdges[tNew0] = make_int3(e_m_u1, e_u1_opp0, e_m0);
    mesh.d_tAlive[tNew0] = 1;

    replaceOuterTriRef(e_u1_opp0, t0, tNew0);

    // Interior edge e_m0 = (vNew, opp0)
    mesh.d_eV0[e_m0]    = vNew;
    mesh.d_eV1[e_m0]    = opp0;
    mesh.d_eT0[e_m0]    = t0;
    mesh.d_eT1[e_m0]    = tNew0;
    mesh.d_eError[e_m0] = 0.0f;
    mesh.d_eFlags[e_m0] = EDGE_ALIVE;

    int e_am_t0 = (u0 == a) ? t0 : tNew0;
    int e_mb_t0 = (u0 == a) ? tNew0 : t0;

    // 3. Split t1 if interior edge
    int e_am_t1 = -1;
    int e_mb_t1 = -1;
    if (t1 >= 0 && mesh.d_tAlive[t1]) {
        int3 tv1 = mesh.d_tVerts[t1];
        int3 te1 = mesh.d_tEdges[t1];
        int s1 = findEdgeSlot(te1, e);
        int w0   = getComp(tv1, s1);
        int w1   = getComp(tv1, (s1 + 1) % 3);
        int opp1 = getComp(tv1, (s1 + 2) % 3);
        int e_w1_opp1 = getComp(te1, (s1 + 1) % 3);
        int e_opp1_w0 = getComp(te1, (s1 + 2) % 3);

        int e_w0_m = (w0 == a) ? e : e_mb;
        int e_m_w1 = (w0 == a) ? e_mb : e;

        mesh.d_tVerts[t1]    = make_int3(w0, vNew, opp1);
        mesh.d_tEdges[t1]    = make_int3(e_w0_m, e_m1, e_opp1_w0);
        mesh.d_tAlive[t1]    = 1;

        mesh.d_tVerts[tNew1] = make_int3(vNew, w1, opp1);
        mesh.d_tEdges[tNew1] = make_int3(e_m_w1, e_w1_opp1, e_m1);
        mesh.d_tAlive[tNew1] = 1;

        replaceOuterTriRef(e_w1_opp1, t1, tNew1);

        // Interior edge e_m1 = (vNew, opp1)
        mesh.d_eV0[e_m1]    = vNew;
        mesh.d_eV1[e_m1]    = opp1;
        mesh.d_eT0[e_m1]    = t1;
        mesh.d_eT1[e_m1]    = tNew1;
        mesh.d_eError[e_m1] = 0.0f;
        mesh.d_eFlags[e_m1] = EDGE_ALIVE;

        e_am_t1 = (w0 == a) ? t1 : tNew1;
        e_mb_t1 = (w0 == a) ? tNew1 : t1;
    } else {
        // Boundary edge: unused slots marked dead
        mesh.d_tAlive[tNew1] = 0;
        mesh.d_eFlags[e_m1]  = 0;
        mesh.d_eT0[e_m1] = -1; mesh.d_eT1[e_m1] = -1;
    }

    // 4. Update split edge e = (a, vNew) and create e_mb = (vNew, b)
    mesh.d_eV0[e] = a;
    mesh.d_eV1[e] = vNew;
    mesh.d_eT0[e] = e_am_t0;
    mesh.d_eT1[e] = e_am_t1;
    mesh.d_eError[e] = 0.0f;
    mesh.d_eFlags[e] = EDGE_ALIVE;

    mesh.d_eV0[e_mb] = vNew;
    mesh.d_eV1[e_mb] = b;
    mesh.d_eT0[e_mb] = e_mb_t0;
    mesh.d_eT1[e_mb] = e_mb_t1;
    mesh.d_eError[e_mb] = 0.0f;
    mesh.d_eFlags[e_mb] = EDGE_ALIVE;
}

// ============================================================================
// Stage 2c: Ohtake SDF-Error + Crease-Aligned + Delaunay Parallel Edge Flipping
// ============================================================================

__device__ __forceinline__ uint32_t hashEdgeKey(uint64_t key, uint32_t mask) {
    key ^= key >> 33;
    key *= 0xff51afd7ed558ccdULL;
    key ^= key >> 33;
    key *= 0xc4ceb9fe1a85ec53ULL;
    key ^= key >> 33;
    return (uint32_t)key & mask;
}

__global__ void kBuildEdgeHashTable(AdaptiveMeshGPU mesh, int numEdges) {
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= numEdges) return;
    if (!(mesh.d_eFlags[e] & EDGE_ALIVE)) return;

    uint64_t key = makeEdgeKey(mesh.d_eV0[e], mesh.d_eV1[e]);
    uint32_t mask = (uint32_t)(mesh.edgeHashCapacity - 1);
    uint32_t slot = hashEdgeKey(key, mask);

    for (int p = 0; p < 64; ++p) {
        unsigned long long prev = atomicCAS((unsigned long long*)&mesh.d_edgeHashKeys[slot],
                                            0xFFFFFFFFFFFFFFFFULL, (unsigned long long)key);
        if (prev == 0xFFFFFFFFFFFFFFFFULL || prev == key) return;
        slot = (slot + 1) & mask;
    }
}

__device__ __forceinline__ bool edgeExistsInHash(const AdaptiveMeshGPU& mesh, int a, int b) {
    uint64_t key = makeEdgeKey(a, b);
    uint32_t mask = (uint32_t)(mesh.edgeHashCapacity - 1);
    uint32_t slot = hashEdgeKey(key, mask);
    for (int p = 0; p < 64; ++p) {
        uint64_t cur = mesh.d_edgeHashKeys[slot];
        if (cur == key) return true;
        if (cur == 0xFFFFFFFFFFFFFFFFULL) return false;
        slot = (slot + 1) & mask;
    }
    return true; // Conservative fallback
}

__global__ void kEvalFlips(AdaptiveMeshGPU mesh, SDFSceneGPU scene, RefinementParams params, int numEdges) {
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= numEdges) return;
    mesh.d_flipGain[e] = 0.0f;

    uint8_t fl = mesh.d_eFlags[e];
    if (!(fl & EDGE_ALIVE) || (fl & EDGE_NON_MANIFOLD)) return;

    int t0 = mesh.d_eT0[e];
    int t1 = mesh.d_eT1[e];
    if (t0 < 0 || t1 < 0 || !mesh.d_tAlive[t0] || !mesh.d_tAlive[t1]) return;

    int3 tv0 = mesh.d_tVerts[t0], te0 = mesh.d_tEdges[t0];
    int3 tv1 = mesh.d_tVerts[t1], te1 = mesh.d_tEdges[t1];
    int s0 = findEdgeSlot(te0, e);
    int s1 = findEdgeSlot(te1, e);
    if (s0 < 0 || s1 < 0) return;

    int u0 = getComp(tv0, s0);
    int u1 = getComp(tv0, (s0 + 1) % 3);
    int o0 = getComp(tv0, (s0 + 2) % 3);
    int w0 = getComp(tv1, s1);
    int w1 = getComp(tv1, (s1 + 1) % 3);
    int o1 = getComp(tv1, (s1 + 2) % 3);

    // Require properly opposing manifold winding
    if (w0 != u1 || w1 != u0 || o0 == o1) return;

    // Prevent non-manifold duplicate edge (o0, o1)
    if (edgeExistsInHash(mesh, o0, o1)) return;

    float3 pu0 = mesh.d_vPos[u0], pu1 = mesh.d_vPos[u1];
    float3 po0 = mesh.d_vPos[o0], po1 = mesh.d_vPos[o1];

    // Old triangles: t0=(u0, u1, o0), t1=(u1, u0, o1)
    // New triangles: t0'=(o1, o0, u0), t1'=(o0, o1, u1)
    float3 oldN0 = cross3(pu1 - pu0, po0 - pu0);
    float3 oldN1 = cross3(pu0 - pu1, po1 - pu1);
    float3 newN0 = cross3(po0 - po1, pu0 - po1);
    float3 newN1 = cross3(po1 - po0, pu1 - po0);

    float la0 = len3(oldN0), la1 = len3(oldN1);
    float lb0 = len3(newN0), lb1 = len3(newN1);
    if (lb0 < 1e-10f || lb1 < 1e-10f) return;

    float3 nNew0 = newN0 * (1.0f / lb0);
    float3 nNew1 = newN1 * (1.0f / lb1);

    // Guard against quad fold-over using SDF normals at new triangle centroids
    float3 cNew0 = (po1 + po0 + pu0) * (1.0f / 3.0f);
    float3 cNew1 = (po0 + po1 + pu1) * (1.0f / 3.0f);
    float3 nRef0 = evalSDFGradient(cNew0, scene, 1e-4f);
    float3 nRef1 = evalSDFGradient(cNew1, scene, 1e-4f);
    if (dot3(nNew0, nRef0) < 0.25f || dot3(nNew1, nRef1) < 0.25f) return;

    // Guard against creating severe slivers (max cos angle > cos(14 deg) ~ 0.970)
    float oldMaxCos = fmaxf(triMaxCosAngle(pu0, pu1, po0), triMaxCosAngle(pu1, pu0, po1));
    float newMaxCos = fmaxf(triMaxCosAngle(po1, po0, pu0), triMaxCosAngle(po0, po1, pu1));
    if (newMaxCos > 0.975f && newMaxCos >= oldMaxCos) return;

    // 1. SDF error comparison (Ohtake + FlexiCubes geometric fit)
    float oldErr = fabsf(evalSDFDist(mix3(pu0, pu1, 0.5f), scene))
                 + 0.5f * (fabsf(evalSDFDist((pu0 + pu1 + po0) * (1.0f / 3.0f), scene))
                         + fabsf(evalSDFDist((pu1 + pu0 + po1) * (1.0f / 3.0f), scene)));

    float newErr = fabsf(evalSDFDist(mix3(po0, po1, 0.5f), scene))
                 + 0.5f * (fabsf(evalSDFDist(cNew0, scene)) + fabsf(evalSDFDist(cNew1, scene)));

    // 2. Normal-matching energy (Ohtake): sum of (1 - dot(n_tri, n_sdf_at_centroid))
    float3 cOld0 = (pu0 + pu1 + po0) * (1.0f / 3.0f);
    float3 cOld1 = (pu1 + pu0 + po1) * (1.0f / 3.0f);
    float3 nOld0 = (la0 > 1e-10f) ? (oldN0 * (1.0f / la0)) : nRef0;
    float3 nOld1 = (la1 > 1e-10f) ? (oldN1 * (1.0f / la1)) : nRef1;
    float oldNormErr = (1.0f - dot3(nOld0, evalSDFGradient(cOld0, scene, 1e-4f)))
                     + (1.0f - dot3(nOld1, evalSDFGradient(cOld1, scene, 1e-4f)));
    float newNormErr = (1.0f - dot3(nNew0, nRef0)) + (1.0f - dot3(nNew1, nRef1));

    // 3. Material seam alignment bonus: strongly connect adjacent VERT_MAT_SEAM vertices into straight seam edges,
    //    and align diagonals with matching primIDs!
    float matBonus = 0.0f;
    bool uSeamEdge = false;
    if (params.useMaterialSeams) {
        int pu0p = mesh.d_vPrimID[u0], pu1p = mesh.d_vPrimID[u1];
        int po0p = mesh.d_vPrimID[o0], po1p = mesh.d_vPrimID[o1];
        bool uSeamPair = (mesh.d_vFeature[u0] == VERT_MAT_SEAM && mesh.d_vFeature[u1] == VERT_MAT_SEAM);
        bool oSeamPair = (mesh.d_vFeature[o0] == VERT_MAT_SEAM && mesh.d_vFeature[o1] == VERT_MAT_SEAM);
        uSeamEdge = uSeamPair;
        if (oSeamPair && !uSeamPair) matBonus = 0.085f;
        else if (uSeamPair && !oSeamPair) matBonus = -0.085f;
        else if (pu0p != pu1p && po0p == po1p) matBonus = 0.045f;
        else if (pu0p == pu1p && po0p != po1p) matBonus = -0.045f;
    }

    // 4. Delaunay / sliver elimination bonus
    float angleGain = (oldMaxCos - newMaxCos) * 0.025f;

    float scaleLen = fmaxf(len3(pu1 - pu0), 1e-4f);
    float gain = (oldErr - newErr) + (oldNormErr - newNormErr) * scaleLen * 0.12f + matBonus * scaleLen + angleGain * scaleLen;

    // Dedicated sliver-rescue rule: never flip an aligned material-seam edge back into a sawtooth
    bool sameMat = !uSeamEdge && (mesh.d_vPrimID[u0] == mesh.d_vPrimID[u1] && mesh.d_vPrimID[o0] == mesh.d_vPrimID[o1] && mesh.d_vPrimID[u0] == mesh.d_vPrimID[o0]);
    bool isSliverRescue = (oldMaxCos > 0.906f) && (newMaxCos < oldMaxCos - 0.03f)
                       && (newErr <= fmaxf(oldErr + params.errorThreshold * 0.35f, params.errorThreshold * 0.75f))
                       && (newNormErr <= oldNormErr + 0.08f)
                       && sameMat;

    // Require a clear positive margin to prevent flip-flop oscillation
    if (gain > fmaxf(params.errorThreshold * 0.12f, 1e-5f)) {
        mesh.d_flipGain[e] = gain;
    } else if (isSliverRescue) {
        mesh.d_flipGain[e] = (oldMaxCos - newMaxCos) * scaleLen * 0.02f + 1e-5f;
    }
}

__global__ void kTriVoteFlip(AdaptiveMeshGPU mesh, int numTris) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= numTris) return;
    if (!mesh.d_tAlive[t]) { mesh.d_triVote[t] = -1; return; }

    int3 te = mesh.d_tEdges[t];
    int es[3] = {te.x, te.y, te.z};
    int bestE = -1;
    float bestG = 0.0f;
    #pragma unroll
    for (int i = 0; i < 3; ++i) {
        int e = es[i];
        if (e < 0) continue;
        float g = mesh.d_flipGain[e];
        if (g > bestG || (g == bestG && bestE >= 0 && e > bestE)) {
            bestG = g;
            bestE = e;
        }
    }
    mesh.d_triVote[t] = bestE;
}

// Ensure two concurrent flips never touch the same opposite vertices (o0, o1) -> prevents creating duplicate edge (o0,o1) in same pass
__global__ void kVertVoteFlip(AdaptiveMeshGPU mesh, int numEdges) {
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= numEdges) return;
    if (mesh.d_flipGain[e] <= 0.0f) return;

    int t0 = mesh.d_eT0[e], t1 = mesh.d_eT1[e];
    if (t0 < 0 || t1 < 0) return;
    if (mesh.d_triVote[t0] != e || mesh.d_triVote[t1] != e) return;

    int s0 = findEdgeSlot(mesh.d_tEdges[t0], e);
    int s1 = findEdgeSlot(mesh.d_tEdges[t1], e);
    int o0 = getComp(mesh.d_tVerts[t0], (s0 + 2) % 3);
    int o1 = getComp(mesh.d_tVerts[t1], (s1 + 2) % 3);

    atomicMax(&mesh.d_vertVote[o0], e);
    atomicMax(&mesh.d_vertVote[o1], e);
}

__global__ void kApplyFlips(AdaptiveMeshGPU mesh, int numEdges, unsigned int* d_flipCounter) {
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= numEdges) return;
    if (mesh.d_flipGain[e] <= 0.0f) return;

    int t0 = mesh.d_eT0[e], t1 = mesh.d_eT1[e];
    if (t0 < 0 || t1 < 0) return;
    if (mesh.d_triVote[t0] != e || mesh.d_triVote[t1] != e) return;

    int3 tv0 = mesh.d_tVerts[t0], te0 = mesh.d_tEdges[t0];
    int3 tv1 = mesh.d_tVerts[t1], te1 = mesh.d_tEdges[t1];
    int s0 = findEdgeSlot(te0, e);
    int s1 = findEdgeSlot(te1, e);
    if (s0 < 0 || s1 < 0) return;

    int u0 = getComp(tv0, s0);
    int u1 = getComp(tv0, (s0 + 1) % 3);
    int o0 = getComp(tv0, (s0 + 2) % 3);
    int o1 = getComp(tv1, (s1 + 2) % 3);

    if (mesh.d_vertVote[o0] != e || mesh.d_vertVote[o1] != e) return;

    int e_u1_o0 = getComp(te0, (s0 + 1) % 3);
    int e_o0_u0 = getComp(te0, (s0 + 2) % 3);
    int e_w1_o1 = getComp(te1, (s1 + 1) % 3); // (u0, o1)
    int e_o1_w0 = getComp(te1, (s1 + 2) % 3); // (o1, u1)

    // New triangles preserving exact CCW winding:
    // t0' = (o1, o0, u0) with edges (e, e_o0_u0, e_w1_o1)
    // t1' = (o0, o1, u1) with edges (e, e_o1_w0, e_u1_o0)
    mesh.d_tVerts[t0] = make_int3(o1, o0, u0);
    mesh.d_tEdges[t0] = make_int3(e, e_o0_u0, e_w1_o1);

    mesh.d_tVerts[t1] = make_int3(o0, o1, u1);
    mesh.d_tEdges[t1] = make_int3(e, e_o1_w0, e_u1_o0);

    // Update swapped outer edges (race-free: e_w1_o1 moves t1->t0, e_u1_o0 moves t0->t1)
    if (mesh.d_eT0[e_w1_o1] == t1)      mesh.d_eT0[e_w1_o1] = t0;
    else if (mesh.d_eT1[e_w1_o1] == t1) mesh.d_eT1[e_w1_o1] = t0;

    if (mesh.d_eT0[e_u1_o0] == t0)      mesh.d_eT0[e_u1_o0] = t1;
    else if (mesh.d_eT1[e_u1_o0] == t0) mesh.d_eT1[e_u1_o0] = t1;

    mesh.d_eV0[e] = o1;
    mesh.d_eV1[e] = o0;
    atomicAdd(d_flipCounter, 1u);
}

// ============================================================================
// Stage 2d: Ohtake Dual-Primal Centroid-Plane QEF Vertex Snapping & Relaxation
// ============================================================================

__global__ void kZeroVertexAccumulators(AdaptiveMeshGPU mesh, int numVerts) {
    int v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v >= numVerts) return;
    for (int i = 0; i < 6; ++i) mesh.d_vQefA[v * 6 + i] = 0.0f;
    for (int i = 0; i < 3; ++i) {
        mesh.d_vQefB[v * 3 + i] = 0.0f;
        mesh.d_vRelaxSum[v * 3 + i] = 0.0f;
    }
    mesh.d_vWeightSum[v] = 0.0f;
    mesh.d_vRelaxCount[v] = 0.0f;
    mesh.d_vMinNormalDot[v] = 1.0f;
    mesh.d_vMaxEdgeLen[v] = 0.0f;
}

// Dual step: project each triangle's centroid onto f=0, evaluate true SDF normal m_T,
// and scatter area-weighted tangent plane quadric (m_T m_T^T, m_T (m_T · c_T)) to its 3 vertices
__global__ void kAccumulateOhtakeDualPlanes(AdaptiveMeshGPU mesh, SDFSceneGPU scene, int numTris) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= numTris) return;
    if (!mesh.d_tAlive[t]) return;

    int3 tv = mesh.d_tVerts[t];
    float3 p0 = mesh.d_vPos[tv.x];
    float3 p1 = mesh.d_vPos[tv.y];
    float3 p2 = mesh.d_vPos[tv.z];

    float3 e0 = p1 - p0, e1 = p2 - p1, e2 = p0 - p2;
    float l0 = len3(e0), l1 = len3(e1), l2 = len3(e2);
    float maxL = fmaxf(l0, fmaxf(l1, l2));
    float area = 0.5f * len3(cross3(e0, p2 - p0));
    if (area < 1e-12f || maxL < 1e-7f) return;

    // Project dual vertex (triangle centroid) onto f=0
    float3 c = (p0 + p1 + p2) * (1.0f / 3.0f);
    float3 cProj = projectPointToSurface(c, scene, maxL * 0.4f, 3, fmaxf(maxL * 0.002f, 1e-5f));
    float3 mT = evalSDFGradient(cProj, scene, fmaxf(maxL * 0.002f, 1e-5f));
    float dPlane = dot3(mT, cProj);

    // Weight by sqrt(area) so small refined triangles near creases still have strong voice
    float w = sqrtf(area);
    float a00 = w * mT.x * mT.x;
    float a01 = w * mT.x * mT.y;
    float a02 = w * mT.x * mT.z;
    float a11 = w * mT.y * mT.y;
    float a12 = w * mT.y * mT.z;
    float a22 = w * mT.z * mT.z;
    float bx = w * mT.x * dPlane;
    float by = w * mT.y * dPlane;
    float bz = w * mT.z * dPlane;

    int vs[3] = {tv.x, tv.y, tv.z};
    float3 nbrs[3] = {(p1 + p2) * 0.5f, (p0 + p2) * 0.5f, (p0 + p1) * 0.5f};

    #pragma unroll
    for (int i = 0; i < 3; ++i) {
        int v = vs[i];
        atomicAdd(&mesh.d_vQefA[v * 6 + 0], a00);
        atomicAdd(&mesh.d_vQefA[v * 6 + 1], a01);
        atomicAdd(&mesh.d_vQefA[v * 6 + 2], a02);
        atomicAdd(&mesh.d_vQefA[v * 6 + 3], a11);
        atomicAdd(&mesh.d_vQefA[v * 6 + 4], a12);
        atomicAdd(&mesh.d_vQefA[v * 6 + 5], a22);

        atomicAdd(&mesh.d_vQefB[v * 3 + 0], bx);
        atomicAdd(&mesh.d_vQefB[v * 3 + 1], by);
        atomicAdd(&mesh.d_vQefB[v * 3 + 2], bz);

        atomicAdd(&mesh.d_vRelaxSum[v * 3 + 0], nbrs[i].x);
        atomicAdd(&mesh.d_vRelaxSum[v * 3 + 1], nbrs[i].y);
        atomicAdd(&mesh.d_vRelaxSum[v * 3 + 2], nbrs[i].z);
        atomicAdd(&mesh.d_vWeightSum[v], w);
        atomicAdd(&mesh.d_vRelaxCount[v], 1.0f);

        // Track min normal alignment to classify crease vs smooth
        float nd = dot3(mT, mesh.d_vNormal[v]);
        if (nd < 0.85f) {
            // atomicMin on positive floats: clamp to [0, 1]
            float ndPos = fmaxf(nd, 0.0f);
            atomicMin((int*)&mesh.d_vMinNormalDot[v], __float_as_int(ndPos));
        }
        atomicMaxNonNegFloat(&mesh.d_vMaxEdgeLen[v], maxL);
    }
}

__global__ void kSolveOhtakeVertices(AdaptiveMeshGPU mesh, SDFSceneGPU scene, RefinementParams params, int numVerts) {
    int v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v >= numVerts) return;

    float wSum = mesh.d_vWeightSum[v];
    float rCount = mesh.d_vRelaxCount[v];
    if (wSum < 1e-10f || rCount < 1.0f) return;

    float3 pOld = mesh.d_vPos[v];
    float maxL = mesh.d_vMaxEdgeLen[v];
    float minDot = mesh.d_vMinNormalDot[v];
    bool isCrease = (minDot < 0.82f);
    bool isMatSeam = (mesh.d_vFeature[v] == VERT_MAT_SEAM);

    float3 avgNbr = make_float3(
        mesh.d_vRelaxSum[v * 3 + 0] / rCount,
        mesh.d_vRelaxSum[v * 3 + 1] / rCount,
        mesh.d_vRelaxSum[v * 3 + 2] / rCount
    );

    // Anchor point: on smooth sheets blend lightly toward neighbor average (tangential relaxation);
    // on creases/corners/material seams anchor tightly to current pos so relaxation never pulls vertices off seams!
    float3 nOld = mesh.d_vNormal[v];
    float3 lap = avgNbr - pOld;
    float3 tangLap = lap - nOld * dot3(lap, nOld);
    float3 anchor = (isCrease || isMatSeam) ? pOld : (pOld + tangLap * params.relaxStrength);

    // Build regularized 3x3 QEF: (A + alpha * I) x = b + alpha * anchor
    // Regularization alpha scales with wSum so it is scale-invariant across coarse and fine triangles!
    float alpha = wSum * (isCrease ? 0.025f : (isMatSeam ? 0.35f : 0.15f));
    float A[9];
    A[0] = mesh.d_vQefA[v * 6 + 0] + alpha;
    A[1] = mesh.d_vQefA[v * 6 + 1];
    A[2] = mesh.d_vQefA[v * 6 + 2];
    A[3] = A[1];
    A[4] = mesh.d_vQefA[v * 6 + 3] + alpha;
    A[5] = mesh.d_vQefA[v * 6 + 4];
    A[6] = A[2];
    A[7] = A[5];
    A[8] = mesh.d_vQefA[v * 6 + 5] + alpha;

    float b[3] = {
        mesh.d_vQefB[v * 3 + 0] + alpha * anchor.x,
        mesh.d_vQefB[v * 3 + 1] + alpha * anchor.y,
        mesh.d_vQefB[v * 3 + 2] + alpha * anchor.z
    };

    float sol[3];
    float3 pNew = pOld;
    if (solve3x3(A, b, sol)) {
        pNew = make_float3(sol[0], sol[1], sol[2]);
    } else if (!isCrease) {
        pNew = projectPointToSurface(anchor, scene, maxL * 0.25f, 2, fmaxf(maxL * 0.002f, 1e-5f));
    }

    // Clamp displacement safely inside local 1-ring scale to prevent mesh tangling
    float3 delta = pNew - pOld;
    float maxMove = maxL * (isCrease ? 0.30f : 0.25f);
    float dLen = len3(delta);
    if (dLen > maxMove && dLen > 1e-7f) {
        pNew = pOld + delta * (maxMove / dLen);
    }

    // Surface-error guard: true sharp edges & corners still lie on f(x) = 0!
    // If an ill-conditioned QEF solve jumped away from f=0 (e.g. thin walls / near-parallel planes),
    // project it back onto the zero level set and reject any move that worsens SDF error.
    float oldAbsD = fabsf(evalSDFDist(pOld, scene));
    float newAbsD = fabsf(evalSDFDist(pNew, scene));
    if (!isCrease || newAbsD > fmaxf(oldAbsD * 1.1f, params.errorThreshold * 0.4f)) {
        float3 pSnap = projectPointToSurface(pNew, scene, maxL * 0.25f, 3, fmaxf(maxL * 0.002f, 1e-5f));
        float snapAbsD = fabsf(evalSDFDist(pSnap, scene));
        if (snapAbsD < newAbsD) {
            pNew = pSnap;
            newAbsD = snapAbsD;
        }
        // If still worse than pOld by a large margin, keep pOld (projected)
        if (newAbsD > fmaxf(oldAbsD + params.errorThreshold * 0.5f, params.errorThreshold)) {
            pNew = projectPointToSurface(pOld, scene, maxL * 0.15f, 2, fmaxf(maxL * 0.002f, 1e-5f));
        }
    }

    if (isFinite3(pNew)) {
        float dOut; float3 colOut, lpOut; int pidOut;
        evalSDF(pNew, scene, dOut, colOut, pidOut, lpOut);
        mesh.d_vPos[v] = pNew;
        mesh.d_vNormal[v] = evalSDFGradient(pNew, scene, fmaxf(maxL * 0.002f, 1e-5f));
        mesh.d_vPrimID[v] = pidOut;
        if (isCrease) {
            // Check 3rd eigenvalue proxy: very sharp corner vs 2-plane edge
            mesh.d_vFeature[v] = (minDot < 0.35f) ? VERT_CORNER : VERT_CREASE;
        } else if (mesh.d_vFeature[v] != VERT_MAT_SEAM) {
            mesh.d_vFeature[v] = VERT_SMOOTH;
        }
    }
}

// ============================================================================
// Stage 3 (Optional): Flat-Region Independent-Set Edge Collapse
// ============================================================================

__global__ void kMarkFlatCollapseCandidates(AdaptiveMeshGPU mesh, SDFSceneGPU scene, RefinementParams params, int numEdges) {
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= numEdges) return;
    mesh.d_edgeConfirm[e] = 0;

    uint8_t fl = mesh.d_eFlags[e];
    if (!(fl & EDGE_ALIVE) || (fl & EDGE_NON_MANIFOLD)) return;
    if (mesh.d_eT0[e] < 0 || mesh.d_eT1[e] < 0) return; // Never collapse boundary edges

    int v0 = mesh.d_eV0[e], v1 = mesh.d_eV1[e];
    if (mesh.d_vFeature[v0] != VERT_SMOOTH || mesh.d_vFeature[v1] != VERT_SMOOTH) return;
    if (mesh.d_vPrimID[v0] != mesh.d_vPrimID[v1]) return;

    // Require very flat region & tiny SDF error
    if (dot3(mesh.d_vNormal[v0], mesh.d_vNormal[v1]) < 0.996f) return;
    float3 mid = (mesh.d_vPos[v0] + mesh.d_vPos[v1]) * 0.5f;
    if (fabsf(evalSDFDist(mid, scene)) > params.errorThreshold * 0.12f) return;
    if (mesh.d_eError[e] > params.errorThreshold * 0.15f) return;

    mesh.d_edgeConfirm[e] = 1;
}

__global__ void kVoteCollapseVerts(AdaptiveMeshGPU mesh, int numEdges) {
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= numEdges || mesh.d_edgeConfirm[e] == 0) return;
    atomicMax(&mesh.d_vertVote[mesh.d_eV0[e]], e);
    atomicMax(&mesh.d_vertVote[mesh.d_eV1[e]], e);
}

// Check 1-ring independence: every triangle touching a candidate edge's vertices must agree on at most 1 collapsing edge
__global__ void kPropagateCollapseConflict(AdaptiveMeshGPU mesh, int numTris) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= numTris || !mesh.d_tAlive[t]) return;
    int3 tv = mesh.d_tVerts[t];
    int c0 = mesh.d_vertVote[tv.x];
    int c1 = mesh.d_vertVote[tv.y];
    int c2 = mesh.d_vertVote[tv.z];

    // If two different candidate collapse edges touch the same triangle, cancel the lower-ID one
    int maxC = max(c0, max(c1, c2));
    if (maxC < 0) return;
    if (c0 >= 0 && c0 != maxC) mesh.d_edgeConfirm[c0] = 0;
    if (c1 >= 0 && c1 != maxC) mesh.d_edgeConfirm[c1] = 0;
    if (c2 >= 0 && c2 != maxC) mesh.d_edgeConfirm[c2] = 0;
}

__global__ void kFinalizeCollapseMap(AdaptiveMeshGPU mesh, int numEdges, int* d_vertRedirect, unsigned int* d_collapseCount) {
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= numEdges || mesh.d_edgeConfirm[e] == 0) return;
    int v0 = mesh.d_eV0[e], v1 = mesh.d_eV1[e];
    if (mesh.d_vertVote[v0] != e || mesh.d_vertVote[v1] != e) return;

    // Move v0 to midpoint and redirect v1 -> v0
    mesh.d_vPos[v0] = (mesh.d_vPos[v0] + mesh.d_vPos[v1]) * 0.5f;
    d_vertRedirect[v1] = v0;
    mesh.d_tAlive[mesh.d_eT0[e]] = 0;
    mesh.d_tAlive[mesh.d_eT1[e]] = 0;
    atomicAdd(d_collapseCount, 1u);
}

__global__ void kApplyVertRedirect(AdaptiveMeshGPU mesh, const int* d_vertRedirect, int numTris) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= numTris || !mesh.d_tAlive[t]) return;
    int3 tv = mesh.d_tVerts[t];
    int r0 = d_vertRedirect[tv.x]; if (r0 >= 0) tv.x = r0;
    int r1 = d_vertRedirect[tv.y]; if (r1 >= 0) tv.y = r1;
    int r2 = d_vertRedirect[tv.z]; if (r2 >= 0) tv.z = r2;
    if (tv.x == tv.y || tv.y == tv.z || tv.z == tv.x) {
        mesh.d_tAlive[t] = 0;
    } else {
        mesh.d_tVerts[t] = tv;
    }
}

// ============================================================================
// Host C Launcher for Stage 2 + Stage 3
// ============================================================================

extern "C" void launchStage2And3Refine(
    AdaptiveMeshGPU& mesh, const SDFSceneGPU& scene, const RefinementParams& params,
    KernelTimings& timings)
{
    if (mesh.numTris <= 0 || mesh.numEdges <= 0 || params.maxRounds <= 0) return;

    cudaEvent_t evA, evB;
    cudaEventCreate(&evA); cudaEventCreate(&evB);
    auto elapsed = [&]() -> float {
        float ms = 0.0f;
        cudaEventSynchronize(evB);
        cudaEventElapsedTime(&ms, evA, evB);
        return ms;
    };

    unsigned int* d_counter = nullptr;
    cudaMalloc(&d_counter, sizeof(unsigned int));

    for (int round = 0; round < params.maxRounds; ++round) {
        if (mesh.numTris >= params.maxTrisBudget) break;

        // --- 2a. Evaluate edges & triangle interiors ---
        cudaEventRecord(evA);
        kEvalEdges<<<(mesh.numEdges + 255) / 256, 256>>>(mesh, scene, params, mesh.numEdges);
        if (params.useCentroidCheck) {
            kEvalTriInteriors<<<(mesh.numTris + 255) / 256, 256>>>(mesh, scene, params, mesh.numTris);
        }
        cudaEventRecord(evB);
        timings.evalEdgesMs += elapsed();

        // --- 2b. Independent-set 2-to-4 splits ---
        cudaEventRecord(evA);
        kTriVoteSplit<<<(mesh.numTris + 255) / 256, 256>>>(mesh, params.errorThreshold, mesh.numTris);
        kConfirmSplits<<<(mesh.numEdges + 255) / 256, 256>>>(mesh, params.errorThreshold, mesh.numEdges);
        cub::DeviceScan::ExclusiveSum(mesh.d_cubTemp, mesh.cubTempBytes,
                                      mesh.d_edgeConfirm, mesh.d_edgeScan, mesh.numEdges);

        unsigned int lastC = 0, lastS = 0;
        cudaMemcpy(&lastC, mesh.d_edgeConfirm + mesh.numEdges - 1, sizeof(unsigned int), cudaMemcpyDeviceToHost);
        cudaMemcpy(&lastS, mesh.d_edgeScan    + mesh.numEdges - 1, sizeof(unsigned int), cudaMemcpyDeviceToHost);
        int requestedSplits = (int)(lastS + lastC);

        int maxByBudget = (params.maxTrisBudget - mesh.numTris) / 2;
        int maxByVerts  = mesh.maxVerts - mesh.numVerts;
        int maxByTris   = (mesh.maxTris - mesh.numTris) / 2;
        int maxByEdges  = (mesh.maxEdges - mesh.numEdges) / 3;
        int allowedSplits = requestedSplits;
        if (allowedSplits > maxByBudget) allowedSplits = maxByBudget;
        if (allowedSplits > maxByVerts)  allowedSplits = maxByVerts;
        if (allowedSplits > maxByTris)   allowedSplits = maxByTris;
        if (allowedSplits > maxByEdges)  allowedSplits = maxByEdges;
        if (allowedSplits < 0) allowedSplits = 0;

        if (allowedSplits > 0) {
            kApplySplits<<<(mesh.numEdges + 255) / 256, 256>>>(
                mesh, scene, mesh.numEdges, mesh.numVerts, mesh.numTris, allowedSplits);
            mesh.numVerts += allowedSplits;
            mesh.numTris  += allowedSplits * 2;
            mesh.numEdges += allowedSplits * 3;
            timings.totalSplits += allowedSplits;
        }
        cudaEventRecord(evB);
        timings.splitMs += elapsed();
        timings.roundsExecuted++;

        // --- 2c. Parallel Ohtake edge flips ---
        int flipsThisRound = 0;
        if (params.useOhtakeFlips && params.flipsPerRound > 0) {
            cudaEventRecord(evA);
            for (int f = 0; f < params.flipsPerRound; ++f) {
                cudaMemset(mesh.d_edgeHashKeys, 0xFF, mesh.edgeHashCapacity * sizeof(uint64_t));
                kBuildEdgeHashTable<<<(mesh.numEdges + 255) / 256, 256>>>(mesh, mesh.numEdges);
                kEvalFlips<<<(mesh.numEdges + 255) / 256, 256>>>(mesh, scene, params, mesh.numEdges);
                kTriVoteFlip<<<(mesh.numTris + 255) / 256, 256>>>(mesh, mesh.numTris);
                cudaMemset(mesh.d_vertVote, 0xFF, mesh.numVerts * sizeof(int));
                kVertVoteFlip<<<(mesh.numEdges + 255) / 256, 256>>>(mesh, mesh.numEdges);
                cudaMemset(d_counter, 0, sizeof(unsigned int));
                kApplyFlips<<<(mesh.numEdges + 255) / 256, 256>>>(mesh, mesh.numEdges, d_counter);
                unsigned int nf = 0;
                cudaMemcpy(&nf, d_counter, sizeof(unsigned int), cudaMemcpyDeviceToHost);
                flipsThisRound += (int)nf;
                if (nf == 0) break;
            }
            cudaEventRecord(evB);
            timings.flipMs += elapsed();
            timings.totalFlips += flipsThisRound;
        }

        // --- 2d. Ohtake Dual-Primal centroid-plane QEF vertex snapping & relaxation ---
        if (params.useOhtakeQEF) {
            cudaEventRecord(evA);
            kZeroVertexAccumulators<<<(mesh.numVerts + 255) / 256, 256>>>(mesh, mesh.numVerts);
            kAccumulateOhtakeDualPlanes<<<(mesh.numTris + 255) / 256, 256>>>(mesh, scene, mesh.numTris);
            kSolveOhtakeVertices<<<(mesh.numVerts + 255) / 256, 256>>>(mesh, scene, params, mesh.numVerts);
            cudaEventRecord(evB);
            timings.ohtakeSnapMs += elapsed();
        }

        if (allowedSplits == 0 && flipsThisRound == 0) {
            break; // Converged!
        }
    }

    // --- Stage 3 (Optional): Flat-region edge collapse ---
    if (params.useFlatCollapse && mesh.numEdges > 0) {
        cudaEventRecord(evA);
        int* d_redirect = nullptr;
        cudaMalloc(&d_redirect, mesh.numVerts * sizeof(int));
        cudaMemset(d_redirect, 0xFF, mesh.numVerts * sizeof(int));
        cudaMemset(mesh.d_vertVote, 0xFF, mesh.numVerts * sizeof(int));
        cudaMemset(d_counter, 0, sizeof(unsigned int));

        kMarkFlatCollapseCandidates<<<(mesh.numEdges + 255) / 256, 256>>>(mesh, scene, params, mesh.numEdges);
        kVoteCollapseVerts<<<(mesh.numEdges + 255) / 256, 256>>>(mesh, mesh.numEdges);
        kPropagateCollapseConflict<<<(mesh.numTris + 255) / 256, 256>>>(mesh, mesh.numTris);
        kFinalizeCollapseMap<<<(mesh.numEdges + 255) / 256, 256>>>(mesh, mesh.numEdges, d_redirect, d_counter);
        kApplyVertRedirect<<<(mesh.numTris + 255) / 256, 256>>>(mesh, d_redirect, mesh.numTris);

        unsigned int nc = 0;
        cudaMemcpy(&nc, d_counter, sizeof(unsigned int), cudaMemcpyDeviceToHost);
        timings.totalCollapses = (int)nc;
        cudaFree(d_redirect);
        cudaEventRecord(evB);
        timings.collapseMs = elapsed();
    }

    cudaFree(d_counter);
    cudaEventDestroy(evA);
    cudaEventDestroy(evB);
}

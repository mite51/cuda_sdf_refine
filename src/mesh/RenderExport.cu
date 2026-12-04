#include "AdaptiveMesh.cuh"
#include "../sdf/SDFEval.cuh"
#include <cub/cub.cuh>
#include <device_launch_parameters.h>
#include <cmath>

// ============================================================================
// Stage 4: Export Compact Alive Triangles to CUDA-GL Interop VBOs
// ============================================================================

__global__ void kCountAliveTris(const uint8_t* d_tAlive, unsigned int* d_outCounts, int numTris) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= numTris) return;
    d_outCounts[t] = d_tAlive[t] ? 1u : 0u;
}

__global__ void kExportRenderVBOs(
    AdaptiveMeshGPU mesh, SDFSceneGPU scene, RenderBuffersGPU out,
    const unsigned int* d_triOffsets, RefinementParams params, int numTris)
{
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= numTris || !mesh.d_tAlive[t]) return;

    unsigned int writeBase = d_triOffsets[t] * 3;
    if (writeBase + 2 >= out.maxRenderVerts) return;

    int3 tv = mesh.d_tVerts[t];
    float3 p[3] = { mesh.d_vPos[tv.x], mesh.d_vPos[tv.y], mesh.d_vPos[tv.z] };
    float3 vn[3] = { mesh.d_vNormal[tv.x], mesh.d_vNormal[tv.y], mesh.d_vNormal[tv.z] };
    uint8_t vf[3] = { mesh.d_vFeature[tv.x], mesh.d_vFeature[tv.y], mesh.d_vFeature[tv.z] };

    float3 faceN = normalize3(cross3(p[1] - p[0], p[2] - p[0]));
    float3 centroid = (p[0] + p[1] + p[2]) * (1.0f / 3.0f);

    // Sample dominant primitive & color at triangle centroid (CudaSDF material model)
    float dC; float3 colC, lpC; int domPrimID;
    evalSDF(centroid, scene, dC, colC, domPrimID, lpC);

    // Seam-aware primitive UVs
    float2 uvs[3] = { make_float2(0, 0), make_float2(0, 0), make_float2(0, 0) };
    if (out.d_uvs && domPrimID >= 0 && domPrimID < (int)scene.numPrimitives) {
        computeTriangleUVs(p, scene.d_primitives[domPrimID], uvs);
    }

    float cosCrease = cosf(params.creaseAngleDeg * 0.0174532925f);
    float triScale = fmaxf(len3(p[1] - p[0]), fmaxf(len3(p[2] - p[1]), len3(p[0] - p[2])));

    #pragma unroll
    for (int i = 0; i < 3; ++i) {
        // Sharp-crease normal handling:
        // If vertex normal deviates from geometric face normal by > creaseAngleDeg, evaluate SDF gradient
        // slightly shifted toward the triangle interior (exact CudaSDF trick, adaptive to triangle size!)
        float3 nOut = vn[i];
        if (params.creaseSplitNormals) {
            if (dot3(vn[i], faceN) < cosCrease || vf[i] == VERT_CREASE || vf[i] == VERT_CORNER) {
                float3 inward = mix3(p[i], centroid, 0.18f);
                nOut = evalSDFGradient(inward, scene, fmaxf(triScale * 0.002f, 1e-5f));
                if (dot3(nOut, faceN) < 0.35f) nOut = faceN;
            }
        }

        // Encode feature visualization color in vertex color buffer (used in Feature Overlay mode)
        float3 fCol = make_float3(0.32f, 0.56f, 0.85f); // Smooth = cool blue
        if (vf[i] == VERT_CREASE)        fCol = make_float3(0.98f, 0.55f, 0.12f); // Crease = orange
        else if (vf[i] == VERT_CORNER)   fCol = make_float3(0.98f, 0.15f, 0.20f); // Corner = red
        else if (vf[i] == VERT_MAT_SEAM) fCol = make_float3(0.20f, 0.90f, 0.40f); // Material seam = green

        out.d_vertices[writeBase + i] = make_float4(p[i].x, p[i].y, p[i].z, 1.0f);
        if (out.d_normals) out.d_normals[writeBase + i] = make_float4(nOut.x, nOut.y, nOut.z, 0.0f);
        if (out.d_colors)  out.d_colors[writeBase + i]  = make_float4(fCol.x, fCol.y, fCol.z, 1.0f);
        if (out.d_uvs)     out.d_uvs[writeBase + i]     = uvs[i];
        if (out.d_primIDs) out.d_primIDs[writeBase + i] = (float)domPrimID;
    }
}

// ============================================================================
// Stage 5: GPU Surface Error, Sliver Angle Metrics & Topology Integrity Verifier
// ============================================================================

struct DeviceMetricsAccum {
    unsigned int maxErrInt;      // float-as-int (positive)
    float        sumSqErr;
    unsigned int sampleCount;
    unsigned int minAngleInt;    // stored as (1000000 - deg*1000) for atomicMax or direct atomicMin
    float        sumMinAngleDeg;
    unsigned int aliveTriCount;
    unsigned int sliverCount;
    unsigned int integrityErrors;
};

__global__ void kComputeQualityMetrics(AdaptiveMeshGPU mesh, SDFSceneGPU scene, int numTris, DeviceMetricsAccum* acc) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= numTris || !mesh.d_tAlive[t]) return;

    int3 tv = mesh.d_tVerts[t];
    float3 p0 = mesh.d_vPos[tv.x];
    float3 p1 = mesh.d_vPos[tv.y];
    float3 p2 = mesh.d_vPos[tv.z];

    // Dense 7-point barycentric SDF error check per triangle (3 edge mids + centroid + 3 quarter-points)
    float3 samples[7] = {
        (p0 + p1) * 0.5f,
        (p1 + p2) * 0.5f,
        (p2 + p0) * 0.5f,
        (p0 + p1 + p2) * (1.0f / 3.0f),
        (p0 * 0.6f + p1 * 0.2f + p2 * 0.2f),
        (p0 * 0.2f + p1 * 0.6f + p2 * 0.2f),
        (p0 * 0.2f + p1 * 0.2f + p2 * 0.6f)
    };

    float localMax = 0.0f;
    float localSumSq = 0.0f;
    #pragma unroll
    for (int i = 0; i < 7; ++i) {
        float e = fabsf(evalSDFDist(samples[i], scene));
        localMax = fmaxf(localMax, e);
        localSumSq += e * e;
    }

    // Min angle in degrees
    float3 e0 = p1 - p0, e1 = p2 - p1, e2 = p0 - p2;
    float l0 = len3(e0), l1 = len3(e1), l2 = len3(e2);
    float minDeg = 0.0f;
    if (l0 > 1e-8f && l1 > 1e-8f && l2 > 1e-8f) {
        float c0 = clampf(dot3(e0, -e2) / (l0 * l2), -1.0f, 1.0f);
        float c1 = clampf(dot3(-e0, e1) / (l0 * l1), -1.0f, 1.0f);
        float c2 = clampf(dot3(-e1, e2) / (l1 * l2), -1.0f, 1.0f);
        float maxCos = fmaxf(c0, fmaxf(c1, c2));
        minDeg = acosf(maxCos) * 57.2957795f;
    }

    atomicMax(&acc->maxErrInt, (unsigned int)__float_as_int(localMax));
    atomicAdd(&acc->sumSqErr, localSumSq);
    atomicAdd(&acc->sampleCount, 7u);
    atomicMin(&acc->minAngleInt, (unsigned int)__float_as_int(minDeg));
    atomicAdd(&acc->sumMinAngleDeg, minDeg);
    atomicAdd(&acc->aliveTriCount, 1u);
    if (minDeg < 15.0f) atomicAdd(&acc->sliverCount, 1u);
}

// Verify exact topological invariants on every alive triangle & edge
__global__ void kVerifyTopology(AdaptiveMeshGPU mesh, int numTris, int numEdges, DeviceMetricsAccum* acc) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t < numTris && mesh.d_tAlive[t]) {
        int3 tv = mesh.d_tVerts[t];
        int3 te = mesh.d_tEdges[t];
        int vs[3] = {tv.x, tv.y, tv.z};
        int es[3] = {te.x, te.y, te.z};
        #pragma unroll
        for (int s = 0; s < 3; ++s) {
            int e = es[s];
            if (e < 0 || e >= numEdges || !(mesh.d_eFlags[e] & EDGE_ALIVE)) {
                atomicAdd(&acc->integrityErrors, 1u);
                continue;
            }
            if (mesh.d_eFlags[e] & EDGE_NON_MANIFOLD) continue;
            int a = vs[s], b = vs[(s + 1) % 3];
            int ev0 = mesh.d_eV0[e], ev1 = mesh.d_eV1[e];
            bool matchVerts = (ev0 == a && ev1 == b) || (ev0 == b && ev1 == a);
            bool matchTri   = (mesh.d_eT0[e] == t) || (mesh.d_eT1[e] == t);
            if (!matchVerts || !matchTri) {
                atomicAdd(&acc->integrityErrors, 1u);
            }
        }
    }
}

// --- Host C wrappers ---

extern "C" void launchStage4Export(
    AdaptiveMeshGPU& mesh, const SDFSceneGPU& scene, const RenderBuffersGPU& outBufs,
    const RefinementParams& params, unsigned int& outRenderVertCount, float& outExportMs)
{
    if (mesh.numTris <= 0) {
        outRenderVertCount = 0;
        outExportMs = 0.0f;
        return;
    }

    cudaEvent_t ev0, ev1;
    cudaEventCreate(&ev0); cudaEventCreate(&ev1);
    cudaEventRecord(ev0);

    // Reuse d_edgeConfirm / d_edgeScan if big enough (they are allocated to maxEdges >= maxTris)
    kCountAliveTris<<<(mesh.numTris + 255) / 256, 256>>>(mesh.d_tAlive, mesh.d_edgeConfirm, mesh.numTris);
    cub::DeviceScan::ExclusiveSum(mesh.d_cubTemp, mesh.cubTempBytes,
                                  mesh.d_edgeConfirm, mesh.d_edgeScan, mesh.numTris);

    unsigned int lastC = 0, lastO = 0;
    cudaMemcpy(&lastC, mesh.d_edgeConfirm + mesh.numTris - 1, sizeof(unsigned int), cudaMemcpyDeviceToHost);
    cudaMemcpy(&lastO, mesh.d_edgeScan    + mesh.numTris - 1, sizeof(unsigned int), cudaMemcpyDeviceToHost);
    unsigned int aliveTris = lastO + lastC;
    outRenderVertCount = aliveTris * 3;
    if (outRenderVertCount > outBufs.maxRenderVerts) {
        outRenderVertCount = (outBufs.maxRenderVerts / 3) * 3;
    }

    if (aliveTris > 0) {
        kExportRenderVBOs<<<(mesh.numTris + 255) / 256, 256>>>(mesh, scene, outBufs, mesh.d_edgeScan, params, mesh.numTris);
    }

    cudaEventRecord(ev1);
    cudaEventSynchronize(ev1);
    cudaEventElapsedTime(&outExportMs, ev0, ev1);
    cudaEventDestroy(ev0); cudaEventDestroy(ev1);
}

extern "C" void launchStage5Metrics(
    AdaptiveMeshGPU& mesh, const SDFSceneGPU& scene, bool verifyTopo,
    MeshQualityMetrics& outMetrics, float& outMetricsMs)
{
    if (mesh.numTris <= 0) {
        outMetrics = MeshQualityMetrics();
        outMetricsMs = 0.0f;
        return;
    }

    cudaEvent_t ev0, ev1;
    cudaEventCreate(&ev0); cudaEventCreate(&ev1);

    DeviceMetricsAccum init{};
    init.maxErrInt = 0;
    init.sumSqErr = 0.0f;
    init.sampleCount = 0;
    float hugeAngle = 180.0f;
    memcpy(&init.minAngleInt, &hugeAngle, sizeof(float));
    init.sumMinAngleDeg = 0.0f;
    init.aliveTriCount = 0;
    init.sliverCount = 0;
    init.integrityErrors = 0;

    DeviceMetricsAccum* d_acc = nullptr;
    cudaMalloc(&d_acc, sizeof(DeviceMetricsAccum));
    cudaMemcpy(d_acc, &init, sizeof(DeviceMetricsAccum), cudaMemcpyHostToDevice);

    cudaEventRecord(ev0);
    kComputeQualityMetrics<<<(mesh.numTris + 255) / 256, 256>>>(mesh, scene, mesh.numTris, d_acc);
    if (verifyTopo) {
        kVerifyTopology<<<(mesh.numTris + 255) / 256, 256>>>(mesh, mesh.numTris, mesh.numEdges, d_acc);
    }
    cudaEventRecord(ev1);
    cudaEventSynchronize(ev1);
    cudaEventElapsedTime(&outMetricsMs, ev0, ev1);

    DeviceMetricsAccum res{};
    cudaMemcpy(&res, d_acc, sizeof(DeviceMetricsAccum), cudaMemcpyDeviceToHost);
    cudaFree(d_acc);
    cudaEventDestroy(ev0); cudaEventDestroy(ev1);

    float maxErr = 0.0f, minAng = 0.0f;
    memcpy(&maxErr, &res.maxErrInt, sizeof(float));
    memcpy(&minAng, &res.minAngleInt, sizeof(float));

    outMetrics.numVerts = mesh.numVerts;
    outMetrics.numTris  = (int)res.aliveTriCount;
    outMetrics.numEdges = mesh.numEdges;
    outMetrics.maxSdfError = maxErr;
    outMetrics.rmsSdfError = (res.sampleCount > 0) ? sqrtf(res.sumSqErr / (float)res.sampleCount) : 0.0f;
    outMetrics.minAngleDeg = (res.aliveTriCount > 0) ? minAng : 0.0f;
    outMetrics.avgMinAngleDeg = (res.aliveTriCount > 0) ? (res.sumMinAngleDeg / (float)res.aliveTriCount) : 0.0f;
    outMetrics.sliverCount = (int)res.sliverCount;
    outMetrics.integrityErrors = (int)res.integrityErrors;
}

#pragma once

#include "SDFTypes.cuh"

#ifndef M_PI
#define M_PI 3.14159265358979323846f
#endif
#ifndef M_PI_2
#define M_PI_2 1.57079632679489661923f
#endif

// --- Device SDF Primitives ---

__device__ __forceinline__ float len2_2(float2 v) { return v.x * v.x + v.y * v.y; }
__device__ __forceinline__ float len2(float2 v) { return sqrtf(v.x * v.x + v.y * v.y); }
__device__ __forceinline__ float2 abs2(float2 v) { return make_float2(fabsf(v.x), fabsf(v.y)); }
__device__ __forceinline__ float2 max2(float2 v, float f) { return make_float2(fmaxf(v.x, f), fmaxf(v.y, f)); }

__device__ __forceinline__ float sdSphere(float3 p, float r) {
    return len3(p) - r;
}
__device__ __forceinline__ float sdBox(float3 p, float3 b) {
    float3 q = abs3(p) - b;
    return len3(max3(q, 0.0f)) + fminf(fmaxf(q.x, fmaxf(q.y, q.z)), 0.0f);
}
__device__ __forceinline__ float sdRoundedBox(float3 p, float3 b, float r) {
    float3 q = abs3(p) - b;
    return len3(max3(q, 0.0f)) + fminf(fmaxf(q.x, fmaxf(q.y, q.z)), 0.0f) - r;
}
__device__ __forceinline__ float sdTorus(float3 p, float r1, float r2) {
    float2 q = make_float2(len2(make_float2(p.x, p.z)) - r1, p.y);
    return len2(q) - r2;
}
__device__ __forceinline__ float sdCylinder(float3 p, float h, float r) {
    float2 d = abs2(make_float2(len2(make_float2(p.x, p.z)), p.y)) - make_float2(r, h);
    return fminf(fmaxf(d.x, d.y), 0.0f) + len2(max2(d, 0.0f));
}
__device__ __forceinline__ float sdCapsule(float3 p, float h, float r) {
    p.y -= clampf(p.y, 0.0f, h);
    return len3(p) - r;
}
__device__ __forceinline__ float sdCone(float3 p, float h, float angleDeg) {
    float rad = angleDeg * 0.0174532925f;
    float2 c = make_float2(sinf(rad), cosf(rad));
    float2 q_u = make_float2(h * (c.x / c.y), -h);
    float2 w_u = make_float2(len2(make_float2(p.x, p.z)), p.y);
    float t = clampf((w_u.x * q_u.x + w_u.y * q_u.y) / (q_u.x * q_u.x + q_u.y * q_u.y), 0.0f, 1.0f);
    float2 a = w_u - make_float2(q_u.x * t, q_u.y * t);
    float tb = clampf(w_u.x / q_u.x, 0.0f, 1.0f);
    float2 b = w_u - make_float2(q_u.x * tb, q_u.y);
    float k = (q_u.y > 0.0f) ? 1.0f : -1.0f;
    float d = fminf(len2_2(a), len2_2(b));
    float s = fmaxf(k * (w_u.x * q_u.y - w_u.y * q_u.x), k * (w_u.y - q_u.y));
    return sqrtf(d) * (s > 0.0f ? 1.0f : -1.0f);
}
__device__ __forceinline__ float sdEllipsoid(float3 p, float3 r) {
    float k0 = len3(make_float3(p.x / r.x, p.y / r.y, p.z / r.z));
    float k1 = len3(make_float3(p.x / (r.x * r.x), p.y / (r.y * r.y), p.z / (r.z * r.z)));
    return (k1 > 1e-8f) ? (k0 * (k0 - 1.0f) / k1) : -fminf(r.x, fminf(r.y, r.z));
}
__device__ __forceinline__ float sdOctahedron(float3 p, float s) {
    p = abs3(p);
    return (p.x + p.y + p.z - s) * 0.57735027f;
}
__device__ __forceinline__ float sdTriPrism(float3 p, float2 h) {
    float3 q = abs3(p);
    return fmaxf(q.z - h.y, fmaxf(q.x * 0.866025f + p.y * 0.5f, -p.y) - h.x * 0.5f);
}
__device__ __forceinline__ float sdRoundedCone(float3 p, float h, float r1, float r2) {
    float2 q = make_float2(len2(make_float2(p.x, p.z)), p.y);
    float b = (r1 - r2) / h;
    float a = sqrtf(fmaxf(0.0f, 1.0f - b * b));
    float k = q.x * (-b) + q.y * a;
    if (k < 0.0f) return len2(q) - r1;
    if (k > a * h) return len2(q - make_float2(0.0f, h)) - r2;
    return (q.x * a + q.y * b) - r1;
}
__device__ __forceinline__ float sdRoundedCylinder(float3 p, float h, float r1, float r2) {
    float2 d = make_float2(len2(make_float2(p.x, p.z)) - 2.0f * r1 + r2, fabsf(p.y) - h);
    return fminf(fmaxf(d.x, d.y), 0.0f) + len2(max2(d, 0.0f)) - r2;
}
__device__ __forceinline__ float sdHexPrism(float3 p, float2 h) {
    const float3 k = make_float3(-0.8660254f, 0.5f, 0.57735027f);
    p = abs3(p);
    float2 pxz = make_float2(p.x, p.z);
    float dotkp = k.x * pxz.x + k.y * pxz.y;
    pxz = pxz - make_float2(k.x, k.y) * (2.0f * fminf(dotkp, 0.0f));
    float2 d = make_float2(
        len2(pxz - make_float2(clampf(pxz.x, -k.z * h.x, k.z * h.x), h.x)) * copysignf(1.0f, pxz.y - h.x),
        p.y - h.y
    );
    return fminf(fmaxf(d.x, d.y), 0.0f) + len2(max2(d, 0.0f));
}

__device__ __forceinline__ float3 dispTwist(float3 p, float k) {
    float c = cosf(k * p.y), s = sinf(k * p.y);
    return make_float3(c * p.x - s * p.z, p.y, s * p.x + c * p.z);
}
__device__ __forceinline__ float3 dispBend(float3 p, float k) {
    float c = cosf(k * p.x), s = sinf(k * p.x);
    return make_float3(c * p.x - s * p.y, s * p.x + c * p.y, p.z);
}

__device__ __forceinline__ bool intersectAABB(float3 p, float3 minB, float3 maxB, float minD) {
    float3 d = max3(max3(minB - p, p - maxB), 0.0f);
    return dot3(d, d) < minD * minD;
}

__device__ __forceinline__ float evalSinglePrimitive(const SDFPrimitive& prim, float3 p_world, float time, float3& outPreDisp) {
    float3 p = p_world - prim.position;
    p = invRotateVector(p, prim.rotation);
    p = make_float3(p.x / prim.scale.x, p.y / prim.scale.y, p.z / prim.scale.z);
    outPreDisp = p;

    float extraDisp = 0.0f;
    if (prim.displacement == DISP_TWIST) {
        p = dispTwist(p, prim.dispParams[0]);
    } else if (prim.displacement == DISP_BEND) {
        p = dispBend(p, prim.dispParams[0]);
    } else if (prim.displacement == DISP_SINE) {
        p.y += sinf(p.x * prim.dispParams[0] + time) * prim.dispParams[1];
    } else if (prim.displacement == DISP_RIPPLE) {
        // High-frequency localized micro-detail ripple (ideal for testing sub-voxel refinement!)
        float freq = prim.dispParams[0];
        float amp  = prim.dispParams[1];
        extraDisp  = sinf(p.x * freq) * sinf(p.y * freq) * sinf(p.z * freq) * amp;
    }

    float d_prim = 1e10f;
    switch (prim.type) {
        case SDF_SPHERE:           d_prim = sdSphere(p, prim.params[0]); break;
        case SDF_BOX:              d_prim = sdBox(p, make_float3(prim.params[0], prim.params[1], prim.params[2])); break;
        case SDF_TORUS:            d_prim = sdTorus(p, prim.params[0], prim.params[1]); break;
        case SDF_CYLINDER:         d_prim = sdCylinder(p, prim.params[0], prim.params[1]); break;
        case SDF_CAPSULE:          d_prim = sdCapsule(p, prim.params[0], prim.params[1]); break;
        case SDF_CONE:             d_prim = sdCone(p, prim.params[0], prim.params[1]); break;
        case SDF_ROUNDED_BOX:      d_prim = sdRoundedBox(p, make_float3(prim.params[0], prim.params[1], prim.params[2]), prim.params[3]); break;
        case SDF_ELLIPSOID:        d_prim = sdEllipsoid(p, make_float3(prim.params[0], prim.params[1], prim.params[2])); break;
        case SDF_OCTOHEDRON:       d_prim = sdOctahedron(p, prim.params[0]); break;
        case SDF_TRIANGULAR_PRISM: d_prim = sdTriPrism(p, make_float2(prim.params[0], prim.params[1])); break;
        case SDF_ROUNDED_CYLINDER: d_prim = sdRoundedCylinder(p, prim.params[0], prim.params[1], prim.params[2]); break;
        case SDF_ROUNDED_CONE:     d_prim = sdRoundedCone(p, prim.params[0], prim.params[1], prim.params[2]); break;
        case SDF_HEX_PRISM:        d_prim = sdHexPrism(p, make_float2(prim.params[0], prim.params[1])); break;
        default:                   d_prim = len3(p) - 1.0f; break;
    }

    d_prim += extraDisp;
    d_prim *= fminf(prim.scale.x, fminf(prim.scale.y, prim.scale.z));
    if (prim.annular > 0.0f) d_prim = fabsf(d_prim) - prim.annular;
    if (prim.rounding > 0.0f) d_prim -= prim.rounding;
    return d_prim;
}

__device__ __forceinline__ void combinePrimitive(
    int primIdx, const SDFPrimitive& prim, float d_prim, const float3& p_preDisp,
    float& d, float3& color, int& closestPrimID, float3& closestLocalPos)
{
    if (d == 1e10f) {
        d = d_prim;
        color = prim.color;
        closestPrimID = primIdx;
        closestLocalPos = p_preDisp;
        return;
    }

    float h = 0.0f;
    switch (prim.operation) {
        case SDF_UNION:
            if (d_prim < d) {
                d = d_prim;
                color = prim.color;
                closestPrimID = primIdx;
                closestLocalPos = p_preDisp;
            }
            break;
        case SDF_SUBTRACT: {
            float d_old = d;
            d = fmaxf(d, -d_prim);
            if (d > d_old) {
                color = prim.color;
                closestPrimID = primIdx;
                closestLocalPos = p_preDisp;
            }
            break;
        }
        case SDF_INTERSECT:
            if (d_prim > d) {
                d = d_prim;
                color = prim.color;
                closestPrimID = primIdx;
                closestLocalPos = p_preDisp;
            }
            break;
        case SDF_UNION_BLEND: {
            float k = fmaxf(prim.blendFactor, 1e-5f);
            h = clampf(0.5f + 0.5f * (d - d_prim) / k, 0.0f, 1.0f);
            d = mixf(d, d_prim, h) - k * h * (1.0f - h);
            color = mix3(color, prim.color, h);
            if (h > 0.5f) {
                closestPrimID = primIdx;
                closestLocalPos = p_preDisp;
            }
            break;
        }
        case SDF_SUBTRACT_BLEND: {
            float k = fmaxf(prim.blendFactor, 1e-5f);
            h = clampf(0.5f - 0.5f * (d + d_prim) / k, 0.0f, 1.0f);
            d = mixf(d, -d_prim, h) + k * h * (1.0f - h);
            color = mix3(color, prim.color, h);
            if (h > 0.5f) {
                closestPrimID = primIdx;
                closestLocalPos = p_preDisp;
            }
            break;
        }
        case SDF_INTERSECT_BLEND: {
            float k = fmaxf(prim.blendFactor, 1e-5f);
            h = clampf(0.5f - 0.5f * (d - d_prim) / k, 0.0f, 1.0f);
            d = mixf(d, d_prim, h) + k * h * (1.0f - h);
            color = mix3(color, prim.color, h);
            if (h > 0.5f) {
                closestPrimID = primIdx;
                closestLocalPos = p_preDisp;
            }
            break;
        }
    }
}

// BVH-accelerated scene SDF evaluation (returns distance, color, dominant primitive ID, pre-displacement local pos)
__device__ inline void evalSDF(
    float3 p_world, const SDFSceneGPU& scene,
    float& outDist, float3& outColor, int& outPrimID, float3& outLocalPos)
{
    float d = 1e10f;
    float3 color = make_float3(0.8f, 0.8f, 0.8f);
    int closestPrimID = -1;
    float3 closestLocalPos = make_float3(0.0f, 0.0f, 0.0f);

    if (scene.numBVHNodes > 0) {
        int stack[64];
        int stackPtr = 0;
        stack[stackPtr++] = 0;

        int iter = 0;
        while (stackPtr > 0 && iter < 256) {
            iter++;
            int nodeIdx = stack[--stackPtr];
            BVHNode node = scene.d_bvhNodes[nodeIdx];

            float3 nodeMin = make_float3(node.min[0], node.min[1], node.min[2]);
            float3 nodeMax = make_float3(node.max[0], node.max[1], node.max[2]);
            if (d < 1e9f && !intersectAABB(p_world, nodeMin, nodeMax, fabsf(d) + 0.05f)) continue;

            if (node.right == -1) {
                int i = node.left;
                SDFPrimitive prim = scene.d_primitives[i];
                float3 p_preDisp;
                float d_prim = evalSinglePrimitive(prim, p_world, scene.time, p_preDisp);
                combinePrimitive(i, prim, d_prim, p_preDisp, d, color, closestPrimID, closestLocalPos);
            } else {
                stack[stackPtr++] = node.right;
                stack[stackPtr++] = node.left;
            }
        }
    }

    // Global modifiers (subtractions, intersections, etc.)
    for (unsigned int i = scene.numBVHPrimitives; i < scene.numPrimitives; ++i) {
        SDFPrimitive prim = scene.d_primitives[i];
        float3 p_preDisp;
        float d_prim = evalSinglePrimitive(prim, p_world, scene.time, p_preDisp);
        combinePrimitive((int)i, prim, d_prim, p_preDisp, d, color, closestPrimID, closestLocalPos);
    }

    outDist = d;
    outColor = color;
    outPrimID = closestPrimID;
    outLocalPos = closestLocalPos;
}

__device__ __forceinline__ float evalSDFDist(float3 p, const SDFSceneGPU& scene) {
    float d; float3 c, lp; int pid;
    evalSDF(p, scene, d, c, pid, lp);
    return d;
}

// Central-difference tetrahedral gradient (4 evals, higher accuracy than forward diff)
__device__ inline float3 evalSDFGradient(float3 p, const SDFSceneGPU& scene, float h = 1e-4f) {
    const float3 k0 = make_float3( 1.0f, -1.0f, -1.0f);
    const float3 k1 = make_float3(-1.0f, -1.0f,  1.0f);
    const float3 k2 = make_float3(-1.0f,  1.0f, -1.0f);
    const float3 k3 = make_float3( 1.0f,  1.0f,  1.0f);
    float d0 = evalSDFDist(p + k0 * h, scene);
    float d1 = evalSDFDist(p + k1 * h, scene);
    float d2 = evalSDFDist(p + k2 * h, scene);
    float d3 = evalSDFDist(p + k3 * h, scene);
    float3 g = k0 * d0 + k1 * d1 + k2 * d2 + k3 * d3;
    return normalize3(g);
}

// Raw unnormalized gradient magnitude + unit normal
__device__ inline float3 evalSDFRawGrad(float3 p, const SDFSceneGPU& scene, float h, float& outMag) {
    const float3 k0 = make_float3( 1.0f, -1.0f, -1.0f);
    const float3 k1 = make_float3(-1.0f, -1.0f,  1.0f);
    const float3 k2 = make_float3(-1.0f,  1.0f, -1.0f);
    const float3 k3 = make_float3( 1.0f,  1.0f,  1.0f);
    float d0 = evalSDFDist(p + k0 * h, scene);
    float d1 = evalSDFDist(p + k1 * h, scene);
    float d2 = evalSDFDist(p + k2 * h, scene);
    float d3 = evalSDFDist(p + k3 * h, scene);
    float3 g = (k0 * d0 + k1 * d1 + k2 * d2 + k3 * d3) * (0.25f / h);
    outMag = len3(g);
    if (outMag > 1e-7f) return g * (1.0f / outMag);
    return make_float3(0.0f, 1.0f, 0.0f);
}

// Solve 3x3 linear system via Cramer's rule
__device__ __forceinline__ bool solve3x3(const float A[9], const float b[3], float x[3]) {
    const float a00 = A[0], a01 = A[1], a02 = A[2];
    const float a10 = A[3], a11 = A[4], a12 = A[5];
    const float a20 = A[6], a21 = A[7], a22 = A[8];

    const float det =
        a00 * (a11 * a22 - a12 * a21) -
        a01 * (a10 * a22 - a12 * a20) +
        a02 * (a10 * a21 - a11 * a20);
    if (fabsf(det) < 1e-12f) return false;
    const float invDet = 1.0f / det;

    const float bx = b[0], by = b[1], bz = b[2];
    x[0] = (bx * (a11 * a22 - a12 * a21) - a01 * (by * a22 - a12 * bz) + a02 * (by * a21 - a11 * bz)) * invDet;
    x[1] = (a00 * (by * a22 - a12 * bz) - bx * (a10 * a22 - a12 * a20) + a02 * (a10 * bz - by * a20)) * invDet;
    x[2] = (a00 * (a11 * bz - by * a21) - a01 * (a10 * bz - by * a20) + bx * (a10 * a21 - a11 * a20)) * invDet;
    return isFinite3(make_float3(x[0], x[1], x[2]));
}

// Crease-aware surface projection: damped Newton-Raphson with 2-plane crease intersection fallback
__device__ inline float3 projectPointToSurface(
    float3 pStart, const SDFSceneGPU& scene,
    float maxStepRadius, int maxIters = 5, float gradEps = 2e-4f,
    bool* outHitCrease = nullptr)
{
    float3 p = pStart;
    float3 prevN = make_float3(0.0f, 0.0f, 0.0f);
    float3 prevP = pStart;
    bool hitCrease = false;

    for (int it = 0; it < maxIters; ++it) {
        float d = evalSDFDist(p, scene);
        if (fabsf(d) < 1e-5f) break;

        float gMag = 1.0f;
        float3 n = evalSDFRawGrad(p, scene, gradEps, gMag);
        float denom = fmaxf(gMag, 0.25f);

        // Detect sharp crease oscillation (gradient turned sharply between iterations,
        // but reject nearly anti-parallel opposing thin-wall normals where 2-plane intersection shoots off)
        float nDot = dot3(n, prevN);
        if (it > 0 && nDot < 0.72f && nDot > -0.35f) {
            hitCrease = true;
            // Intersect the two tangent planes: prevN·(x - prevP_surf) = 0 and n·(x - p_surf) = 0
            // anchored by 3rd plane along crease direction through midpoint
            float3 pSurf1 = prevP - prevN * (evalSDFDist(prevP, scene) / denom);
            float3 pSurf2 = p - n * (d / denom);
            float3 dir = cross3(prevN, n);
            float dl = len3(dir);
            if (dl > 1e-5f) {
                dir = dir * (1.0f / dl);
                float3 anchor = (pSurf1 + pSurf2) * 0.5f;
                float A[9] = {
                    prevN.x, prevN.y, prevN.z,
                    n.x,     n.y,     n.z,
                    dir.x,   dir.y,   dir.z
                };
                float b[3] = { dot3(prevN, pSurf1), dot3(n, pSurf2), dot3(dir, anchor) };
                float sol[3];
                if (solve3x3(A, b, sol)) {
                    float3 cand = make_float3(sol[0], sol[1], sol[2]);
                    float3 delta = cand - pStart;
                    if (len3(delta) <= maxStepRadius && fabsf(evalSDFDist(cand, scene)) < fabsf(d)) {
                        p = cand;
                        break;
                    }
                }
            }
        }

        prevN = n;
        prevP = p;

        float step = clampf(d / denom, -maxStepRadius * 0.6f, maxStepRadius * 0.6f);
        p = p - n * (0.85f * step);

        // Clamp total displacement from starting point
        float3 totalDelta = p - pStart;
        float tdLen = len3(totalDelta);
        if (tdLen > maxStepRadius && tdLen > 1e-7f) {
            p = pStart + totalDelta * (maxStepRadius / tdLen);
            break;
        }
    }

    if (outHitCrease) *outHitCrease = hitCrease;
    return p;
}

// --- Seam-Aware Primitive UVs (ported from CudaSDF) ---

__device__ inline float2 uvSphere(float3 p) {
    float l = len3(p);
    if (l < 1e-6f) return make_float2(0.5f, 0.5f);
    p = p * (1.0f / l);
    return make_float2((atan2f(p.z, p.x) + M_PI) / (2.0f * M_PI),
                       (asinf(clampf(p.y, -1.0f, 1.0f)) + M_PI_2) / M_PI);
}
__device__ inline float2 uvBox(float3 p, float3 n) {
    float3 a = abs3(n);
    if (a.x > a.y && a.x > a.z) return make_float2(p.z * 0.5f + 0.5f, p.y * 0.5f + 0.5f);
    if (a.y > a.z)              return make_float2(p.x * 0.5f + 0.5f, p.z * 0.5f + 0.5f);
    return make_float2(p.x * 0.5f + 0.5f, p.y * 0.5f + 0.5f);
}
__device__ inline float2 uvCylinder(float3 p, float h) {
    float u = (atan2f(p.z, p.x) + M_PI) / (2.0f * M_PI);
    float v = clampf((p.y / fmaxf(h, 1e-4f)) * 0.5f + 0.5f, 0.0f, 1.0f);
    return make_float2(u, v);
}
__device__ inline float2 uvTorus(float3 p, float majorR) {
    float theta = atan2f(p.z, p.x);
    float2 q = make_float2(len2(make_float2(p.x, p.z)) - majorR, p.y);
    float phi = atan2f(q.y, q.x);
    return make_float2((theta + M_PI) / (2.0f * M_PI), (phi + M_PI) / (2.0f * M_PI));
}
__device__ inline float3 approxLocalNormal(float3 localPos, const SDFPrimitive& prim) {
    if (prim.type == SDF_BOX || prim.type == SDF_ROUNDED_BOX || prim.type == SDF_OCTOHEDRON) {
        float3 a = abs3(localPos);
        if (a.x > a.y && a.x > a.z) return make_float3(copysignf(1.0f, localPos.x), 0.0f, 0.0f);
        if (a.y > a.z)              return make_float3(0.0f, copysignf(1.0f, localPos.y), 0.0f);
        return make_float3(0.0f, 0.0f, copysignf(1.0f, localPos.z));
    }
    return normalize3(localPos);
}
__device__ inline float2 adjustUVForSeam(float2 uv, float2 ref, bool wrapU, bool wrapV) {
    if (wrapU && fabsf(uv.x - ref.x) > 0.5f) uv.x += (uv.x < ref.x) ? 1.0f : -1.0f;
    if (wrapV && fabsf(uv.y - ref.y) > 0.5f) uv.y += (uv.y < ref.y) ? 1.0f : -1.0f;
    return uv;
}
__device__ inline float2 transformUV(float2 uv, float2 sc, float2 off, float rot) {
    uv = make_float2(uv.x * sc.x, uv.y * sc.y);
    if (fabsf(rot) > 1e-6f) {
        float c = cosf(rot), s = sinf(rot);
        uv = make_float2(uv.x * c - uv.y * s, uv.x * s + uv.y * c);
    }
    return uv + off;
}

__device__ inline void computeTriangleUVs(const float3 worldPos[3], const SDFPrimitive& prim, float2 outUVs[3]) {
    float3 localPos[3];
    #pragma unroll
    for (int i = 0; i < 3; ++i) {
        float3 p = worldPos[i] - prim.position;
        p = invRotateVector(p, prim.rotation);
        p = make_float3(p.x / prim.scale.x, p.y / prim.scale.y, p.z / prim.scale.z);
        // Apply domain warps so UVs stick to canonical untwisted/unbent primitive faces
        if (prim.displacement == DISP_TWIST)      p = dispTwist(p, prim.dispParams[0]);
        else if (prim.displacement == DISP_BEND)  p = dispBend(p, prim.dispParams[0]);
        localPos[i] = p;
    }

    // For boxes, use the triangle's geometric normal in canonical local space so non-cubical
    // slabs/tall boxes pick the exact face axis and never flicker across diagonals.
    float3 refLocalN;
    if (prim.type == SDF_BOX || prim.type == SDF_ROUNDED_BOX) {
        float3 triN = cross3(localPos[1] - localPos[0], localPos[2] - localPos[0]);
        float tl = len3(triN);
        if (tl > 1e-7f) {
            refLocalN = triN * (1.0f / tl);
        } else {
            float3 c = (localPos[0] + localPos[1] + localPos[2]) * (1.0f / 3.0f);
            float3 ext = make_float3(fmaxf(prim.params[0], 1e-4f), fmaxf(prim.params[1], 1e-4f), fmaxf(prim.params[2], 1e-4f));
            refLocalN = make_float3(c.x / ext.x, c.y / ext.y, c.z / ext.z);
        }
    } else {
        refLocalN = approxLocalNormal((localPos[0] + localPos[1] + localPos[2]) * (1.0f / 3.0f), prim);
    }

    bool wrapU = false;
    bool wrapV = false;
    #pragma unroll
    for (int i = 0; i < 3; ++i) {
        float2 uv = make_float2(0.0f, 0.0f);
        switch (prim.type) {
            case SDF_SPHERE:
            case SDF_ELLIPSOID:
                uv = uvSphere(localPos[i]); wrapU = true; break;
            case SDF_BOX:
            case SDF_ROUNDED_BOX:
            case SDF_OCTOHEDRON:
                uv = uvBox(localPos[i], refLocalN); break;
            case SDF_CYLINDER:
            case SDF_ROUNDED_CYLINDER:
            case SDF_CONE:
            case SDF_ROUNDED_CONE:
            case SDF_CAPSULE:
                uv = uvCylinder(localPos[i], prim.params[0]); wrapU = true; break;
            case SDF_TORUS:
                uv = uvTorus(localPos[i], prim.params[0]); wrapU = true; wrapV = true; break;
            case SDF_HEX_PRISM:
            case SDF_TRIANGULAR_PRISM:
                uv = uvCylinder(localPos[i], prim.params[1]); wrapU = true; break;
            default:
                uv = make_float2(localPos[i].x * 0.5f + 0.5f, localPos[i].y * 0.5f + 0.5f); break;
        }
        outUVs[i] = uv;
    }

    // Only apply periodic seam wrapping on periodic axes (never on planar uvBox triangles!)
    if (wrapU || wrapV) {
        outUVs[1] = adjustUVForSeam(outUVs[1], outUVs[0], wrapU, wrapV);
        outUVs[2] = adjustUVForSeam(outUVs[2], outUVs[0], wrapU, wrapV);
        float d01 = (wrapU ? fabsf(outUVs[0].x - outUVs[1].x) : 0.0f) + (wrapV ? fabsf(outUVs[0].y - outUVs[1].y) : 0.0f);
        float d02 = (wrapU ? fabsf(outUVs[0].x - outUVs[2].x) : 0.0f) + (wrapV ? fabsf(outUVs[0].y - outUVs[2].y) : 0.0f);
        float d12 = (wrapU ? fabsf(outUVs[1].x - outUVs[2].x) : 0.0f) + (wrapV ? fabsf(outUVs[1].y - outUVs[2].y) : 0.0f);
        if (d01 > 0.5f && d02 > 0.5f && d12 < 0.5f) {
            outUVs[0] = adjustUVForSeam(outUVs[0], outUVs[1], wrapU, wrapV);
        }
    }

    #pragma unroll
    for (int i = 0; i < 3; ++i) {
        outUVs[i] = transformUV(outUVs[i], prim.uvScale, prim.uvOffset, prim.uvRotation);
    }
}

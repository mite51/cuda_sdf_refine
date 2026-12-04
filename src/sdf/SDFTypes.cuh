#pragma once

#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>

// SDF Primitive Types (compatible with CudaSDF)
enum PrimitiveType : int {
    SDF_SPHERE = 0,
    SDF_BOX,
    SDF_TORUS,
    SDF_CYLINDER,
    SDF_CAPSULE,
    SDF_CONE,
    SDF_ROUNDED_BOX,
    SDF_ROUNDED_CYLINDER,
    SDF_ROUNDED_CONE,
    SDF_ELLIPSOID,
    SDF_TRIANGULAR_PRISM,
    SDF_OCTOHEDRON,
    SDF_HEX_PRISM
};

// SDF CSG Operations
enum OperationType : int {
    SDF_UNION = 0,
    SDF_SUBTRACT,
    SDF_INTERSECT,
    SDF_UNION_BLEND,
    SDF_SUBTRACT_BLEND,
    SDF_INTERSECT_BLEND
};

// SDF Displacements
enum DisplacementType : int {
    DISP_NONE = 0,
    DISP_SINE,
    DISP_TWIST,
    DISP_BEND,
    DISP_RIPPLE // 3D micro-detail bumps / ripples for sub-voxel testing
};

// UV Mapping Modes
enum UVMode : int {
    UV_PRIMITIVE = 0,
    UV_WORLD_TRIPLANAR
};

struct alignas(16) SDFPrimitive {
    float4 rotation;      // quaternion (x,y,z,w)
    float  dispParams[4];

    float3 position;
    float  blendFactor;

    float3 scale;
    float  rounding;

    float3 color;
    float  annular;

    float  params[6];

    int    type;
    int    operation;
    int    displacement;
    int    _pad1;

    float2 uvScale;
    float2 uvOffset;
    float  uvRotation;
    int    uvMode;
    int    textureID;
    int    _pad2;
};

struct BVHNode {
    float min[3];
    float max[3];
    int   left;   // child index, or primitive index if leaf (right == -1)
    int   right;  // child index, or -1 if leaf
};

// Lightweight GPU scene descriptor passed by value into CUDA kernels
struct SDFSceneGPU {
    const SDFPrimitive* d_primitives = nullptr;
    unsigned int        numPrimitives = 0;
    unsigned int        numBVHPrimitives = 0;

    const BVHNode*      d_bvhNodes = nullptr;
    unsigned int        numBVHNodes = 0;

    float               time = 0.0f;
};

// OpenGL UBO packed primitive (matches fragment shader std140 layout)
struct GPUPrimitiveUBO {
    float info[4];    // x=type, y=op, z=disp, w=blend
    float pos[4];     // xyz=pos, w=annular
    float rot[4];     // quaternion
    float scale[4];   // xyz=scale, w=rounding
    float color[4];   // xyz=color, w=unused
    float params1[4]; // params[0..3]
    float params2[4]; // params[4..5], dispParams[0..1]
    float params3[4]; // dispParams[2..3], textureID, unused
};

// --- Host/Device Math Helpers ---

__host__ __device__ inline float3 operator+(const float3& a, const float3& b) {
    return make_float3(a.x + b.x, a.y + b.y, a.z + b.z);
}
__host__ __device__ inline float3 operator-(const float3& a, const float3& b) {
    return make_float3(a.x - b.x, a.y - b.y, a.z - b.z);
}
__host__ __device__ inline float3 operator-(const float3& a) {
    return make_float3(-a.x, -a.y, -a.z);
}
__host__ __device__ inline float3 operator*(float s, const float3& a) {
    return make_float3(s * a.x, s * a.y, s * a.z);
}
__host__ __device__ inline float3 operator*(const float3& a, float s) {
    return make_float3(s * a.x, s * a.y, s * a.z);
}
__host__ __device__ inline float2 operator+(const float2& a, const float2& b) {
    return make_float2(a.x + b.x, a.y + b.y);
}
__host__ __device__ inline float2 operator-(const float2& a, const float2& b) {
    return make_float2(a.x - b.x, a.y - b.y);
}
__host__ __device__ inline float2 operator*(const float2& a, float s) {
    return make_float2(a.x * s, a.y * s);
}
__host__ __device__ inline float2 operator*(float s, const float2& a) {
    return make_float2(a.x * s, a.y * s);
}

__host__ __device__ inline float clampf(float v, float lo, float hi) {
    return fmaxf(lo, fminf(v, hi));
}
__host__ __device__ inline float mixf(float a, float b, float t) {
    return a * (1.0f - t) + b * t;
}
__host__ __device__ inline float3 mix3(const float3& a, const float3& b, float t) {
    return make_float3(a.x * (1.0f - t) + b.x * t,
                       a.y * (1.0f - t) + b.y * t,
                       a.z * (1.0f - t) + b.z * t);
}
__host__ __device__ inline float dot3(const float3& a, const float3& b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}
__host__ __device__ inline float len2_3(const float3& a) {
    return dot3(a, a);
}
__host__ __device__ inline float len3(const float3& a) {
    return sqrtf(dot3(a, a));
}
__host__ __device__ inline float3 cross3(const float3& a, const float3& b) {
    return make_float3(
        a.y * b.z - a.z * b.y,
        a.z * b.x - a.x * b.z,
        a.x * b.y - a.y * b.x
    );
}
__host__ __device__ inline float3 normalize3(const float3& v) {
    float l = len3(v);
    if (l > 1e-8f) return v * (1.0f / l);
    return make_float3(0.0f, 1.0f, 0.0f);
}
__host__ __device__ inline float3 abs3(const float3& v) {
    return make_float3(fabsf(v.x), fabsf(v.y), fabsf(v.z));
}
__host__ __device__ inline float3 max3(const float3& a, float f) {
    return make_float3(fmaxf(a.x, f), fmaxf(a.y, f), fmaxf(a.z, f));
}
__host__ __device__ inline float3 max3(const float3& a, const float3& b) {
    return make_float3(fmaxf(a.x, b.x), fmaxf(a.y, b.y), fmaxf(a.z, b.z));
}
__host__ __device__ inline float3 min3(const float3& a, const float3& b) {
    return make_float3(fminf(a.x, b.x), fminf(a.y, b.y), fminf(a.z, b.z));
}
__host__ __device__ inline float3 clamp3(const float3& p, const float3& lo, const float3& hi) {
    return make_float3(clampf(p.x, lo.x, hi.x),
                       clampf(p.y, lo.y, hi.y),
                       clampf(p.z, lo.z, hi.z));
}
__host__ __device__ inline bool isFinite3(const float3& v) {
    return !(isnan(v.x) || isnan(v.y) || isnan(v.z) ||
             isinf(v.x) || isinf(v.y) || isinf(v.z));
}

// Quaternion Rotation
__host__ __device__ inline float3 rotateVector(const float3& v, const float4& q) {
    float3 u = make_float3(q.x, q.y, q.z);
    float s = q.w;
    return 2.0f * dot3(u, v) * u + (s * s - dot3(u, u)) * v + 2.0f * s * cross3(u, v);
}
__host__ __device__ inline float3 invRotateVector(const float3& v, const float4& q) {
    return rotateVector(v, make_float4(-q.x, -q.y, -q.z, q.w));
}

// Quaternion from axis-angle (host helper)
inline float4 quatFromAxisAngle(float ax, float ay, float az, float angleRad) {
    float l = sqrtf(ax * ax + ay * ay + az * az);
    if (l < 1e-6f) return make_float4(0, 0, 0, 1);
    float s = sinf(angleRad * 0.5f) / l;
    return make_float4(ax * s, ay * s, az * s, cosf(angleRad * 0.5f));
}

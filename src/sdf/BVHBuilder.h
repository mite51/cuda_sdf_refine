#pragma once

#include "SDFTypes.cuh"
#include <vector>
#include <algorithm>

inline SDFPrimitive makeDefaultPrimitive(int type, float3 pos, float4 rot, float3 color, int op, float blend = 0.0f) {
    SDFPrimitive p{};
    p.rotation = rot;
    p.position = pos;
    p.blendFactor = blend;
    p.scale = make_float3(1.0f, 1.0f, 1.0f);
    p.rounding = 0.0f;
    p.color = color;
    p.annular = 0.0f;
    p.type = type;
    p.operation = op;
    p.displacement = DISP_NONE;
    p.uvScale = make_float2(1.0f, 1.0f);
    p.uvOffset = make_float2(0.0f, 0.0f);
    p.uvRotation = 0.0f;
    p.uvMode = UV_PRIMITIVE;
    p.textureID = 0;
    return p;
}

inline float3 transformPointHost(float3 p, float3 pos, float4 rot, float3 scale) {
    p = make_float3(p.x * scale.x, p.y * scale.y, p.z * scale.z);
    p = rotateVector(p, rot);
    return p + pos;
}

inline void getPrimitiveAABB(const SDFPrimitive& prim, float3& minBox, float3& maxBox) {
    float padding = 0.15f + prim.rounding + prim.annular + prim.blendFactor;
    if (prim.displacement != DISP_NONE) padding += 0.65f;

    float3 dims = make_float3(1.0f, 1.0f, 1.0f);
    switch (prim.type) {
        case SDF_SPHERE:
            dims = make_float3(prim.params[0], prim.params[0], prim.params[0]);
            break;
        case SDF_BOX:
        case SDF_ROUNDED_BOX:
            dims = make_float3(prim.params[0] + prim.params[3],
                               prim.params[1] + prim.params[3],
                               prim.params[2] + prim.params[3]);
            break;
        case SDF_TORUS:
            dims = make_float3(prim.params[0] + prim.params[1],
                               prim.params[1],
                               prim.params[0] + prim.params[1]);
            break;
        case SDF_CYLINDER:
            dims = make_float3(prim.params[1], prim.params[0], prim.params[1]);
            break;
        case SDF_ROUNDED_CYLINDER:
            dims = make_float3(2.0f * prim.params[1], prim.params[0] + prim.params[2], 2.0f * prim.params[1]);
            break;
        case SDF_CAPSULE:
            dims = make_float3(prim.params[1], prim.params[0] + prim.params[1], prim.params[1]);
            break;
        case SDF_ELLIPSOID:
            dims = make_float3(prim.params[0], prim.params[1], prim.params[2]);
            break;
        case SDF_OCTOHEDRON:
            dims = make_float3(prim.params[0], prim.params[0], prim.params[0]);
            break;
        case SDF_HEX_PRISM:
        case SDF_TRIANGULAR_PRISM:
            dims = make_float3(prim.params[0] * 1.2f, prim.params[1] * 1.2f, prim.params[0] * 1.2f);
            break;
        default:
            dims = make_float3(1.5f, 1.5f, 1.5f);
            break;
    }

    dims = dims + make_float3(padding, padding, padding);
    float3 localMin = -dims;
    float3 localMax = dims;

    float3 corners[8] = {
        make_float3(localMin.x, localMin.y, localMin.z),
        make_float3(localMax.x, localMin.y, localMin.z),
        make_float3(localMin.x, localMax.y, localMin.z),
        make_float3(localMax.x, localMax.y, localMin.z),
        make_float3(localMin.x, localMin.y, localMax.z),
        make_float3(localMax.x, localMin.y, localMax.z),
        make_float3(localMin.x, localMax.y, localMax.z),
        make_float3(localMax.x, localMax.y, localMax.z)
    };

    minBox = make_float3(1e10f, 1e10f, 1e10f);
    maxBox = make_float3(-1e10f, -1e10f, -1e10f);
    for (int i = 0; i < 8; ++i) {
        float3 p = transformPointHost(corners[i], prim.position, prim.rotation, prim.scale);
        minBox = min3(minBox, p);
        maxBox = max3(maxBox, p);
    }
}

inline int buildBVHRecursive(int* primIndices, int count, const std::vector<SDFPrimitive>& primitives, std::vector<BVHNode>& nodes) {
    BVHNode node{};
    node.min[0] = node.min[1] = node.min[2] = 1e10f;
    node.max[0] = node.max[1] = node.max[2] = -1e10f;

    float3 centroid = make_float3(0, 0, 0);
    for (int i = 0; i < count; ++i) {
        float3 pMin, pMax;
        getPrimitiveAABB(primitives[primIndices[i]], pMin, pMax);
        node.min[0] = fminf(node.min[0], pMin.x);
        node.min[1] = fminf(node.min[1], pMin.y);
        node.min[2] = fminf(node.min[2], pMin.z);
        node.max[0] = fmaxf(node.max[0], pMax.x);
        node.max[1] = fmaxf(node.max[1], pMax.y);
        node.max[2] = fmaxf(node.max[2], pMax.z);
        centroid = centroid + (pMin + pMax) * 0.5f;
    }
    centroid = centroid * (1.0f / (float)count);

    if (count <= 1) {
        node.left = primIndices[0];
        node.right = -1;
        nodes.push_back(node);
        return (int)nodes.size() - 1;
    }

    int axis = 0;
    float ex = node.max[0] - node.min[0];
    float ey = node.max[1] - node.min[1];
    float ez = node.max[2] - node.min[2];
    if (ey > ex) axis = 1;
    if (ez > ey && ez > ex) axis = 2;

    float splitPos = (axis == 0) ? centroid.x : (axis == 1 ? centroid.y : centroid.z);
    int mid = 0;
    for (int i = 0; i < count; ++i) {
        float3 pMin, pMax;
        getPrimitiveAABB(primitives[primIndices[i]], pMin, pMax);
        float c = (axis == 0) ? (pMin.x + pMax.x) * 0.5f
                : (axis == 1) ? (pMin.y + pMax.y) * 0.5f
                              : (pMin.z + pMax.z) * 0.5f;
        if (c < splitPos) {
            std::swap(primIndices[i], primIndices[mid]);
            mid++;
        }
    }
    if (mid == 0 || mid == count) mid = count / 2;

    int currIdx = (int)nodes.size();
    nodes.push_back(node);
    int leftChild = buildBVHRecursive(primIndices, mid, primitives, nodes);
    int rightChild = buildBVHRecursive(primIndices + mid, count - mid, primitives, nodes);
    nodes[currIdx].left = leftChild;
    nodes[currIdx].right = rightChild;
    return currIdx;
}

inline void sortAndBuildBVH(std::vector<SDFPrimitive>& primitives, std::vector<BVHNode>& outNodes, unsigned int& outNumBVHPrims) {
    std::vector<SDFPrimitive> unions;
    std::vector<SDFPrimitive> modifiers;
    for (const auto& p : primitives) {
        if (p.operation == SDF_UNION || p.operation == SDF_UNION_BLEND) unions.push_back(p);
        else modifiers.push_back(p);
    }
    primitives.clear();
    primitives.reserve(unions.size() + modifiers.size());
    for (const auto& u : unions) primitives.push_back(u);
    for (const auto& m : modifiers) primitives.push_back(m);

    outNumBVHPrims = (unsigned int)unions.size();
    outNodes.clear();
    if (!unions.empty()) {
        std::vector<int> indices(unions.size());
        for (size_t i = 0; i < unions.size(); ++i) indices[i] = (int)i;
        buildBVHRecursive(indices.data(), (int)indices.size(), primitives, outNodes);
    }
}

inline void packPrimitivesUBO(const std::vector<SDFPrimitive>& primitives, std::vector<GPUPrimitiveUBO>& out) {
    out.resize(primitives.size());
    for (size_t i = 0; i < primitives.size(); ++i) {
        const SDFPrimitive& s = primitives[i];
        GPUPrimitiveUBO& d = out[i];
        d.info[0] = (float)s.type;
        d.info[1] = (float)s.operation;
        d.info[2] = (float)s.displacement;
        d.info[3] = s.blendFactor;

        d.pos[0] = s.position.x; d.pos[1] = s.position.y; d.pos[2] = s.position.z; d.pos[3] = s.annular;
        d.rot[0] = s.rotation.x; d.rot[1] = s.rotation.y; d.rot[2] = s.rotation.z; d.rot[3] = s.rotation.w;
        d.scale[0] = s.scale.x;  d.scale[1] = s.scale.y;  d.scale[2] = s.scale.z;  d.scale[3] = s.rounding;
        d.color[0] = s.color.x;  d.color[1] = s.color.y;  d.color[2] = s.color.z;  d.color[3] = 0.0f;

        d.params1[0] = s.params[0]; d.params1[1] = s.params[1]; d.params1[2] = s.params[2]; d.params1[3] = s.params[3];
        d.params2[0] = s.params[4]; d.params2[1] = s.params[5]; d.params2[2] = s.dispParams[0]; d.params2[3] = s.dispParams[1];
        d.params3[0] = s.dispParams[2]; d.params3[1] = s.dispParams[3]; d.params3[2] = (float)s.textureID; d.params3[3] = 0.0f;
    }
}

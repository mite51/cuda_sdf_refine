#pragma once

inline const char* kMeshVertexShader = R"(
#version 330 core
layout (location = 0) in vec4 aPos;
layout (location = 1) in vec4 aNormal;
layout (location = 2) in vec4 aColor;
layout (location = 3) in vec2 aTexCoord;
layout (location = 4) in float aPrimitiveID;

uniform mat4 model;
uniform mat4 view;
uniform mat4 projection;

out vec3 FragPos;
out vec3 FragPosWorld;
out vec3 Normal;
out vec4 VertColor;
out vec2 TexCoord;
flat out int PrimitiveID;

void main() {
    vec4 wp = model * vec4(aPos.xyz, 1.0);
    gl_Position = projection * view * wp;
    FragPos = aPos.xyz;
    FragPosWorld = wp.xyz;
    mat3 normalMat = transpose(inverse(mat3(model)));
    Normal = normalize(normalMat * aNormal.xyz);
    VertColor = aColor;
    TexCoord = aTexCoord;
    PrimitiveID = int(aPrimitiveID + 0.5);
}
)";

inline const char* kMeshFragmentShader = R"(
#version 330 core
out vec4 FragColor;

in vec3 FragPos;
in vec3 FragPosWorld;
in vec3 Normal;
in vec4 VertColor;
in vec2 TexCoord;
flat in int PrimitiveID;

uniform float time;
uniform vec3 cameraPos;
uniform samplerBuffer bvhNodes;
uniform sampler2DArray textureArray;
uniform int uRenderMode;      // 0 = SDF Color, 1 = Texture Array, 2 = Error Heatmap, 3 = Normals, 4 = Feature Overlay, 5 = Wireframe Solid Color
uniform float uHeatmapMaxErr; // Full-red error threshold for heatmap
uniform int uNumBVHPrimitives;
uniform int uNumTotalPrimitives;
uniform int uNumBVHNodes;
uniform vec3 uWireColor;

struct Primitive {
    vec4 info;    // x=type, y=op, z=disp, w=blend
    vec4 pos;     // xyz=pos, w=annular
    vec4 rot;     // quaternion
    vec4 scale;   // xyz=scale, w=rounding
    vec4 color;   // xyz=color
    vec4 params1; // params[0..3]
    vec4 params2; // params[4..5], dispParams[0..1]
    vec4 params3; // dispParams[2..3], textureID, unused
};

layout (std140) uniform Primitives {
    Primitive primitives[64];
};

vec3 rotateVector(vec3 v, vec4 q) {
    vec3 u = q.xyz;
    float s = q.w;
    return 2.0 * dot(u, v) * u + (s * s - dot(u, u)) * v + 2.0 * s * cross(u, v);
}
vec3 invRotateVector(vec3 v, vec4 q) {
    return rotateVector(v, vec4(-q.x, -q.y, -q.z, q.w));
}

float sdSphere(vec3 p, float r) { return length(p) - r; }
float sdBox(vec3 p, vec3 b) {
    vec3 q = abs(p) - b;
    return length(max(q, 0.0)) + min(max(q.x, max(q.y, q.z)), 0.0);
}
float sdRoundedBox(vec3 p, vec3 b, float r) {
    vec3 q = abs(p) - b;
    return length(max(q, 0.0)) + min(max(q.x, max(q.y, q.z)), 0.0) - r;
}
float sdTorus(vec3 p, float r1, float r2) {
    vec2 q = vec2(length(p.xz) - r1, p.y);
    return length(q) - r2;
}
float sdCylinder(vec3 p, float h, float r) {
    vec2 d = abs(vec2(length(p.xz), p.y)) - vec2(r, h);
    return min(max(d.x, d.y), 0.0) + length(max(d, 0.0));
}
float sdCapsule(vec3 p, float h, float r) {
    p.y -= clamp(p.y, 0.0, h);
    return length(p) - r;
}
float sdEllipsoid(vec3 p, vec3 r) {
    float k0 = length(p / r);
    float k1 = length(p / (r * r));
    return k0 * (k0 - 1.0) / max(k1, 1e-6);
}
float sdOctahedron(vec3 p, float s) {
    p = abs(p);
    return (p.x + p.y + p.z - s) * 0.57735027;
}
float sdTriPrism(vec3 p, vec2 h) {
    vec3 q = abs(p);
    return max(q.z - h.y, max(q.x * 0.866025 + p.y * 0.5, -p.y) - h.x * 0.5);
}
float sdRoundedCone(vec3 p, float h, float r1, float r2) {
    vec2 q = vec2(length(p.xz), p.y);
    float b = (r1 - r2) / h;
    float a = sqrt(max(0.0, 1.0 - b * b));
    float k = dot(q, vec2(-b, a));
    if (k < 0.0) return length(q) - r1;
    if (k > a * h) return length(q - vec2(0.0, h)) - r2;
    return dot(q, vec2(a, b)) - r1;
}
float sdRoundedCylinder(vec3 p, float h, float r1, float r2) {
    vec2 d = vec2(length(p.xz) - 2.0 * r1 + r2, abs(p.y) - h);
    return min(max(d.x, d.y), 0.0) + length(max(d, 0.0)) - r2;
}
float sdHexPrism(vec3 p, vec2 h) {
    const vec3 k = vec3(-0.8660254, 0.5, 0.57735027);
    p = abs(p);
    p.xz -= 2.0 * min(dot(k.xy, p.xz), 0.0) * k.xy;
    vec2 d = vec2(
        length(p.xz - vec2(clamp(p.x, -k.z * h.x, k.z * h.x), h.x)) * sign(p.z - h.x),
        p.y - h.y
    );
    return min(max(d.x, d.y), 0.0) + length(max(d, 0.0));
}

vec3 dispTwist(vec3 p, float k) {
    float c = cos(k * p.y), s = sin(k * p.y);
    return vec3(c * p.x - s * p.z, p.y, s * p.x + c * p.z);
}
vec3 dispBend(vec3 p, float k) {
    float c = cos(k * p.x), s = sin(k * p.x);
    return vec3(c * p.x - s * p.y, s * p.x + c * p.y, p.z);
}

float evalPrim(Primitive prim, vec3 p_world) {
    int type = int(prim.info.x + 0.5);
    int dispType = int(prim.info.z + 0.5);
    vec3 p = invRotateVector(p_world - prim.pos.xyz, prim.rot) / prim.scale.xyz;

    float extraDisp = 0.0;
    if (dispType == 2) p = dispTwist(p, prim.params2.z);
    else if (dispType == 3) p = dispBend(p, prim.params2.z);
    else if (dispType == 1) p.y += sin(p.x * prim.params2.z + time) * prim.params2.w;
    else if (dispType == 4) {
        float freq = prim.params2.z;
        float amp  = prim.params2.w;
        extraDisp  = sin(p.x * freq) * sin(p.y * freq) * sin(p.z * freq) * amp;
    }

    float dp = 1e10;
    if (type == 0) dp = sdSphere(p, prim.params1.x);
    else if (type == 1) dp = sdBox(p, prim.params1.xyz);
    else if (type == 2) dp = sdTorus(p, prim.params1.x, prim.params1.y);
    else if (type == 3) dp = sdCylinder(p, prim.params1.x, prim.params1.y);
    else if (type == 4) dp = sdCapsule(p, prim.params1.x, prim.params1.y);
    else if (type == 6) dp = sdRoundedBox(p, prim.params1.xyz, prim.params1.w);
    else if (type == 7) dp = sdRoundedCylinder(p, prim.params1.x, prim.params1.y, prim.params1.z);
    else if (type == 8) dp = sdRoundedCone(p, prim.params1.x, prim.params1.y, prim.params1.z);
    else if (type == 9) dp = sdEllipsoid(p, prim.params1.xyz);
    else if (type == 10) dp = sdTriPrism(p, prim.params1.xy);
    else if (type == 11) dp = sdOctahedron(p, prim.params1.x);
    else if (type == 12) dp = sdHexPrism(p, prim.params1.xy);

    dp += extraDisp;
    dp *= min(prim.scale.x, min(prim.scale.y, prim.scale.z));
    if (prim.pos.w > 0.0) dp = abs(dp) - prim.pos.w;
    if (prim.scale.w > 0.0) dp -= prim.scale.w;
    return dp;
}

void combinePrim(Primitive prim, float dp, inout float d, inout vec3 color) {
    int op = int(prim.info.y + 0.5);
    float blend = max(prim.info.w, 1e-5);
    if (d > 1e9) {
        d = dp;
        color = prim.color.rgb;
        return;
    }
    if (op == 0) {
        if (dp < d) { d = dp; color = prim.color.rgb; }
    } else if (op == 1) {
        float prev = d;
        d = max(d, -dp);
        if (d > prev) color = prim.color.rgb;
    } else if (op == 2) {
        if (dp > d) { d = dp; color = prim.color.rgb; }
    } else if (op == 3) {
        float h = clamp(0.5 + 0.5 * (d - dp) / blend, 0.0, 1.0);
        d = mix(d, dp, h) - blend * h * (1.0 - h);
        color = mix(color, prim.color.rgb, h);
    } else if (op == 4) {
        float h = clamp(0.5 - 0.5 * (d + dp) / blend, 0.0, 1.0);
        d = mix(d, -dp, h) + blend * h * (1.0 - h);
        color = mix(color, prim.color.rgb, h);
    } else if (op == 5) {
        float h = clamp(0.5 - 0.5 * (d - dp) / blend, 0.0, 1.0);
        d = mix(d, dp, h) + blend * h * (1.0 - h);
        color = mix(color, prim.color.rgb, h);
    }
}

void evalSceneSDF(vec3 p_world, out float outDist, out vec3 outColor) {
    float d = 1e10;
    vec3 color = vec3(0.8);

    if (uNumBVHNodes > 0) {
        int stack[64];
        int sp = 0;
        stack[sp++] = 0;
        int iter = 0;
        while (sp > 0 && iter < 256) {
            iter++;
            int idx = stack[--sp];
            vec4 d0 = texelFetch(bvhNodes, idx * 2);
            vec4 d1 = texelFetch(bvhNodes, idx * 2 + 1);
            vec3 bmin = d0.xyz;
            vec3 bmax = vec3(d0.w, d1.xy);
            int left = floatBitsToInt(d1.z);
            int right = floatBitsToInt(d1.w);

            vec3 q = max(max(bmin - p_world, p_world - bmax), vec3(0.0));
            if (d < 1e9 && length(q) > abs(d) + 0.05) continue;

            if (right == -1) {
                Primitive prim = primitives[left];
                float dp = evalPrim(prim, p_world);
                combinePrim(prim, dp, d, color);
            } else {
                stack[sp++] = right;
                stack[sp++] = left;
            }
        }
    }

    for (int i = uNumBVHPrimitives; i < uNumTotalPrimitives; ++i) {
        Primitive prim = primitives[i];
        float dp = evalPrim(prim, p_world);
        combinePrim(prim, dp, d, color);
    }

    outDist = d;
    outColor = color;
}

vec3 heatmapColor(float t) {
    t = clamp(t, 0.0, 1.0);
    // Blue -> Cyan -> Green -> Yellow -> Red
    vec3 c0 = vec3(0.08, 0.20, 0.65);
    vec3 c1 = vec3(0.05, 0.72, 0.85);
    vec3 c2 = vec3(0.15, 0.82, 0.25);
    vec3 c3 = vec3(0.98, 0.85, 0.10);
    vec3 c4 = vec3(0.95, 0.12, 0.10);
    if (t < 0.25) return mix(c0, c1, t * 4.0);
    if (t < 0.50) return mix(c1, c2, (t - 0.25) * 4.0);
    if (t < 0.75) return mix(c2, c3, (t - 0.50) * 4.0);
    return mix(c3, c4, (t - 0.75) * 4.0);
}

void main() {
    if (uRenderMode == 5) {
        FragColor = vec4(uWireColor, 1.0);
        return;
    }

    vec3 N = normalize(Normal);
    vec3 V = normalize(cameraPos - FragPosWorld);
    vec3 L1 = normalize(vec3(0.7, 0.9, 0.6));
    vec3 L2 = normalize(vec3(-0.6, -0.3, -0.8));

    float diff = max(dot(N, L1), 0.0) * 0.78 + max(dot(N, L2), 0.0) * 0.22 + 0.18;
    vec3 H = normalize(L1 + V);
    float spec = pow(max(dot(N, H), 0.0), 32.0) * 0.22;

    vec3 baseColor = VertColor.rgb;
    if (uRenderMode == 0) {
        float d; vec3 sdfCol;
        evalSceneSDF(FragPos, d, sdfCol);
        baseColor = sdfCol;
        FragColor = vec4(baseColor * diff + vec3(spec), 1.0);
    } else if (uRenderMode == 1) {
        int pid = clamp(PrimitiveID, 0, max(uNumTotalPrimitives - 1, 0));
        int layer = int(primitives[pid].params3.z + 0.5);
        vec3 texCol = texture(textureArray, vec3(TexCoord, float(layer))).rgb;
        FragColor = vec4(texCol * diff + vec3(spec * 0.5), 1.0);
    } else if (uRenderMode == 2) {
        float d; vec3 sdfCol;
        evalSceneSDF(FragPos, d, sdfCol);
        float errNorm = abs(d) / max(uHeatmapMaxErr, 1e-6);
        vec3 hm = heatmapColor(errNorm);
        FragColor = vec4(hm * (0.45 + 0.55 * diff), 1.0);
    } else if (uRenderMode == 3) {
        FragColor = vec4(N * 0.5 + 0.5, 1.0);
    } else {
        // Feature overlay (encoded in VertColor during export)
        FragColor = vec4(VertColor.rgb * diff + vec3(spec * 0.3), 1.0);
    }
}
)";

#pragma once

#include "sdf/BVHBuilder.h"
#include <vector>
#include <string>
#include <cmath>

enum class TestScene : int {
    SharpCSG = 0,
    MicroBumpsOnFlat,
    TwistedMultiMat,
    ThinTorusCutouts,
    COUNT
};

inline const char* getSceneName(TestScene s) {
    switch (s) {
        case TestScene::SharpCSG:         return "1. Sharp CSG (Box - Sphere + Cyl + Seam)";
        case TestScene::MicroBumpsOnFlat: return "2. Sub-Voxel Micro-Detail on Flat Box";
        case TestScene::TwistedMultiMat:  return "3. Twisted Multi-Material + Blend";
        case TestScene::ThinTorusCutouts: return "4. Thin Torus + Sharp Cutouts";
        default:                          return "Unknown";
    }
}

inline void buildTestScene(TestScene scene, std::vector<SDFPrimitive>& outPrims, float3& outMin, float3& outMax, float time = 0.0f) {
    outPrims.clear();
    outMin = make_float3(-1.35f, -1.35f, -1.35f);
    outMax = make_float3( 1.35f,  1.35f,  1.35f);
    float4 idQ = make_float4(0, 0, 0, 1);

    if (scene == TestScene::SharpCSG) {
        // Main box (sharp 90-degree edges, flat faces that should stay sparse!)
        SDFPrimitive box = makeDefaultPrimitive(SDF_BOX, make_float3(0, 0, 0), idQ, make_float3(0.75f, 0.78f, 0.82f), SDF_UNION);
        box.params[0] = 0.72f; box.params[1] = 0.72f; box.params[2] = 0.72f;
        box.textureID = 0;
        outPrims.push_back(box);

        // Rotating sharp hex prism on top (fine feature + crisp material seam)
        SDFPrimitive hex = makeDefaultPrimitive(
            SDF_HEX_PRISM,
            make_float3(0.0f, 0.72f + 0.06f * sinf(time * 1.4f), 0.0f),
            quatFromAxisAngle(0, 1, 0, time * 0.65f),
            make_float3(0.92f, 0.55f, 0.22f),
            SDF_UNION
        );
        hex.params[0] = 0.34f; hex.params[1] = 0.25f;
        hex.textureID = 1;
        outPrims.push_back(hex);

        // Tiny sub-voxel sphere boss gliding along the flat side face
        SDFPrimitive tinyBoss = makeDefaultPrimitive(
            SDF_SPHERE,
            make_float3(-0.72f, 0.15f + 0.28f * sinf(time * 1.1f), 0.18f * cosf(time * 0.85f)),
            idQ,
            make_float3(0.25f, 0.85f, 0.45f),
            SDF_UNION
        );
        tinyBoss.params[0] = 0.16f;
        tinyBoss.textureID = 2;
        outPrims.push_back(tinyBoss);

        // Subtracted corner sphere carving smoothly across the corner
        float sc = 0.14f * sinf(time * 0.9f);
        SDFPrimitive cutSphere = makeDefaultPrimitive(
            SDF_SPHERE,
            make_float3(0.55f + sc, 0.45f - sc * 0.6f, 0.55f + 0.10f * cosf(time * 0.9f)),
            idQ,
            make_float3(0.22f, 0.52f, 0.92f),
            SDF_SUBTRACT
        );
        cutSphere.params[0] = 0.52f;
        cutSphere.textureID = 3;
        outPrims.push_back(cutSphere);

        // Subtracted cylinder hole drifting slightly
        SDFPrimitive cutCyl = makeDefaultPrimitive(
            SDF_CYLINDER,
            make_float3(-0.18f + 0.12f * sinf(time * 0.7f), -0.18f + 0.10f * cosf(time * 0.7f), 0.0f),
            quatFromAxisAngle(1, 0, 0, 1.5707963f),
            make_float3(0.88f, 0.28f, 0.35f),
            SDF_SUBTRACT
        );
        cutCyl.params[0] = 1.1f; cutCyl.params[1] = 0.26f;
        cutCyl.textureID = 4;
        outPrims.push_back(cutCyl);
    }
    else if (scene == TestScene::MicroBumpsOnFlat) {
        // Large flat slab with sharp edges
        SDFPrimitive slab = makeDefaultPrimitive(SDF_BOX, make_float3(0, -0.15f, 0), idQ, make_float3(0.72f, 0.76f, 0.82f), SDF_UNION);
        slab.params[0] = 0.95f; slab.params[1] = 0.35f; slab.params[2] = 0.95f;
        slab.textureID = 0;
        outPrims.push_back(slab);

        // High-frequency rippled sphere gliding across the flat top (watch triangles follow detail!)
        SDFPrimitive rippled = makeDefaultPrimitive(
            SDF_SPHERE,
            make_float3(-0.35f + 0.24f * sinf(time * 0.85f), 0.36f + 0.05f * cosf(time * 1.3f), 0.25f * cosf(time * 0.65f)),
            quatFromAxisAngle(0, 1, 0, time * 0.5f),
            make_float3(0.95f, 0.45f, 0.20f),
            SDF_UNION_BLEND, 0.06f
        );
        rippled.params[0] = 0.34f;
        rippled.displacement = DISP_RIPPLE;
        rippled.dispParams[0] = 28.0f;
        rippled.dispParams[1] = 0.035f;
        rippled.textureID = 1;
        outPrims.push_back(rippled);

        // Small crisp cylinder bobbing up and down on the flat face
        SDFPrimitive pin1 = makeDefaultPrimitive(
            SDF_CYLINDER,
            make_float3(0.45f, 0.24f + 0.09f * sinf(time * 1.5f), -0.35f),
            idQ,
            make_float3(0.25f, 0.80f, 0.40f),
            SDF_UNION
        );
        pin1.params[0] = 0.22f; pin1.params[1] = 0.14f;
        pin1.textureID = 2;
        outPrims.push_back(pin1);

        // Subtracted dimple sweeping along the slab
        SDFPrimitive dimple = makeDefaultPrimitive(
            SDF_SPHERE,
            make_float3(0.38f + 0.16f * cosf(time * 1.0f), 0.22f, 0.40f + 0.14f * sinf(time * 1.0f)),
            idQ,
            make_float3(0.25f, 0.48f, 0.95f),
            SDF_SUBTRACT
        );
        dimple.params[0] = 0.20f;
        dimple.textureID = 3;
        outPrims.push_back(dimple);
    }
    else if (scene == TestScene::TwistedMultiMat) {
        SDFPrimitive twistedBox = makeDefaultPrimitive(
            SDF_ROUNDED_BOX,
            make_float3(0, 0, 0),
            quatFromAxisAngle(0, 1, 0, time * 0.35f),
            make_float3(0.88f, 0.62f, 0.25f),
            SDF_UNION
        );
        twistedBox.params[0] = 0.42f; twistedBox.params[1] = 0.85f; twistedBox.params[2] = 0.42f; twistedBox.params[3] = 0.05f;
        twistedBox.displacement = DISP_TWIST;
        twistedBox.dispParams[0] = 1.2f + 0.7f * sinf(time * 0.9f);
        twistedBox.textureID = 0;
        outPrims.push_back(twistedBox);

        SDFPrimitive torus = makeDefaultPrimitive(
            SDF_TORUS,
            make_float3(0, 0.12f * sinf(time * 1.1f), 0),
            quatFromAxisAngle(1, 0, 1, 0.75f + 0.45f * sinf(time * 0.7f)),
            make_float3(0.25f, 0.70f, 0.92f),
            SDF_UNION_BLEND, 0.10f
        );
        torus.params[0] = 0.72f; torus.params[1] = 0.16f;
        torus.textureID = 1;
        outPrims.push_back(torus);

        float angle = time * 0.8f;
        SDFPrimitive cutBox = makeDefaultPrimitive(
            SDF_BOX,
            make_float3(0.45f * cosf(angle), 0.15f * sinf(time * 1.2f), 0.45f * sinf(angle)),
            quatFromAxisAngle(0, 1, 0, -angle + 0.4f),
            make_float3(0.90f, 0.25f, 0.40f),
            SDF_SUBTRACT
        );
        cutBox.params[0] = 0.30f; cutBox.params[1] = 0.35f; cutBox.params[2] = 0.30f;
        cutBox.textureID = 2;
        outPrims.push_back(cutBox);
    }
    else { // ThinTorusCutouts
        SDFPrimitive torus = makeDefaultPrimitive(
            SDF_TORUS,
            make_float3(0, 0, 0),
            quatFromAxisAngle(1, 0, 0, 0.55f + 0.35f * sinf(time * 0.75f)),
            make_float3(0.32f, 0.78f, 0.72f),
            SDF_UNION
        );
        torus.params[0] = 0.75f; torus.params[1] = 0.22f;
        torus.textureID = 0;
        outPrims.push_back(torus);

        SDFPrimitive oct = makeDefaultPrimitive(
            SDF_OCTOHEDRON,
            make_float3(0, 0, 0),
            quatFromAxisAngle(0, 1, 0, time * 0.8f),
            make_float3(0.92f, 0.72f, 0.22f),
            SDF_UNION
        );
        oct.params[0] = 0.52f;
        oct.textureID = 1;
        outPrims.push_back(oct);

        SDFPrimitive cut = makeDefaultPrimitive(
            SDF_BOX,
            make_float3(0.14f * sinf(time * 1.0f), 0.18f + 0.16f * cosf(time * 1.1f), 0),
            quatFromAxisAngle(0, 0, 1, 0.25f * sinf(time * 0.9f)),
            make_float3(0.85f, 0.28f, 0.38f),
            SDF_SUBTRACT
        );
        cut.params[0] = 0.22f; cut.params[1] = 0.40f; cut.params[2] = 0.22f;
        cut.textureID = 2;
        outPrims.push_back(cut);
    }
}

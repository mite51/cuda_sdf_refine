#include <glad/glad.h>
#include <GLFW/glfw3.h>
#include <cuda_runtime.h>
#include <cuda_gl_interop.h>

#include "imgui.h"
#include "imgui_impl_glfw.h"
#include "imgui_impl_opengl3.h"

#define STB_IMAGE_IMPLEMENTATION
#include "stb/stb_image.h"

#include "Camera.h"
#include "Shaders.h"
#include "Scenes.h"
#include "mesh/AdaptiveSDFEngine.h"

#include <iostream>
#include <vector>
#include <string>
#include <cmath>
#include <iomanip>

// Global UI & camera state
static Camera g_camera;
static bool   g_leftDrag = false;
static bool   g_midDrag = false;
static bool   g_rightDrag = false;
static double g_lastX = 0.0, g_lastY = 0.0;

static void mouseButtonCallback(GLFWwindow* win, int button, int action, int mods) {
    if (ImGui::GetIO().WantCaptureMouse) return;
    double x, y;
    glfwGetCursorPos(win, &x, &y);
    g_lastX = x; g_lastY = y;
    bool down = (action == GLFW_PRESS);
    if (button == GLFW_MOUSE_BUTTON_LEFT)   g_leftDrag = down;
    if (button == GLFW_MOUSE_BUTTON_MIDDLE) g_midDrag = down;
    if (button == GLFW_MOUSE_BUTTON_RIGHT)  g_rightDrag = down;
}

static void cursorPosCallback(GLFWwindow* win, double x, double y) {
    if (ImGui::GetIO().WantCaptureMouse) return;
    float dx = (float)(x - g_lastX);
    float dy = (float)(y - g_lastY);
    g_lastX = x; g_lastY = y;

    if (g_camera.freeMode) {
        if (g_rightDrag || g_leftDrag) g_camera.ProcessFreeLook(dx, dy);
    } else {
        if (g_leftDrag) g_camera.Orbit(dx, dy);
        if (g_midDrag || g_rightDrag) g_camera.Pan(dx, dy);
    }
}

static void scrollCallback(GLFWwindow* win, double xoff, double yoff) {
    if (ImGui::GetIO().WantCaptureMouse) return;
    if (!g_camera.freeMode) g_camera.Zoom((float)yoff);
}

static GLuint compileShader(GLenum type, const char* src) {
    GLuint s = glCreateShader(type);
    glShaderSource(s, 1, &src, nullptr);
    glCompileShader(s);
    GLint ok = 0;
    glGetShaderiv(s, GL_COMPILE_STATUS, &ok);
    if (!ok) {
        char log[2048];
        glGetShaderInfoLog(s, sizeof(log), nullptr, log);
        std::cerr << "Shader compile error:\n" << log << std::endl;
    }
    return s;
}

static GLuint createShaderProgram(const char* vs, const char* fs) {
    GLuint v = compileShader(GL_VERTEX_SHADER, vs);
    GLuint f = compileShader(GL_FRAGMENT_SHADER, fs);
    GLuint p = glCreateProgram();
    glAttachShader(p, v);
    glAttachShader(p, f);
    glLinkProgram(p);
    GLint ok = 0;
    glGetProgramiv(p, GL_LINK_STATUS, &ok);
    if (!ok) {
        char log[2048];
        glGetProgramInfoLog(p, sizeof(log), nullptr, log);
        std::cerr << "Shader link error:\n" << log << std::endl;
    }
    glDeleteShader(v);
    glDeleteShader(f);
    return p;
}

static void buildPerspective(float out[16], float fovRad, float aspect, float zNear, float zFar) {
    float f = 1.0f / tanf(fovRad * 0.5f);
    for (int i = 0; i < 16; ++i) out[i] = 0.0f;
    out[0] = f / aspect;
    out[5] = f;
    out[10] = (zFar + zNear) / (zNear - zFar);
    out[11] = -1.0f;
    out[14] = (2.0f * zFar * zNear) / (zNear - zFar);
}

static GLuint loadTextureArray(const std::vector<std::string>& paths) {
    int w = 0, h = 0, c = 0;
    unsigned char* first = nullptr;
    for (const auto& p : paths) {
        first = stbi_load(p.c_str(), &w, &h, &c, 4);
        if (first) break;
    }
    if (!first) return 0;

    GLuint tex = 0;
    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D_ARRAY, tex);
    glTexImage3D(GL_TEXTURE_2D_ARRAY, 0, GL_RGBA8, w, h, (GLsizei)paths.size(), 0, GL_RGBA, GL_UNSIGNED_BYTE, nullptr);
    glTexParameteri(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_MIN_FILTER, GL_LINEAR_MIPMAP_LINEAR);
    glTexParameteri(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_WRAP_S, GL_REPEAT);
    glTexParameteri(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_WRAP_T, GL_REPEAT);
    stbi_image_free(first);

    for (size_t i = 0; i < paths.size(); ++i) {
        int lw, lh, lc;
        unsigned char* data = stbi_load(paths[i].c_str(), &lw, &lh, &lc, 4);
        if (data && lw == w && lh == h) {
            glTexSubImage3D(GL_TEXTURE_2D_ARRAY, 0, 0, 0, (GLint)i, w, h, 1, GL_RGBA, GL_UNSIGNED_BYTE, data);
        }
        if (data) stbi_image_free(data);
    }
    glGenerateMipmap(GL_TEXTURE_2D_ARRAY);
    return tex;
}

static int runHeadlessBenchmark(TestScene sceneId, int coarseRes, float errThresh, int maxRounds) {
    std::cout << "=== SDFRefine Headless CUDA Benchmark ===\n";
    std::cout << "Scene: " << getSceneName(sceneId) << "\n";

    AdaptiveSDFEngine engine;
    const int kMaxTris = 600000;
    const int kMaxVerts = 350000;
    engine.AllocateMeshBuffers(kMaxVerts, kMaxTris);

    std::vector<SDFPrimitive> prims;
    float3 bmin, bmax;
    buildTestScene(sceneId, prims, bmin, bmax);
    engine.SetScene(prims, bmin, bmax);

    RenderBuffersGPU dummyBufs{};
    dummyBufs.maxRenderVerts = kMaxTris * 3;
    cudaMalloc(&dummyBufs.d_vertices, dummyBufs.maxRenderVerts * sizeof(float4));
    cudaMalloc(&dummyBufs.d_normals,  dummyBufs.maxRenderVerts * sizeof(float4));
    cudaMalloc(&dummyBufs.d_colors,   dummyBufs.maxRenderVerts * sizeof(float4));
    cudaMalloc(&dummyBufs.d_uvs,      dummyBufs.maxRenderVerts * sizeof(float2));
    cudaMalloc(&dummyBufs.d_primIDs,  dummyBufs.maxRenderVerts * sizeof(float));

    RefinementParams params{};
    params.coarseGridRes = coarseRes;
    params.errorThreshold = errThresh;
    params.maxRounds = maxRounds;

    auto results = engine.RunABBenchmark(0.0f, params, dummyBufs);
    std::cout << std::left << std::setw(32) << "Method"
              << std::right << std::setw(8) << "Grid"
              << std::setw(10) << "Tris"
              << std::setw(12) << "MaxErr"
              << std::setw(12) << "RMSErr"
              << std::setw(10) << "MinAng"
              << std::setw(9) << "Slivers"
              << std::setw(10) << "Time(ms)"
              << std::setw(8) << "TopoErr" << "\n";
    std::cout << std::string(111, '-') << "\n";
    for (const auto& r : results) {
        std::cout << std::left << std::setw(32) << r.label
                  << std::right << std::setw(8) << r.coarseRes
                  << std::setw(10) << r.numTris
                  << std::setw(12) << std::fixed << std::setprecision(6) << r.maxErr
                  << std::setw(12) << r.rmsErr
                  << std::setw(10) << std::setprecision(2) << r.minAngle
                  << std::setw(9) << r.slivers
                  << std::setw(10) << r.totalMs
                  << std::setw(8) << r.integrityErrors << "\n";
    }

    cudaFree(dummyBufs.d_vertices);
    cudaFree(dummyBufs.d_normals);
    cudaFree(dummyBufs.d_colors);
    cudaFree(dummyBufs.d_uvs);
    cudaFree(dummyBufs.d_primIDs);
    return 0;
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
    int gridRes, int optSteps, float lambdaDev, FlexiResult& outRes);

static int runFlexiComparison() {
    std::cout << "=== SDFRefine vs FlexiCubes (RTX 4090 Ground-Truth Comparison) ===\n";

    AdaptiveSDFEngine engine;
    const int kMaxTris = 600000;
    const int kMaxVerts = 350000;
    engine.AllocateMeshBuffers(kMaxVerts, kMaxTris);

    RenderBuffersGPU dummyBufs{};
    dummyBufs.maxRenderVerts = kMaxTris * 3;
    cudaMalloc(&dummyBufs.d_vertices, dummyBufs.maxRenderVerts * sizeof(float4));
    cudaMalloc(&dummyBufs.d_normals,  dummyBufs.maxRenderVerts * sizeof(float4));
    cudaMalloc(&dummyBufs.d_colors,   dummyBufs.maxRenderVerts * sizeof(float4));
    cudaMalloc(&dummyBufs.d_uvs,      dummyBufs.maxRenderVerts * sizeof(float2));
    cudaMalloc(&dummyBufs.d_primIDs,  dummyBufs.maxRenderVerts * sizeof(float));

    for (int sc = 0; sc < (int)TestScene::COUNT; ++sc) {
        TestScene sceneId = (TestScene)sc;
        std::cout << "\nScene: " << getSceneName(sceneId) << "\n";
        std::cout << std::left << std::setw(36) << "Method"
                  << std::right << std::setw(6) << "Grid"
                  << std::setw(9) << "Tris"
                  << std::setw(11) << "MaxErr"
                  << std::setw(11) << "RMSErr"
                  << std::setw(9) << "MinAng"
                  << std::setw(9) << "Slivers"
                  << std::setw(11) << "Time(ms)" << "\n";
        std::cout << std::string(102, '-') << "\n";

        std::vector<SDFPrimitive> prims;
        float3 bmin, bmax;
        buildTestScene(sceneId, prims, bmin, bmax, 0.0f);
        engine.SetScene(prims, bmin, bmax);

        // Upload scene copy for FlexiCubes kernels
        std::vector<SDFPrimitive> sortedPrims = prims;
        std::vector<BVHNode> bvh;
        unsigned int numBVHPrims = 0;
        sortAndBuildBVH(sortedPrims, bvh, numBVHPrims);

        SDFPrimitive* d_prims = nullptr;
        BVHNode* d_bvh = nullptr;
        cudaMalloc(&d_prims, sortedPrims.size() * sizeof(SDFPrimitive));
        cudaMemcpy(d_prims, sortedPrims.data(), sortedPrims.size() * sizeof(SDFPrimitive), cudaMemcpyHostToDevice);
        if (!bvh.empty()) {
            cudaMalloc(&d_bvh, bvh.size() * sizeof(BVHNode));
            cudaMemcpy(d_bvh, bvh.data(), bvh.size() * sizeof(BVHNode), cudaMemcpyHostToDevice);
        }
        SDFSceneGPU gpuScene{};
        gpuScene.d_primitives = d_prims;
        gpuScene.numPrimitives = (unsigned int)sortedPrims.size();
        gpuScene.numBVHPrimitives = numBVHPrims;
        gpuScene.d_bvhNodes = d_bvh;
        gpuScene.numBVHNodes = (unsigned int)bvh.size();
        gpuScene.time = 0.0f;

        auto printRow = [](const std::string& name, int grid, int tris, float maxE, float rmsE, float minA, int sliv, float ms) {
            std::cout << std::left << std::setw(36) << name
                      << std::right << std::setw(6) << grid
                      << std::setw(9) << tris
                      << std::setw(11) << std::fixed << std::setprecision(6) << maxE
                      << std::setw(11) << rmsE
                      << std::setw(9) << std::setprecision(2) << minA
                      << std::setw(9) << sliv
                      << std::setw(11) << ms << "\n";
        };

        // Warmup once on first scene
        if (sc == 0) {
            RefinementParams wp{};
            engine.Rebuild(0.0f, wp, dummyBufs, false);
            FlexiResult wr{};
            runFlexiCubesCase(gpuScene, bmin, bmax, 32, 0, 0.01f, wr);
        }

        // 1. FlexiCubes Unoptimized (Default weights, single forward pass)
        for (int res : {32, 64, 96}) {
            FlexiResult r{};
            runFlexiCubesCase(gpuScene, bmin, bmax, res, 0, 0.01f, r);
            printRow("FlexiCubes Forward (0 opt steps)", r.gridRes, r.numTris, r.maxErr, r.rmsErr, r.minAngle, r.slivers, r.timeMs);
        }

        // 2. FlexiCubes Optimized (200 Adam steps + L_dev + optimal gamma diagonal)
        for (int res : {32, 48, 64}) {
            FlexiResult r{};
            runFlexiCubesCase(gpuScene, bmin, bmax, res, 200, 0.005f, r);
            printRow("FlexiCubes Optimized (200 Adam)", r.gridRes, r.numTris, r.maxErr, r.rmsErr, r.minAngle, r.slivers, r.timeMs);
        }

        // 3. SDFRefine v0.2 vs v0.3 (+20 Flexi-GN Polish)
        struct Case { const char* name; int res; float eps; int rounds; int polish; };
        Case cases[4] = {
            {"SDFRefine (24^3, no polish)",      24, 0.0020f, 8,  0},
            {"SDFRefine (24^3, +20 GN Polish)",  24, 0.0020f, 8, 20},
            {"SDFRefine (32^3, no polish)",      32, 0.0010f, 10, 0},
            {"SDFRefine (32^3, +20 GN Polish)",  32, 0.0010f, 10, 20}
        };
        for (const auto& c : cases) {
            RefinementParams p{};
            p.coarseGridRes = c.res;
            p.errorThreshold = c.eps;
            p.maxRounds = c.rounds;
            p.baseMode = CoarseBaseMode::SurfaceNets;
            p.useFlexiAdamPolish = (c.polish > 0);
            p.polishSteps = c.polish;
            engine.Rebuild(0.0f, p, dummyBufs, true);
            const auto& m = engine.GetMetrics();
            const auto& t = engine.GetTimings();
            printRow(c.name, c.res, m.numTris, m.maxSdfError, m.rmsSdfError, m.minAngleDeg, m.sliverCount, t.totalMs);
        }

        cudaFree(d_prims);
        if (d_bvh) cudaFree(d_bvh);
    }

    cudaFree(dummyBufs.d_vertices);
    cudaFree(dummyBufs.d_normals);
    cudaFree(dummyBufs.d_colors);
    cudaFree(dummyBufs.d_uvs);
    cudaFree(dummyBufs.d_primIDs);
    return 0;
}

int main(int argc, char** argv) {
    // Support --benchmark and --compare-flexicubes CLI modes
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--benchmark") {
            int sc = (i + 1 < argc) ? std::stoi(argv[i + 1]) : 0;
            return runHeadlessBenchmark((TestScene)sc, 24, 0.0020f, 8);
        }
        if (std::string(argv[i]) == "--compare-flexicubes") {
            return runFlexiComparison();
        }
    }

    if (!glfwInit()) {
        std::cerr << "Failed to initialize GLFW\n";
        return -1;
    }
    glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 3);
    glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 3);
    glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);
    glfwWindowHint(GLFW_SAMPLES, 4);

    GLFWwindow* window = glfwCreateWindow(1440, 900, "SDFRefine - CUDA Adaptive SDF Surface Extraction", nullptr, nullptr);
    if (!window) {
        std::cerr << "Failed to create GLFW window\n";
        glfwTerminate();
        return -1;
    }
    glfwMakeContextCurrent(window);
    glfwSwapInterval(1);
    glfwSetMouseButtonCallback(window, mouseButtonCallback);
    glfwSetCursorPosCallback(window, cursorPosCallback);
    glfwSetScrollCallback(window, scrollCallback);

    if (!gladLoadGLLoader((GLADloadproc)glfwGetProcAddress)) {
        std::cerr << "Failed to initialize GLAD\n";
        return -1;
    }

    glEnable(GL_DEPTH_TEST);
    glEnable(GL_MULTISAMPLE);

    // ImGui setup
    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    ImGui::StyleColorsDark();
    ImGui_ImplGlfw_InitForOpenGL(window, true);
    ImGui_ImplOpenGL3_Init("#version 330");

    GLuint program = createShaderProgram(kMeshVertexShader, kMeshFragmentShader);

    // Load texture array (debug textures from CudaSDF)
    std::vector<std::string> texPaths = {
        "assets/T_checkerNumbered.PNG",
        "assets/T_debug_uv_01.PNG",
        "assets/T_debug_color_01.PNG",
        "assets/T_debug_color_02.PNG",
        "assets/T_OmniDebugTexture_COL.png"
    };
    GLuint texArray = loadTextureArray(texPaths);

    // Allocate CUDA-GL Interop VBOs
    const int kMaxTris = 600000;
    const int kMaxVerts = 350000;
    const unsigned int kMaxRenderVerts = kMaxTris * 3;

    GLuint vao, vboPos, vboNorm, vboCol, vboUV, vboPrimID;
    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);

    auto makeVBO = [&](GLuint& id, size_t bytes, GLuint attrib, GLint comps, GLenum type) {
        glGenBuffers(1, &id);
        glBindBuffer(GL_ARRAY_BUFFER, id);
        glBufferData(GL_ARRAY_BUFFER, bytes, nullptr, GL_DYNAMIC_DRAW);
        glVertexAttribPointer(attrib, comps, type, GL_FALSE, 0, nullptr);
        glEnableVertexAttribArray(attrib);
    };
    makeVBO(vboPos,    kMaxRenderVerts * sizeof(float4), 0, 4, GL_FLOAT);
    makeVBO(vboNorm,   kMaxRenderVerts * sizeof(float4), 1, 4, GL_FLOAT);
    makeVBO(vboCol,    kMaxRenderVerts * sizeof(float4), 2, 4, GL_FLOAT);
    makeVBO(vboUV,     kMaxRenderVerts * sizeof(float2), 3, 2, GL_FLOAT);
    makeVBO(vboPrimID, kMaxRenderVerts * sizeof(float),  4, 1, GL_FLOAT);
    glBindVertexArray(0);

    cudaGraphicsResource *resPos = nullptr, *resNorm = nullptr, *resCol = nullptr, *resUV = nullptr, *resPrimID = nullptr;
    cudaGraphicsGLRegisterBuffer(&resPos,    vboPos,    cudaGraphicsMapFlagsWriteDiscard);
    cudaGraphicsGLRegisterBuffer(&resNorm,   vboNorm,   cudaGraphicsMapFlagsWriteDiscard);
    cudaGraphicsGLRegisterBuffer(&resCol,    vboCol,    cudaGraphicsMapFlagsWriteDiscard);
    cudaGraphicsGLRegisterBuffer(&resUV,     vboUV,     cudaGraphicsMapFlagsWriteDiscard);
    cudaGraphicsGLRegisterBuffer(&resPrimID, vboPrimID, cudaGraphicsMapFlagsWriteDiscard);

    // UBO for Primitives + TBO for BVH nodes (used by fragment shader for Color & Ground-Truth Error Heatmap!)
    GLuint uboPrimitives = 0;
    glGenBuffers(1, &uboPrimitives);
    glBindBuffer(GL_UNIFORM_BUFFER, uboPrimitives);
    glBufferData(GL_UNIFORM_BUFFER, 64 * sizeof(GPUPrimitiveUBO), nullptr, GL_DYNAMIC_DRAW);
    GLuint primBlockIdx = glGetUniformBlockIndex(program, "Primitives");
    if (primBlockIdx != GL_INVALID_INDEX) {
        glUniformBlockBinding(program, primBlockIdx, 0);
        glBindBufferBase(GL_UNIFORM_BUFFER, 0, uboPrimitives);
    }

    GLuint tboBVH = 0, texBVH = 0;
    glGenBuffers(1, &tboBVH);
    glGenTextures(1, &texBVH);

    // Initialize Adaptive CUDA SDF Engine
    AdaptiveSDFEngine engine;
    engine.AllocateMeshBuffers(kMaxVerts, kMaxTris);

    TestScene currentScene = TestScene::SharpCSG;
    RefinementParams params{};
    int renderMode = 0; // 0=SDF Color, 1=Texture Array, 2=Error Heatmap, 3=Normals, 4=Features
    bool showWireframeOverlay = true;
    bool pureWireframe = false;
    float heatmapMaxErr = 0.01f;
    bool dirty = true;
    bool autoOrbit = false;
    bool animate = true;       // On by default
    float animSpeed = 1.0f;
    float simTime = 0.0f;
    bool spaceWasDown = false;
    std::vector<BenchmarkEntry> benchResults;
    std::string exportStatus;

    auto uploadSceneToGL = [&](float t) {
        std::vector<SDFPrimitive> prims;
        float3 bmin, bmax;
        buildTestScene(currentScene, prims, bmin, bmax, t);
        engine.SetScene(prims, bmin, bmax);

        const auto& ubo = engine.GetGPUPrimitives();
        glBindBuffer(GL_UNIFORM_BUFFER, uboPrimitives);
        if (!ubo.empty()) {
            glBufferSubData(GL_UNIFORM_BUFFER, 0, ubo.size() * sizeof(GPUPrimitiveUBO), ubo.data());
        }

        const auto& bvh = engine.GetBVHNodes();
        glBindBuffer(GL_TEXTURE_BUFFER, tboBVH);
        if (!bvh.empty()) {
            glBufferData(GL_TEXTURE_BUFFER, bvh.size() * sizeof(BVHNode), bvh.data(), GL_DYNAMIC_DRAW);
        }
        glBindTexture(GL_TEXTURE_BUFFER, texBVH);
        glTexBuffer(GL_TEXTURE_BUFFER, GL_RGBA32F, tboBVH);
        dirty = true;
    };
    uploadSceneToGL(simTime);

    auto mapAndRebuild = [&](bool runBench) {
        cudaGraphicsResource* resources[5] = {resPos, resNorm, resCol, resUV, resPrimID};
        cudaGraphicsMapResources(5, resources, 0);
        RenderBuffersGPU bufs{};
        size_t sz = 0;
        cudaGraphicsResourceGetMappedPointer((void**)&bufs.d_vertices, &sz, resPos);
        cudaGraphicsResourceGetMappedPointer((void**)&bufs.d_normals,  &sz, resNorm);
        cudaGraphicsResourceGetMappedPointer((void**)&bufs.d_colors,   &sz, resCol);
        cudaGraphicsResourceGetMappedPointer((void**)&bufs.d_uvs,      &sz, resUV);
        cudaGraphicsResourceGetMappedPointer((void**)&bufs.d_primIDs,  &sz, resPrimID);
        bufs.maxRenderVerts = kMaxRenderVerts;

        if (runBench) {
            benchResults = engine.RunABBenchmark(simTime, params, bufs);
        } else {
            engine.Rebuild(simTime, params, bufs, true);
        }
        cudaGraphicsUnmapResources(5, resources, 0);
        dirty = false;
    };

    double lastTime = glfwGetTime();

    while (!glfwWindowShouldClose(window)) {
        double now = glfwGetTime();
        float dt = (float)(now - lastTime);
        lastTime = now;

        glfwPollEvents();
        if (glfwGetKey(window, GLFW_KEY_ESCAPE) == GLFW_PRESS) glfwSetWindowShouldClose(window, true);

        // Spacebar shortcut to pause/resume animation
        bool spaceDown = (!ImGui::GetIO().WantCaptureKeyboard && glfwGetKey(window, GLFW_KEY_SPACE) == GLFW_PRESS);
        if (spaceDown && !spaceWasDown) animate = !animate;
        spaceWasDown = spaceDown;

        g_camera.ProcessKeyboard(window, dt);
        if (autoOrbit && !g_camera.freeMode) g_camera.Orbit(dt * 35.0f, 0.0f);

        if (animate) {
            simTime += dt * animSpeed;
            uploadSceneToGL(simTime);
        }

        if (dirty) mapAndRebuild(false);

        int fbW, fbH;
        glfwGetFramebufferSize(window, &fbW, &fbH);
        glViewport(0, 0, fbW, fbH);
        glClearColor(0.10f, 0.11f, 0.14f, 1.0f);
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);

        float model[16] = {1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1};
        float view[16], proj[16];
        g_camera.GetViewMatrix(view);
        buildPerspective(proj, 0.785398f, (float)fbW / (float)std::max(fbH, 1), 0.05f, 50.0f);
        float camX, camY, camZ;
        g_camera.GetPosition(camX, camY, camZ);

        glUseProgram(program);
        glUniformMatrix4fv(glGetUniformLocation(program, "model"), 1, GL_FALSE, model);
        glUniformMatrix4fv(glGetUniformLocation(program, "view"), 1, GL_FALSE, view);
        glUniformMatrix4fv(glGetUniformLocation(program, "projection"), 1, GL_FALSE, proj);
        glUniform1f(glGetUniformLocation(program, "time"), simTime);
        glUniform3f(glGetUniformLocation(program, "cameraPos"), camX, camY, camZ);
        glUniform1f(glGetUniformLocation(program, "uHeatmapMaxErr"), heatmapMaxErr);
        glUniform1i(glGetUniformLocation(program, "uNumBVHPrimitives"), (int)engine.GetNumBVHPrimitives());
        glUniform1i(glGetUniformLocation(program, "uNumTotalPrimitives"), (int)engine.GetNumTotalPrimitives());
        glUniform1i(glGetUniformLocation(program, "uNumBVHNodes"), (int)engine.GetBVHNodes().size());

        glActiveTexture(GL_TEXTURE0);
        glBindTexture(GL_TEXTURE_BUFFER, texBVH);
        glUniform1i(glGetUniformLocation(program, "bvhNodes"), 0);

        glActiveTexture(GL_TEXTURE1);
        glBindTexture(GL_TEXTURE_2D_ARRAY, texArray);
        glUniform1i(glGetUniformLocation(program, "textureArray"), 1);

        glBindVertexArray(vao);
        unsigned int vertCount = engine.GetRenderVertexCount();

        if (vertCount > 0) {
            if (!pureWireframe) {
                glPolygonMode(GL_FRONT_AND_BACK, GL_FILL);
                glEnable(GL_POLYGON_OFFSET_FILL);
                glPolygonOffset(1.0f, 1.0f);
                glUniform1i(glGetUniformLocation(program, "uRenderMode"), renderMode);
                glDrawArrays(GL_TRIANGLES, 0, vertCount);
                glDisable(GL_POLYGON_OFFSET_FILL);
            }
            if (showWireframeOverlay || pureWireframe) {
                glPolygonMode(GL_FRONT_AND_BACK, GL_LINE);
                glUniform1i(glGetUniformLocation(program, "uRenderMode"), 5);
                glUniform3f(glGetUniformLocation(program, "uWireColor"),
                            pureWireframe ? 0.85f : 0.06f,
                            pureWireframe ? 0.90f : 0.08f,
                            pureWireframe ? 0.95f : 0.10f);
                glDrawArrays(GL_TRIANGLES, 0, vertCount);
                glPolygonMode(GL_FRONT_AND_BACK, GL_FILL);
            }
        }
        glBindVertexArray(0);

        // --- ImGui Controls & Telemetry ---
        ImGui_ImplOpenGL3_NewFrame();
        ImGui_ImplGlfw_NewFrame();
        ImGui::NewFrame();

        ImGui::SetNextWindowPos(ImVec2(12, 12), ImGuiCond_FirstUseEver);
        ImGui::SetNextWindowSize(ImVec2(410, 860), ImGuiCond_FirstUseEver);
        ImGui::Begin("SDFRefine - CUDA Control Panel");

        ImGui::Text("GPU: RTX 4090 | FPS: %.1f", ImGui::GetIO().Framerate);
        ImGui::Separator();

        // Scene selector
        int scIdx = (int)currentScene;
        const char* sceneNames[4] = {
            getSceneName(TestScene::SharpCSG),
            getSceneName(TestScene::MicroBumpsOnFlat),
            getSceneName(TestScene::TwistedMultiMat),
            getSceneName(TestScene::ThinTorusCutouts)
        };
        if (ImGui::Combo("Scene", &scIdx, sceneNames, 4)) {
            currentScene = (TestScene)scIdx;
            uploadSceneToGL(simTime);
        }

        // Animation controls (on by default, Spacebar also pauses/resumes)
        if (ImGui::Button(animate ? "Pause (Space)" : "Play (Space)")) {
            animate = !animate;
        }
        ImGui::SameLine();
        ImGui::SetNextItemWidth(160.0f);
        ImGui::SliderFloat("Speed", &animSpeed, 0.1f, 3.0f, "%.2fx");
        ImGui::SameLine();
        if (ImGui::Button("Reset t=0")) {
            simTime = 0.0f;
            uploadSceneToGL(simTime);
        }

        // Render Mode
        const char* modeNames[5] = {
            "0. SDF Color (BVH)", "1. Texture Array (UVs)",
            "2. Ground-Truth Error Heatmap", "3. Normals", "4. Feature Overlay"
        };
        ImGui::Combo("Shading", &renderMode, modeNames, 5);
        if (renderMode == 2) {
            ImGui::SliderFloat("Heatmap Max Err", &heatmapMaxErr, 0.0005f, 0.05f, "%.4f");
        }
        ImGui::Checkbox("Wireframe Overlay", &showWireframeOverlay); ImGui::SameLine();
        ImGui::Checkbox("Pure Wire", &pureWireframe); ImGui::SameLine();
        ImGui::Checkbox("Orbit", &autoOrbit);

        ImGui::Separator();
        ImGui::Text("Method / Stage 1 Base (Live A/B)");
        int baseIdx = (int)params.baseMode;
        if (ImGui::RadioButton("Surface Nets", &baseIdx, 0)) { params.baseMode = CoarseBaseMode::SurfaceNets; dirty = true; }
        ImGui::SameLine();
        if (ImGui::RadioButton("DC QEF", &baseIdx, 1)) { params.baseMode = CoarseBaseMode::DualContouringQEF; dirty = true; }
        ImGui::SameLine();
        if (ImGui::RadioButton("FlexiCubes", &baseIdx, 2)) { params.baseMode = CoarseBaseMode::FlexiCubes; dirty = true; }

        if (ImGui::SliderInt(params.baseMode == CoarseBaseMode::FlexiCubes ? "FlexiCubes Grid Res" : "Coarse Grid Res",
                             &params.coarseGridRes, 6, 128)) dirty = true;

        if (params.baseMode == CoarseBaseMode::FlexiCubes) {
            if (ImGui::Checkbox("FlexiCubes Optimal Diagonal (gamma)", &params.useFlexiDiag)) dirty = true;
            if (ImGui::SliderInt("FlexiCubes Adam Steps", &params.flexiOptSteps, 0, 250)) dirty = true;
            if (ImGui::SliderFloat("FlexiCubes L_dev Weight", &params.flexiLambdaDev, 0.0f, 0.05f, "%.4f")) dirty = true;
        } else {
            if (ImGui::Checkbox("Manifold Multi-Vertex Cells", &params.useManifoldCells)) dirty = true;
            if (ImGui::Checkbox("FlexiCubes Optimal Diagonal", &params.useFlexiDiag)) dirty = true;

            ImGui::Separator();
            ImGui::Text("Stage 2: Adaptive Refinement + Ohtake");
            if (ImGui::SliderInt("Max Rounds (Step)", &params.maxRounds, 0, 16)) dirty = true;
            if (ImGui::SliderFloat("Error Threshold", &params.errorThreshold, 0.0002f, 0.025f, "%.5f", ImGuiSliderFlags_Logarithmic)) dirty = true;
            if (ImGui::SliderInt("Edge Samples (K)", &params.edgeSamples, 1, 11)) dirty = true;
            if (ImGui::SliderFloat("Min Edge Length", &params.minEdgeLength, 0.0005f, 0.02f, "%.4f")) dirty = true;
            if (ImGui::SliderInt("Tri Budget", &params.maxTrisBudget, 100, 500000, "%d", ImGuiSliderFlags_Logarithmic)) dirty = true;

            if (ImGui::Checkbox("Centroid Interior Check", &params.useCentroidCheck)) dirty = true;
            ImGui::SameLine();
            if (ImGui::Checkbox("Material Seam Refine", &params.useMaterialSeams)) dirty = true;

            if (ImGui::Checkbox("Ohtake Edge Flips", &params.useOhtakeFlips)) dirty = true;
            ImGui::SameLine();
            if (ImGui::Checkbox("Ohtake Dual-Primal QEF", &params.useOhtakeQEF)) dirty = true;

            if (params.useOhtakeFlips) {
                if (ImGui::SliderInt("Flips / Round", &params.flipsPerRound, 1, 4)) dirty = true;
            }
            if (params.useOhtakeQEF) {
                if (ImGui::SliderFloat("Smooth Relax", &params.relaxStrength, 0.0f, 0.5f)) dirty = true;
            }
            if (ImGui::Checkbox("Stage 3: Flat-Region Collapse", &params.useFlatCollapse)) dirty = true;
            if (ImGui::Checkbox("Stage 3.5: Flexi-GN Polish", &params.useFlexiAdamPolish)) dirty = true;
            if (params.useFlexiAdamPolish) {
                if (ImGui::SliderInt("Polish Steps", &params.polishSteps, 0, 80)) dirty = true;
            }
        }
        if (ImGui::Checkbox("Crease-Split Normals", &params.creaseSplitNormals)) dirty = true;

        if (ImGui::Button("Rebuild Now")) dirty = true;
        ImGui::SameLine();
        if (ImGui::Button("Run A/B Benchmark")) mapAndRebuild(true);
        ImGui::SameLine();
        if (ImGui::Button("Export OBJ")) {
            exportStatus = engine.ExportOBJ("refined_mesh.obj") ? "Saved refined_mesh.obj" : "Export failed";
        }
        if (!exportStatus.empty()) ImGui::TextColored(ImVec4(0.4f, 0.9f, 0.4f, 1.0f), "%s", exportStatus.c_str());

        // Metrics & Timings
        const auto& m = engine.GetMetrics();
        const auto& t = engine.GetTimings();
        ImGui::Separator();
        ImGui::Text("Mesh Quality Metrics:");
        ImGui::Text("  Verts: %d | Tris: %d | Active 8^3 Blocks: %d", m.numVerts, m.numTris, m.activeBlocks);
        ImGui::Text("  Max SDF Error: %.6f | RMS Error: %.6f", m.maxSdfError, m.rmsSdfError);
        ImGui::Text("  Min Angle: %.2f deg | Avg Min: %.2f deg | Slivers(<15): %d", m.minAngleDeg, m.avgMinAngleDeg, m.sliverCount);
        ImGui::TextColored(m.integrityErrors == 0 ? ImVec4(0.3f, 0.9f, 0.3f, 1.0f) : ImVec4(1.0f, 0.2f, 0.2f, 1.0f),
                           "  Topology Integrity Errors: %d", m.integrityErrors);

        ImGui::Separator();
        ImGui::Text("CUDA Timings (Total: %.2f ms | %d rounds):", t.totalMs, t.roundsExecuted);
        ImGui::Text("  Scout: %.2f | Coarse: %.2f | Edges: %.2f ms", t.scoutMs, t.coarseExtractMs, t.buildEdgesMs);
        ImGui::Text("  Eval:  %.2f | Split:  %.2f | Flip:  %.2f ms", t.evalEdgesMs, t.splitMs, t.flipMs);
        ImGui::Text("  QEF:   %.2f | Polish: %.2f | Export:%.2f ms", t.ohtakeSnapMs, t.polishMs, t.exportMs);
        ImGui::Text("  Ops: %d splits, %d flips, %d collapses", t.totalSplits, t.totalFlips, t.totalCollapses);

        if (!benchResults.empty()) {
            ImGui::Separator();
            ImGui::Text("A/B Benchmark Comparison:");
            if (ImGui::BeginTable("Bench", 6, ImGuiTableFlags_Borders | ImGuiTableFlags_RowBg | ImGuiTableFlags_SizingFixedFit)) {
                ImGui::TableSetupColumn("Method");
                ImGui::TableSetupColumn("Tris");
                ImGui::TableSetupColumn("MaxErr");
                ImGui::TableSetupColumn("RMSErr");
                ImGui::TableSetupColumn("MinAng");
                ImGui::TableSetupColumn("ms");
                ImGui::TableHeadersRow();
                for (const auto& r : benchResults) {
                    ImGui::TableNextRow();
                    ImGui::TableNextColumn(); ImGui::Text("%s", r.label.c_str());
                    ImGui::TableNextColumn(); ImGui::Text("%d", r.numTris);
                    ImGui::TableNextColumn(); ImGui::Text("%.5f", r.maxErr);
                    ImGui::TableNextColumn(); ImGui::Text("%.5f", r.rmsErr);
                    ImGui::TableNextColumn(); ImGui::Text("%.1f", r.minAngle);
                    ImGui::TableNextColumn(); ImGui::Text("%.2f", r.totalMs);
                }
                ImGui::EndTable();
            }
        }

        ImGui::End();
        ImGui::Render();
        ImGui_ImplOpenGL3_RenderDrawData(ImGui::GetDrawData());

        glfwSwapBuffers(window);
    }

    cudaGraphicsUnregisterResource(resPos);
    cudaGraphicsUnregisterResource(resNorm);
    cudaGraphicsUnregisterResource(resCol);
    cudaGraphicsUnregisterResource(resUV);
    cudaGraphicsUnregisterResource(resPrimID);

    ImGui_ImplOpenGL3_Shutdown();
    ImGui_ImplGlfw_Shutdown();
    ImGui::DestroyContext();
    glfwDestroyWindow(window);
    glfwTerminate();
    return 0;
}

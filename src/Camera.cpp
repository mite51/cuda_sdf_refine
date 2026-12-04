#include "Camera.h"
#include <algorithm>

static constexpr float kPitchLimit = 1.54f;

Camera::Camera()
    : m_posX(0.0f), m_posY(0.8f), m_posZ(2.6f)
    , m_targetX(0.0f), m_targetY(0.0f), m_targetZ(0.0f)
    , m_distance(2.7f)
    , m_orbitYaw(0.45f), m_orbitPitch(0.32f)
    , m_yaw(-3.14159265f), m_pitch(0.0f)
{
    UpdateFromOrbit();
}

void Camera::SetOrbitTarget(float x, float y, float z, float distance) {
    m_targetX = x; m_targetY = y; m_targetZ = z;
    m_distance = std::max(0.25f, distance);
    UpdateFromOrbit();
}

void Camera::Orbit(float dx, float dy) {
    m_orbitYaw   -= dx * 0.006f;
    m_orbitPitch += dy * 0.006f;
    m_orbitPitch = std::max(-kPitchLimit, std::min(kPitchLimit, m_orbitPitch));
    UpdateFromOrbit();
}

void Camera::Zoom(float delta) {
    m_distance *= (1.0f - delta * 0.1f);
    m_distance = std::max(0.3f, std::min(20.0f, m_distance));
    UpdateFromOrbit();
}

void Camera::Pan(float dx, float dy) {
    float scale = m_distance * 0.0015f;
    m_targetX += (-m_rightX * dx + m_upX * dy) * scale;
    m_targetY += (-m_rightY * dx + m_upY * dy) * scale;
    m_targetZ += (-m_rightZ * dx + m_upZ * dy) * scale;
    UpdateFromOrbit();
}

void Camera::UpdateFromOrbit() {
    float cp = cosf(m_orbitPitch);
    m_posX = m_targetX + m_distance * sinf(m_orbitYaw) * cp;
    m_posY = m_targetY + m_distance * sinf(m_orbitPitch);
    m_posZ = m_targetZ + m_distance * cosf(m_orbitYaw) * cp;

    float fx = m_targetX - m_posX;
    float fy = m_targetY - m_posY;
    float fz = m_targetZ - m_posZ;
    float fl = sqrtf(fx * fx + fy * fy + fz * fz);
    if (fl > 1e-6f) {
        m_frontX = fx / fl; m_frontY = fy / fl; m_frontZ = fz / fl;
    }
    m_yaw = atan2f(m_frontX, m_frontZ);
    m_pitch = asinf(std::max(-1.0f, std::min(1.0f, m_frontY)));
    UpdateVectors();
}

void Camera::UpdateVectors() {
    m_frontX = sinf(m_yaw) * cosf(m_pitch);
    m_frontY = sinf(m_pitch);
    m_frontZ = cosf(m_yaw) * cosf(m_pitch);

    // right = normalize(cross(front, (0,1,0)))
    m_rightX = -m_frontZ;
    m_rightY = 0.0f;
    m_rightZ = m_frontX;
    float rl = sqrtf(m_rightX * m_rightX + m_rightZ * m_rightZ);
    if (rl > 1e-6f) { m_rightX /= rl; m_rightZ /= rl; }

    // up = cross(right, front)
    m_upX = m_rightY * m_frontZ - m_rightZ * m_frontY;
    m_upY = m_rightZ * m_frontX - m_rightX * m_frontZ;
    m_upZ = m_rightX * m_frontY - m_rightY * m_frontX;
}

void Camera::ProcessKeyboard(GLFWwindow* window, float dt) {
    if (!freeMode) return;
    float speed = moveSpeed;
    if (glfwGetKey(window, GLFW_KEY_LEFT_SHIFT) == GLFW_PRESS) speed *= 0.25f;
    float v = speed * dt;
    if (glfwGetKey(window, GLFW_KEY_W) == GLFW_PRESS) { m_posX += m_frontX * v; m_posY += m_frontY * v; m_posZ += m_frontZ * v; }
    if (glfwGetKey(window, GLFW_KEY_S) == GLFW_PRESS) { m_posX -= m_frontX * v; m_posY -= m_frontY * v; m_posZ -= m_frontZ * v; }
    if (glfwGetKey(window, GLFW_KEY_A) == GLFW_PRESS) { m_posX -= m_rightX * v; m_posY -= m_rightY * v; m_posZ -= m_rightZ * v; }
    if (glfwGetKey(window, GLFW_KEY_D) == GLFW_PRESS) { m_posX += m_rightX * v; m_posY += m_rightY * v; m_posZ += m_rightZ * v; }
    if (glfwGetKey(window, GLFW_KEY_E) == GLFW_PRESS) { m_posY += v; }
    if (glfwGetKey(window, GLFW_KEY_Q) == GLFW_PRESS) { m_posY -= v; }
}

void Camera::ProcessFreeLook(float dx, float dy) {
    if (!freeMode) return;
    m_yaw   -= dx * 0.004f;
    m_pitch -= dy * 0.004f;
    m_pitch = std::max(-kPitchLimit, std::min(kPitchLimit, m_pitch));
    UpdateVectors();
}

void Camera::GetViewMatrix(float out[16]) const {
    out[0] = m_rightX; out[4] = m_rightY; out[8]  = m_rightZ; out[12] = -(m_rightX * m_posX + m_rightY * m_posY + m_rightZ * m_posZ);
    out[1] = m_upX;    out[5] = m_upY;    out[9]  = m_upZ;    out[13] = -(m_upX * m_posX    + m_upY * m_posY    + m_upZ * m_posZ);
    out[2] = -m_frontX;out[6] = -m_frontY;out[10] = -m_frontZ;out[14] =  (m_frontX * m_posX + m_frontY * m_posY + m_frontZ * m_posZ);
    out[3] = 0.0f;     out[7] = 0.0f;     out[11] = 0.0f;     out[15] = 1.0f;
}

void Camera::GetPosition(float& x, float& y, float& z) const {
    x = m_posX; y = m_posY; z = m_posZ;
}

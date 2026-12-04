#pragma once

#include <GLFW/glfw3.h>
#include <cmath>

class Camera {
public:
    Camera();

    void SetOrbitTarget(float x, float y, float z, float distance);
    void Orbit(float dx, float dy);
    void Zoom(float delta);
    void Pan(float dx, float dy);

    void ProcessKeyboard(GLFWwindow* window, float dt);
    void ProcessFreeLook(float dx, float dy);

    void GetViewMatrix(float out[16]) const;
    void GetPosition(float& x, float& y, float& z) const;

    bool freeMode = false;
    float moveSpeed = 2.5f;

private:
    void UpdateFromOrbit();
    void UpdateVectors();

    float m_posX, m_posY, m_posZ;
    float m_targetX, m_targetY, m_targetZ;
    float m_distance;
    float m_orbitYaw, m_orbitPitch;

    float m_yaw, m_pitch;
    float m_frontX, m_frontY, m_frontZ;
    float m_rightX, m_rightY, m_rightZ;
    float m_upX, m_upY, m_upZ;
};

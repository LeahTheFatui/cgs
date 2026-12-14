#version 450
layout(location = 0) in vec3 inPosition;
layout(set = 0, binding = 0) uniform SceneData {
    mat4 viewProj;
    mat4 lightViewProj;
    vec4 camera;
    vec4 ambient;
    vec4 dirDirection;
    vec4 dirColor;
    vec4 counts;
} scene;
layout(set = 1, binding = 0) uniform ModelData {
    mat4 model;
    vec4 albedo;
    vec4 specular;
    vec4 params;
} objectData;
void main() {
    gl_Position = scene.lightViewProj * objectData.model * vec4(inPosition, 1.0);
}

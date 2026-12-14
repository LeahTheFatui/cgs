#version 450
layout(location = 0) in vec3 inPosition;
layout(location = 1) in vec3 inColor;
layout(location = 2) in vec3 inNormal;
layout(location = 3) in vec2 inUV;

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

layout(location = 0) out vec3 worldPosition;
layout(location = 1) out vec3 worldNormal;
layout(location = 2) out vec3 vertexColor;
layout(location = 3) out vec2 uv;

void main() {
    vec4 world = objectData.model * vec4(inPosition, 1.0);
    gl_Position = scene.viewProj * world;
    worldPosition = world.xyz;
    worldNormal = normalize(transpose(inverse(mat3(objectData.model))) * inNormal);
    vertexColor = inColor * objectData.albedo.rgb;
    uv = inUV;
}

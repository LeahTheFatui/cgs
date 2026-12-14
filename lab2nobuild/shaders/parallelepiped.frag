#version 450

struct PointLight {
    vec4 position;
    vec4 color;
};

struct SpotLight {
    vec4 position;
    vec4 direction;
    vec4 color;
    vec4 cone;
};

layout(location = 0) in vec3 worldPosition;
layout(location = 1) in vec3 worldNormal;
layout(location = 2) in vec3 baseColor;

layout(set = 0, binding = 0) uniform SceneData {
    mat4 viewProj;
    vec4 camera;
    vec4 ambient;
    vec4 dirDirection;
    vec4 dirColor;
    vec4 counts;
} scene;

layout(set = 0, binding = 1, std430) readonly buffer PointLights {
    PointLight pointLights[];
} points;

layout(set = 0, binding = 2, std430) readonly buffer SpotLights {
    SpotLight spotLights[];
} spots;

layout(set = 1, binding = 0) uniform ModelData {
    mat4 model;
    vec4 albedo;
    vec4 specular;
    vec4 params;
} objectData;

layout(location = 0) out vec4 outColor;

vec3 illuminate(vec3 N, vec3 V, vec3 L, vec3 radiance) {
    float ndl = max(dot(N, L), 0.0);
    vec3 H = normalize(L + V);

    float spec = pow(
        max(dot(N, H), 0.0),
        max(objectData.params.x, 1.0)
    );

    return radiance * (
        baseColor * ndl +
        objectData.specular.rgb * spec
    );
}

void main() {
    // Отображение источника света без обычного освещения.
    if (objectData.params.y > 0.5) {
        outColor = vec4(objectData.albedo.rgb, 1.0);
        return;
    }

    vec3 N = normalize(worldNormal);
    vec3 V = normalize(scene.camera.xyz - worldPosition);

    // Фоновое освещение.
    vec3 result = baseColor * scene.ambient.rgb;

    // Направленный источник света.
    vec3 L = normalize(-scene.dirDirection.xyz);
    result += illuminate(N, V, L, scene.dirColor.rgb);

    int pc = int(scene.counts.x);
    int sc = int(scene.counts.y);

    // Точечные источники света.
    for (int i = 0; i < pc; i++) {
        vec3 delta = points.pointLights[i].position.xyz - worldPosition;
        float d = max(length(delta), 0.05);

        result += illuminate(
            N,
            V,
            delta / d,
            points.pointLights[i].color.rgb / (d * d)
        );
    }

    // Прожекторы.
    for (int i = 0; i < sc; i++) {
        vec3 delta = spots.spotLights[i].position.xyz - worldPosition;
        float d = max(length(delta), 0.05);

        vec3 Ls = delta / d;

        float theta = dot(
            normalize(-delta),
            normalize(spots.spotLights[i].direction.xyz)
        );

        float cone = smoothstep(
            spots.spotLights[i].cone.y,
            spots.spotLights[i].cone.x,
            theta
        );

        result += illuminate(
            N,
            V,
            Ls,
            spots.spotLights[i].color.rgb * cone / (d * d)
        );
    }

    outColor = vec4(result, 1.0);
}
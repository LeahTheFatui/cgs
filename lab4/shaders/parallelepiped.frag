#version 450

struct PointLight { vec4 position; vec4 color; };
struct SpotLight { vec4 position; vec4 direction; vec4 color; vec4 cone; };

layout(location = 0) in vec3 worldPosition;
layout(location = 1) in vec3 worldNormal;
layout(location = 2) in vec3 vertexColor;
layout(location = 3) in vec2 uv;

layout(set = 0, binding = 0) uniform SceneData {
    mat4 viewProj;
    mat4 lightViewProj;
    vec4 camera;
    vec4 ambient;
    vec4 dirDirection;
    vec4 dirColor;
    vec4 counts;
} scene;
layout(set = 0, binding = 1, std430) readonly buffer PointLights { PointLight pointLights[]; } points;
layout(set = 0, binding = 2, std430) readonly buffer SpotLights { SpotLight spotLights[]; } spots;
layout(set = 0, binding = 3) uniform sampler2DShadow shadowMap;

layout(set = 1, binding = 0) uniform ModelData {
    mat4 model;
    vec4 albedo;
    vec4 specular;
    vec4 params;
} objectData;
layout(set = 1, binding = 1) uniform sampler2D albedoTexture;
layout(set = 1, binding = 2) uniform sampler2D specularTexture;
layout(set = 1, binding = 3) uniform sampler2D emissiveTexture;

layout(push_constant) uniform SamplingPush {
    float time;
    int fancySampling;
} sampling;

layout(location = 0) out vec4 outColor;

vec3 sampleAlbedo(vec2 texCoord) {
    if (sampling.fancySampling == 0) return texture(albedoTexture, texCoord).rgb;
    // Animowane, wielokrotne próbkowanie: kilka przesuniętych próbek
    // jest mieszanych z czasowo zmienną wagą.
    float t = sampling.time;
    vec2 shiftA = vec2(sin(t * 1.2), cos(t * 0.9)) * 0.035;
    vec2 shiftB = vec2(cos(t * 0.7), sin(t * 1.4)) * 0.065;
    vec3 a = texture(albedoTexture, texCoord + shiftA).rgb;
    vec3 b = texture(albedoTexture, texCoord * 1.7 + shiftB).rgb;
    vec3 c = texture(albedoTexture, texCoord * 0.65 - shiftA).rgb;
    float blend = 0.5 + 0.5 * sin(t * 2.0);
    return mix((a + b) * 0.5, c, blend * 0.35);
}

vec3 illuminate(vec3 N, vec3 V, vec3 L, vec3 radiance, float specMask, vec3 base) {
    float ndl = max(dot(N, L), 0.0);
    vec3 H = normalize(L + V);
    float spec = pow(max(dot(N, H), 0.0), max(objectData.params.x, 1.0)) * specMask;
    return radiance * (base * ndl + objectData.specular.rgb * spec);
}

void main() {
    if (objectData.params.y > 0.5) {
        outColor = vec4(objectData.albedo.rgb, 1.0);
        return;
    }

    vec3 base = sampleAlbedo(uv) * vertexColor;
    float specMask = texture(specularTexture, uv).r;
    vec3 emissive = vec3(0.0);

    vec3 N = normalize(worldNormal);
    vec3 V = normalize(scene.camera.xyz - worldPosition);
    vec3 result = base * scene.ambient.rgb;

    vec3 L = normalize(-scene.dirDirection.xyz);
    vec4 lightClip = scene.lightViewProj * vec4(worldPosition, 1.0);
    vec3 shadowCoord = lightClip.xyz / max(lightClip.w, 0.0001);
    vec2 shadowUV = shadowCoord.xy * 0.5 + 0.5;
    float visibility = 1.0;
    if (shadowCoord.z >= 0.0 && shadowCoord.z <= 1.0 &&
        all(greaterThanEqual(shadowUV, vec2(0.0))) && all(lessThanEqual(shadowUV, vec2(1.0)))) {
        vec2 texel = 1.0 / vec2(textureSize(shadowMap, 0));
        visibility = 0.0;
        for (int y = -1; y <= 1; ++y)
            for (int x = -1; x <= 1; ++x)
                visibility += texture(shadowMap, vec3(shadowUV + vec2(x,y) * texel, shadowCoord.z));
        visibility /= 9.0;
    }
    result += visibility * illuminate(N, V, L, scene.dirColor.rgb, specMask, base);

    int pointCount = int(scene.counts.x);
    int spotCount = int(scene.counts.y);

    for (int i = 0; i < pointCount; ++i) {
        vec3 delta = points.pointLights[i].position.xyz - worldPosition;
        float d = max(length(delta), 0.05);
        result += illuminate(N, V, delta / d,
            points.pointLights[i].color.rgb / (d * d), specMask, base);
    }

    for (int i = 0; i < spotCount; ++i) {
        vec3 delta = spots.spotLights[i].position.xyz - worldPosition;
        float d = max(length(delta), 0.05);
        vec3 Ls = delta / d;
        float theta = dot(normalize(-delta), normalize(spots.spotLights[i].direction.xyz));
        float cone = smoothstep(spots.spotLights[i].cone.y, spots.spotLights[i].cone.x, theta);
        result += illuminate(N, V, Ls,
            spots.spotLights[i].color.rgb * cone / (d * d), specMask, base);
    }

    // Emissive-текстура добавляется после Blinn-Phong и не зависит от освещения.
    outColor = vec4(result + emissive, 1.0);
}

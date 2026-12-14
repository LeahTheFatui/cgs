# Laboratory work 2 — Camera and Lighting (variant 3)

Implemented in the existing Vulkan/GLFW/ImGui project:
- perspective camera with editable position, yaw, pitch and field of view;
- procedural face normals for the parallelepiped;
- Blinn–Phong diffuse/specular lighting in the fragment shader;
- directional light and editable ambient term;
- editable point and spot light arrays in storage buffers (16 entries per type);
- inverse-square attenuation for point and spot lights;
- smooth spotlight cone using inner/outer angles;
- material controls (albedo, specular color, shininess);
- unlit colored markers for point and spot light positions.
- separate scene and model descriptor set layouts.

## Build

Install the Vulkan SDK (including `glslc`), CMake 3.20+, and a C++20 compiler.

From the project directory:

```bash
cmake --preset default
cmake --build --preset default
```

If your preset has a different name, use `cmake --list-presets` and substitute the configure/build preset.

The CMake shader target compiles the GLSL sources into the `.spv` files used by the application. Run the executable from the project root so paths such as `shaders/parallelepiped.vert.spv` resolve.

Note: the spotlight position markers are visualized as bright colored cubes. The optional white direction/cone guide lines from the highest-grade extension are not included in this version.

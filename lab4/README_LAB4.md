# Лабораторная работа №4 — Shadow Mapping (базовое задание)

Реализация построена поверх проекта лабораторной №3.

## Реализовано
- Vulkan 1.3 с включённой возможностью `dynamicRendering`.
- Отдельная depth texture 2048x2048, обновляемая каждый кадр.
- Отдельный depth-only graphics pipeline, созданный через `VkPipelineRenderingCreateInfo` без `VkRenderPass`.
- Отрисовка параллелепипеда и пола с точки зрения направленного света.
- Сравнивающий `VkSampler` (`compareEnable = VK_TRUE`, `compareOp = VK_COMPARE_OP_LESS`).
- `sampler2DShadow` и 3x3 PCF в основном fragment shader.
- Ортографическая матрица и `LookAt` для направленного света.
- ImGui-параметры `Orthographic coverage` и `Depth bias`.

Дополнительное задание с тенями от point/spot lights не реализовано.

## Сборка
Из корневой папки проекта:

```powershell
cmake --preset msvc-debug
cmake --build build-debug --config Debug
```

Нужен Vulkan SDK с `glslc` и видеодрайвер с поддержкой Vulkan 1.3 Dynamic Rendering.
Запускать приложение нужно из корневой папки проекта, чтобы относительные пути к `assets` и `shaders` разрешались корректно.

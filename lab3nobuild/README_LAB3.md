# Лабораторная работа №3 — Текстурирование (вариант 3)

Проект основан на коде лабораторной №2 из исходного архива. Файлы `source/main.cpp`, `source/graphics_internal.cpp` и `source/graphics_internal.hpp` оставлены без изменений. Основная реализация находится в `source/application.cpp` и двух GLSL-шейдерах.

## Что реализовано

- Загрузка PNG-текстур из `assets/` через `stb_image`.
- UV-координаты для граней параллелепипеда.
- Выбор одной из трёх albedo-текстур (stone, brick, metal) через ImGui.
- Отдельные material descriptor sets для вариантов материала.
- Один dynamic uniform buffer для всех draw calls; dynamic offset передаётся при `vkCmdBindDescriptorSets`.
- Вершинный и индексный буферы размещаются в GPU memory и загружаются через staging buffers.
- Blinn–Phong освещение из лабораторной №2.
- Анимированное многократное сэмплирование albedo по разным UV с временным смещением; включается флажком в UI и передаётся через push constants.
- Specular-текстура управляет интенсивностью блика.
- Emissive-текстура добавляется после расчёта освещения.
- UI для камеры, материала, источников света и визуализаторов источников.

## Сборка

Требуются Vulkan SDK (включая `glslc`), CMake 3.20+, Git и компилятор C++20.

Из корня папки `project`:

```powershell
cmake --preset default
cmake --build --preset default
```

Если используемый preset называется иначе, проверьте `cmake --list-presets`.

При первой конфигурации CMake загружает зависимости GLFW, vk-bootstrap, VMA, ImGui и stb_image. Запускайте исполняемый файл из корня проекта, чтобы относительные пути `assets/...` и `shaders/...` разрешались правильно.

## Управление

Все параметры меняются в окне ImGui:
- Camera — положение, yaw, pitch, FOV.
- Model and material — трансформации, выбор albedo, оттенок, shininess.
- Animated multi-sampling — включение временного многократного сэмплирования.
- Ambient and directional light, Point lights, Spot lights — настройки освещения.

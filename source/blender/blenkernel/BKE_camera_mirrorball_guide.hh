/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */
#pragma once

#include <cmath>

#include "BLI_index_range.hh"
#include "BLI_math_matrix.hh"
#include "DNA_camera_types.h"

namespace blender::camera {

/** A screen-parallel circle. The marker follows the projected camera-up axis. */
struct MirrorBallGuide {
  float3 center, right, up, back;
  float radius;

  static bool supports(const Camera &cam)
  {
    return cam.type == CAM_PANO && cam.panorama_type == CAM_PANORAMA_MIRRORBALL;
  }

  MirrorBallGuide(const float4x4 &camera_to_world, const float4x4 &view_to_world, float draw_size)
      : center(camera_to_world.location()),
        back(math::normalize(view_to_world.z_axis())),
        radius(draw_size)
  {
    const float3 camera_up = camera_to_world.y_axis();
    const float3 projected = camera_up - back * math::dot(camera_up, back);
    up = math::length_squared(projected) > 1e-8f ? math::normalize(projected) :
                                                   float3(view_to_world.y_axis());
    right = math::normalize(math::cross(up, back));
  }

  template<typename Fn> void outline(Fn &&append) const
  {
    constexpr int segments = 128;
    auto point = [&](int i) {
      const float angle = float(2 * M_PI) * float(i) / segments;
      return center + radius * (std::cos(angle) * right + std::sin(angle) * up);
    };
    for (const int i : IndexRange(segments)) {
      append(point(i), point(i + 1));
    }
  }
};

}  // namespace blender::camera

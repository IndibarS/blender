/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */
#pragma once

#include <algorithm>
#include <cmath>

#include "BLI_math_matrix.hh"
#include "DNA_camera_types.h"

namespace blender::camera {

struct CylindricalGuide {
  float start, end, bottom, top, radius;

  explicit CylindricalGuide(const Camera &cam)
      : start(cam.central_cylindrical_range_u_min),
        end(cam.central_cylindrical_range_u_max),
        bottom(cam.central_cylindrical_range_v_min / cam.central_cylindrical_radius *
               cam.drawsize),
        top(cam.central_cylindrical_range_v_max / cam.central_cylindrical_radius * cam.drawsize),
        radius(cam.drawsize)
  {
  }

  float3 point(float angle, float y) const
  {
    /* Match Cycles panorama axes and its negated longitude parameter. */
    return {std::sin(angle) * radius, y, -std::cos(angle) * radius};
  }

  float mid_angle() const { return (start + end) * 0.5f; }

  bool full() const { return std::abs(end - start) >= float(2.0 * M_PI) - 1e-5f; }

  template<typename Fn>
  void outline(const float3 &eye, bool perspective, Fn &&line) const
  {
    const float end_view = full() ? start + std::copysign(float(2.0 * M_PI), end - start) :
                                    end;
    for (const float y : {bottom, top}) {
      constexpr int segments = 96;
      for (int i = 0; i < segments; i++) {
        line(point(math::interpolate(start, end_view, float(i) / segments), y),
             point(math::interpolate(start, end_view, float(i + 1) / segments), y));
      }
    }
    if (!full()) {
      line(point(start, bottom), point(start, top));
      line(point(end, bottom), point(end, top));
    }

    const float distance = std::hypot(eye.x, eye.z);
    if (distance <= (perspective ? radius : 1e-6f)) {
      return;
    }
    const float alpha = std::atan2(eye.x, -eye.z);
    const float delta = perspective ? std::acos(radius / distance) : float(M_PI_2);
    const float span = std::abs(end_view - start);
    const float low = std::min(start, end_view);
    const float tau = float(2.0 * M_PI);
    for (const float angle : {alpha - delta, alpha + delta}) {
      const float t = angle - low;
      const float wrapped = t - tau * std::floor(t / tau);
      if (full() || (wrapped > 1e-5f && wrapped < span - 1e-5f)) {
        line(point(angle, bottom), point(angle, top));
      }
    }
  }

  static float3 local_eye(const float4x4 &mat, bool perspective, const float3 &view_origin,
                         const float3 &view_back)
  {
    return math::invert(float3x3(mat.view<3, 3>())) *
           (perspective ? view_origin - mat.location() : view_back);
  }
};

}  // namespace blender::camera

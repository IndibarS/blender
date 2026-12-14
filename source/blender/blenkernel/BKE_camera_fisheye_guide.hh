/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */
#pragma once

#include <algorithm>
#include <cmath>
#include <optional>

#include "BKE_camera_fisheye_polynomial_guide.hh"

#include "BLI_math_vector.hh"
#include "BLI_utildefines.hh"
#include "BLI_vector.hh"
#include "DNA_camera_types.h"
#include "DNA_scene_types.h"

namespace blender::camera {

/** Fisheye viewport coverage, using the same inverse projection as Cycles. */
struct FisheyeGuide {
  float radius;
  float half_fov;
  float sin_quarter_fov;
  bool equisolid;
  float2 low, high;
  std::optional<PolynomialFisheyeProjection> polynomial;

  static bool supports(const Camera &cam)
  {
    return cam.type == CAM_PANO &&
           ELEM(cam.panorama_type,
                CAM_PANORAMA_FISHEYE_EQUIDISTANT,
                CAM_PANORAMA_FISHEYE_EQUISOLID,
                CAM_PANORAMA_FISHEYE_LENS_POLYNOMIAL);
  }

  FisheyeGuide(const Camera &cam, const Scene &scene)
      : radius(cam.drawsize),
        half_fov(std::clamp(cam.fisheye_fov * 0.5f, 1e-5f, float(M_PI))),
        sin_quarter_fov(std::sin(half_fov * 0.5f)),
        equisolid(cam.panorama_type == CAM_PANORAMA_FISHEYE_EQUISOLID)
  {
    float2 dimensions(2.0f);
    const bool is_polynomial = cam.panorama_type == CAM_PANORAMA_FISHEYE_LENS_POLYNOMIAL;
    if (equisolid || is_polynomial) {
      /* Match blender_camera_sync: the fitted dimension retains the active sensor size. */
      const float x = std::max(float(scene.r.xsch) * scene.r.xasp, 1e-5f);
      const float y = std::max(float(scene.r.ysch) * scene.r.yasp, 1e-5f);
      const bool horizontal = cam.sensor_fit == CAMERA_SENSOR_FIT_HOR ||
                              (cam.sensor_fit == CAMERA_SENSOR_FIT_AUTO && x > y);
      const float sensor = cam.sensor_fit == CAMERA_SENSOR_FIT_VERT ? cam.sensor_y : cam.sensor_x;
      if (is_polynomial) {
        const float2 sensor_dimensions = (horizontal ? float2(1, y / x) : float2(x / y, 1)) * sensor;
        polynomial.emplace(cam, sensor_dimensions);
        low = polynomial->low;
        high = polynomial->high;
        return;
      }
      const float max_image_radius = std::max(2.0f * cam.fisheye_lens * sin_quarter_fov, 1e-5f);
      dimensions = (horizontal ? float2(1, y / x) : float2(x / y, 1)) *
                   (sensor / max_image_radius);
    }
    const float2 shift(cam.shiftx, cam.shifty);
    low = (shift - float2(0.5f)) * dimensions;
    high = (shift + float2(0.5f)) * dimensions;
  }

  bool in_frame(const float2 p) const
  {
    constexpr float eps = 1e-6f;
    return p.x >= low.x - eps && p.x <= high.x + eps &&
           p.y >= low.y - eps && p.y <= high.y + eps;
  }

  float3 to_sphere(const float2 p) const
  {
    const float r = math::length(p);
    if (r < 1e-8f) {
      return {0, 0, -radius};
    }
    const float t = std::min(r, 1.0f);
    const float angle = equisolid ? 2.0f * std::asin(t * sin_quarter_fov) : t * half_fov;
    const float2 xy = p * (std::sin(angle) * radius / r);
    return {xy.x, xy.y, -radius * std::cos(angle)};
  }

  bool covers(const float3 unit_direction) const
  {
    if (polynomial) {
      return polynomial->covers(unit_direction);
    }
    const float2 xy = unit_direction.xy();
    const float side = math::length(xy);
    const float theta = std::atan2(side, -unit_direction.z);
    if (theta > half_fov + 1e-6f) {
      return false;
    }
    if (side < 1e-8f) {
      return unit_direction.z < 0.0f && in_frame(float2(0));
    }
    const float r = equisolid ? std::sin(theta * 0.5f) / sin_quarter_fov : theta / half_fov;
    return in_frame(xy * (r / side));
  }

  template<typename Fn> void outline(const float3 eye, bool perspective, Fn &&append) const
  {
    if (!polynomial && (low.x > 1.0f || low.y > 1.0f || high.x < -1.0f || high.y < -1.0f)) {
      return;
    }
    auto add = [&](const float3 &a, const float3 &b) {
      if (math::length_squared(a - b) > 1e-12f * radius * radius) {
        append(a, b);
      }
    };
    constexpr float tau = float(2 * M_PI);
    if (polynomial) {
      polynomial->frame_boundary(add);
    }
    else {
      /* Walk the edge of the valid image: circular FOV cutoff plus the cropped film edges. */
      constexpr int segments = 128;
      Vector<float, segments + 9> angles;
      for (int i = 0; i <= segments; i++) {
        angles.append(tau * float(i) / segments);
      }
      auto add_angle = [&](const float u, const float v) {
        const float phi = std::atan2(v, u);
        angles.append(phi < 0.0f ? tau + phi : phi);
      };
      for (const float x : {low.x, high.x}) {
        if (std::abs(x) < 1.0f) {
          const float y = std::sqrt(1.0f - x * x);
          add_angle(x, y);
          add_angle(x, -y);
        }
      }
      for (const float y : {low.y, high.y}) {
        if (std::abs(y) < 1.0f) {
          const float x = std::sqrt(1.0f - y * y);
          add_angle(x, y);
          add_angle(-x, y);
        }
      }
      std::sort(angles.begin(), angles.end());
      auto disk_edge = [](float phi) { return float2(std::cos(phi), std::sin(phi)); };
      if (half_fov < float(M_PI) - 1e-6f) {
        for (const int i : IndexRange(angles.size() - 1)) {
          if (in_frame(disk_edge((angles[i] + angles[i + 1]) * 0.5f))) {
            add(to_sphere(disk_edge(angles[i])), to_sphere(disk_edge(angles[i + 1])));
          }
        }
      }
      for (const int axis : IndexRange(2)) {
        const int other = 1 - axis;
        for (const float fixed : {low[axis], high[axis]}) {
          if (std::abs(fixed) >= 1.0f) {
            continue;
          }
          const float edge = std::sqrt(1.0f - fixed * fixed);
          const float lo = std::max(-edge, low[other]);
          const float hi = std::min(edge, high[other]);
          if (lo >= hi) {
            continue;
          }
          float2 a(0), b(0);
          a[axis] = b[axis] = fixed;
          a[other] = lo;
          constexpr int curve_segments = 48;
          for (int i = 1; i <= curve_segments; i++) {
            b[other] = math::interpolate(lo, hi, float(i) / curve_segments);
            add(to_sphere(a), to_sphere(b));
            a = b;
          }
        }
      }
    }

    /* Tangent circle on the sphere, clipped to the same angular coverage. */
    const float distance = math::length(eye);
    if (distance <= (perspective ? radius : 1e-6f)) {
      return;
    }
    const float3 n = eye / distance;
    const float h = perspective ? radius / distance : 0.0f;
    const float3 axis = std::abs(n.z) < 0.9f ? float3(0, 0, 1) : float3(0, 1, 0);
    const float3 u = math::normalize(math::cross(n, axis)) * std::sqrt(1.0f - h * h);
    const float3 v = math::cross(n, u);
    auto tangent = [&](float phi) { return h * n + std::cos(phi) * u + std::sin(phi) * v; };
    constexpr int tangent_segments = 256;
    for (int i = 0; i < tangent_segments; i++) {
      float lo = tau * float(i) / tangent_segments;
      float hi = tau * float(i + 1) / tangent_segments;
      const bool start_inside = covers(tangent(lo));
      const bool end_inside = covers(tangent(hi));
      if (start_inside != end_inside) {
        const float edge_lo = lo;
        const float edge_hi = hi;
        for (int j = 0; j < 10; j++) {
          const float mid = (lo + hi) * 0.5f;
          (covers(tangent(mid)) == start_inside ? lo : hi) = mid;
        }
        const float crossing = (lo + hi) * 0.5f;
        lo = start_inside ? edge_lo : crossing;
        hi = start_inside ? crossing : edge_hi;
      }
      if (start_inside || end_inside) {
        add(radius * tangent(lo), radius * tangent(hi));
      }
    }
  }
};

}  // namespace blender::camera

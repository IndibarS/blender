/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */
#pragma once

#include <algorithm>
#include <array>
#include <cmath>

#include "BLI_index_range.hh"
#include "BLI_math_vector.hh"
#include "BLI_vector.hh"
#include "DNA_camera_types.h"

namespace blender::camera {

/** Cycles' signed radius-to-ray polynomial, with radii normalized to the sensor's far corner.
 * Splitting at extrema avoids relying on Newton iteration when the lens has multiple roots. */
struct PolynomialFisheyeProjection {
  std::array<double, 5> p;
  float2 low, high;
  float radius;
  double fov;
  struct Span {
    double lo, hi;
  };
  Vector<double, 5> turning;
  Vector<Span, 8> active;
  bool folds = false;

  static double evaluate(const std::array<double, 5> &c, double x, int degree = 4)
  {
    double val = c[degree];
    for (int i = degree - 1; i >= 0; i--) {
      val = val * x + c[i];
    }
    return val;
  }

  template<typename Fn>
  static double bisect(double lo, double hi, bool negative, Fn value, int steps = 36)
  {
    for (int i = 0; i < steps; i++) {
      const double mid = (lo + hi) * 0.5;
      (std::signbit(value(mid)) == negative ? lo : hi) = mid;
    }
    return (lo + hi) * 0.5;
  }

  static Vector<double, 6> roots(const std::array<double, 5> &c, int degree)
  {
    while (degree > 0 && c[degree] == 0.0) {
      degree--;
    }
    Vector<double, 6> result;
    if (degree == 0) {
      return result;
    }
    std::array<double, 5> derivative{};
    for (int i = 1; i <= degree; i++) {
      derivative[i - 1] = double(i) * c[i];
    }
    Vector<double, 6> stops = roots(derivative, degree - 1);
    stops.append(0.0);
    stops.append(1.0);
    std::sort(stops.begin(), stops.end());
    auto value = [&](double r) { return evaluate(c, r, degree); };
    double lo = 0;
    for (const double hi : stops) {
      const double a = value(lo), b = value(hi);
      if (hi > lo && std::abs(a) > 1e-10 && std::abs(b) > 1e-10 &&
          std::signbit(a) != std::signbit(b))
      {
        result.append(bisect(lo, hi, std::signbit(a), value));
      }
      if (hi > 1e-8 && hi < 1.0 - 1e-8 && std::abs(b) <= 1e-10 &&
          (result.is_empty() || hi - result.last() > 1e-8))
      {
        result.append(hi);
      }
      lo = hi;
    }
    return result;
  }

  PolynomialFisheyeProjection(const Camera &cam, const float2 dimensions)
      : radius(cam.drawsize), fov(std::max(double(cam.fisheye_fov) * 0.5, 1e-5))
  {
    const float2 shift(cam.shiftx, cam.shifty);
    low = (shift - float2(0.5f)) * dimensions;
    high = (shift + float2(0.5f)) * dimensions;
    const double far_corner = std::max(std::hypot(double(std::max(std::abs(low.x), std::abs(high.x))),
                                                  double(std::max(std::abs(low.y), std::abs(high.y)))),
                                       1e-8);
    low /= float(far_corner);
    high /= float(far_corner);
    const double near_corner = math::length(
        float2(std::max({low.x, -high.x, 0.0f}), std::max({low.y, -high.y, 0.0f})));
    p = {-double(cam.fisheye_polynomial_k0),
         -double(cam.fisheye_polynomial_k1) * far_corner,
         -double(cam.fisheye_polynomial_k2) * far_corner * far_corner,
         -double(cam.fisheye_polynomial_k3) * std::pow(far_corner, 3),
         -double(cam.fisheye_polynomial_k4) * std::pow(far_corner, 4)};
    const std::array<double, 5> derivative{p[1], 2 * p[2], 3 * p[3], 4 * p[4], 0};
    turning.append(near_corner);
    for (const double t : roots(derivative, 3)) {
      if (t > near_corner) {
        turning.append(t);
        /* An extremum inside the visible sensor indicates possible radial overlap. */
        folds |= std::abs(evaluate(p, t)) < fov;
      }
    }
    turning.append(1);
    for (const double t : roots(p, 4)) {
      folds |= t > near_corner;
    }
    for (const double t : turning) {
      folds |= std::abs(evaluate(p, t)) > M_PI && fov > M_PI;
    }

    Vector<double, 10> clipped{near_corner, 1.0};
    for (const double edge : {-fov, fov}) {
      auto c = p;
      c[0] -= edge;
      for (const double t : roots(c, 4)) {
        if (t > near_corner) {
          clipped.append(t);
        }
      }
    }
    std::sort(clipped.begin(), clipped.end());
    for (int i = 0; i + 1 < clipped.size(); i++) {
      const double a = clipped[i], b = clipped[i + 1];
      if (b - a > 1e-8 && std::abs(evaluate(p, (a + b) * 0.5)) <= fov + 1e-8) {
        if (!active.is_empty() && std::abs(active.last().hi - a) < 1e-8) {
          active.last().hi = b;
        }
        else {
          active.append({a, b});
        }
      }
    }
  }

  bool in_frame(float2 q) const
  {
    constexpr float eps = 2e-6f;
    return q.x >= low.x - eps && q.x <= high.x + eps &&
           q.y >= low.y - eps && q.y <= high.y + eps;
  }

  float3 to_sphere(float2 uv) const
  {
    const float r = math::length(uv);
    const double theta = evaluate(p, r);
    const float2 azimuth = r > 1e-8f ? uv / r : float2(0, 1);
    const float2 xy = azimuth * (radius * float(std::sin(theta)));
    return {xy.x, xy.y, -radius * float(std::cos(theta))};
  }

  bool covers(float3 dir) const
  {
    const float side = math::length(dir.xy());
    const double theta = std::atan2(double(side), -double(dir.z));
    const bool pole = side < 1e-7f;
    for (int k = -3; k <= 3; k++) {
      for (const double sign : {-1.0, 1.0}) {
        const double target = sign * theta + (2 * M_PI) * double(k);
        if (std::abs(target) > fov + 1e-7) {
          continue;
        }
        for (int i = 0; i + 1 < turning.size(); i++) {
          const double a = turning[i], b = turning[i + 1];
          const double va = evaluate(p, a) - target, vb = evaluate(p, b) - target;
          double r;
          if (std::abs(va) < 1e-8) {
            r = a;
          }
          else if (std::abs(vb) < 1e-8) {
            r = b;
          }
          else if (std::signbit(va) != std::signbit(vb)) {
            r = bisect(a, b, std::signbit(va), [&](double x) {
              return evaluate(p, x) - target;
            }, 24);
          }
          else {
            continue;
          }
          if (pole || in_frame(dir.xy() * float(sign * r / side))) {
            return true;
          }
        }
      }
    }
    return false;
  }

  template<typename Fn> void frame_boundary(Fn &&append) const
  {
    /* Each valid radial band contributes portions of the sensor edges and cutoff circles. */
    constexpr float tau = float(2 * M_PI);
    auto draw_circle = [&](float r) {
      if (r <= 1e-7f) {
        return;
      }
      constexpr int segments = 96;
      Vector<float, segments + 9> angles;
      for (int i = 0; i <= segments; i++) {
        angles.append(tau * float(i) / segments);
      }
      auto add_angle = [&](float x, float y) {
        const float a = std::atan2(y, x);
        angles.append(a < 0.0f ? tau + a : a);
      };
      for (const float x : {low.x, high.x}) {
        if (std::abs(x) < r) {
          const float y = std::sqrt(r * r - x * x);
          add_angle(x, y);
          add_angle(x, -y);
        }
      }
      for (const float y : {low.y, high.y}) {
        if (std::abs(y) < r) {
          const float x = std::sqrt(r * r - y * y);
          add_angle(x, y);
          add_angle(-x, y);
        }
      }
      std::sort(angles.begin(), angles.end());
      auto point = [&](float a) { return r * float2(std::cos(a), std::sin(a)); };
      for (int i = 0; i + 1 < angles.size(); i++) {
        if (in_frame(point((angles[i] + angles[i + 1]) * 0.5f))) {
          append(to_sphere(point(angles[i])), to_sphere(point(angles[i + 1])));
        }
      }
    };

    for (const Span band : active) {
      if (band.lo > turning.first() + 1e-7) {
        draw_circle(float(band.lo));
      }
      if (band.hi < 1.0 - 1e-7) {
        draw_circle(float(band.hi));
      }
      for (const int axis : IndexRange(2)) {
        const int other = 1 - axis;
        for (const float fixed : {low[axis], high[axis]}) {
          if (std::abs(fixed) >= band.hi) {
            continue;
          }
          const float outer = float(std::sqrt(band.hi * band.hi - fixed * fixed));
          const float inner = float(std::sqrt(std::max(0.0, band.lo * band.lo - fixed * fixed)));
          for (const float side : {-1.0f, 1.0f}) {
            const float lo = std::max(low[other], side < 0 ? -outer : inner);
            const float hi = std::min(high[other], side < 0 ? -inner : outer);
            if (lo >= hi) {
              continue;
            }
            float2 a(0), b(0);
            a[axis] = b[axis] = fixed;
            a[other] = lo;
            constexpr int segments = 48;
            for (int i = 1; i <= segments; i++) {
              b[other] = math::interpolate(lo, hi, float(i) / segments);
              append(to_sphere(a), to_sphere(b));
              a = b;
            }
          }
        }
      }
    }
  }
};

}  // namespace blender::camera

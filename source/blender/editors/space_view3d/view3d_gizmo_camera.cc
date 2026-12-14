/* SPDX-FileCopyrightText: 2023 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup spview3d
 */

#include "BLI_listbase.hh"
#include "BLI_math_matrix.hh"
#include "BLI_math_matrix_c.hh"
#include "BLI_math_vector_c.hh"
#include "BLI_rect.hh"
#include "BLI_utildefines.hh"
#include "BLI_vector.hh"

#include "BKE_camera.h"
#include "BKE_camera_cylindrical_guide.hh"
#include "BKE_context.hh"
#include "BKE_layer.hh"
#include "BKE_lib_id.hh"

#include "DNA_camera_types.h"
#include "DNA_object_types.h"

#include "ED_gizmo_library.hh"
#include "ED_screen.hh"
#include "ED_view3d.hh"

#include "GPU_immediate.hh"
#include "GPU_select.hh"
#include "GPU_state.hh"

#include "UI_resources.hh"

#include "MEM_guardedalloc.h"

#include "RNA_access.hh"

#include "WM_message.hh"
#include "WM_types.hh"
#include "WM_api.hh"

#include "DEG_depsgraph.hh"

#include "view3d_intern.hh" /* own include */

namespace blender {

/* -------------------------------------------------------------------- */
/** \name Camera Gizmos
 * \{ */

struct CameraGuideGizmo : wmGizmo {
  Camera *camera;
  int limit;
};

struct CubemapSizeDrag {
  float2 start_mouse;
  float2 pixels_to_radius;
  float start_radius;
};

static void cubemap_size_draw(const bContext * /*C*/, wmGizmo * /*gz*/)
{
  /* The overlay draws the visible wires. The gizmo only supplies their picking and drag behavior. */
}

static void cubemap_size_draw_select(const bContext *C, wmGizmo *gz, int select_id)
{
  const RegionView3D *rv3d = CTX_wm_region_view3d(C);
  wmGizmoProperty *prop = WM_gizmo_target_property_find(gz, "radius");
  if (!rv3d || !WM_gizmo_target_property_is_valid(prop)) {
    return;
  }
  const float radius = WM_gizmo_target_property_float_get(gz, prop);
  const float4x4 transform(gz->matrix_basis);
  Vector<float3> lines;
  auto add_line = [&](const float3 a, const float3 b) {
    lines.append(math::transform_point(transform, a * radius));
    lines.append(math::transform_point(transform, b * radius));
  };
  const Camera *cam = static_cast<const CameraGuideGizmo *>(gz)->camera;
  if (cam) {
    const camera::CylindricalGuide guide(*cam);
    const float3 eye = guide.local_eye(
        transform, rv3d->is_persp, float3(rv3d->viewinv[3]), float3(rv3d->viewinv[2]));
    guide.outline(eye, rv3d->is_persp, [&](float3 a, float3 b) {
      lines.append(math::transform_point(transform, a));
      lines.append(math::transform_point(transform, b));
    });
  }
  else {
    auto face_point = [](float u, float v) {
      return math::normalize(float3(std::tan(u * float(M_PI_4)),
                                    std::tan(v * float(M_PI_4)),
                                    -1.0f));
    };
    /* Match the border drawn by the camera overlay (no hits in the blank interior). */
    for (const float edge : {-1.0f, 1.0f}) {
      for (const int i : IndexRange(24)) {
        const float a = -1.0f + 2.0f * float(i) / 24;
        const float b = -1.0f + 2.0f * float(i + 1) / 24;
        add_line(face_point(a, edge), face_point(b, edge));
        add_line(face_point(edge, a), face_point(edge, b));
      }
    }

    /* Intersect the apparent tangent circle with the four face planes, as in the overlay shader. */
    const float3x3 local_to_world(transform.view<3, 3>());
    if (std::abs(math::determinant(local_to_world)) > 1e-12f) {
      const float3 to_eye = rv3d->is_persp ? float3(rv3d->viewinv[3]) - transform.location() :
                                           float3(rv3d->viewinv[2]);
      const float3 eye = math::invert(local_to_world) * to_eye;
      const float distance = math::length(eye);
      if (distance > (rv3d->is_persp ? radius : 0.0f)) {
        const float3 n = eye / distance;
        const float h = rv3d->is_persp ? radius / distance : 0.0f;
        const float3 axis = std::abs(n.z) < 0.9f ? float3(0, 0, 1) : float3(0, 1, 0);
        const float3 u = math::normalize(math::cross(n, axis)) * std::sqrt(1.0f - h * h);
        const float3 v = math::cross(n, u);
        const float3 center = n * h;
        auto circle_point = [&](int i) {
          const float angle = float(2.0 * M_PI) * float(i) / 128;
          return center + std::cos(angle) * u + std::sin(angle) * v;
        };
        for (const int i : IndexRange(128)) {
          const float3 a = circle_point(i);
          const float3 b = circle_point(i + 1);
          const float4 da = float4(a.x, -a.x, a.y, -a.y) + a.z;
          const float4 db = float4(b.x, -b.x, b.y, -b.y) + b.z;
          float first = 0.0f, last = 1.0f;
          for (const int plane : IndexRange(4)) {
            if ((da[plane] > 0.0f && db[plane] > 0.0f) ||
                (std::abs(da[plane]) < 1e-6f && std::abs(db[plane]) < 1e-6f))
            {
              last = 0.0f;
              break;
            }
            if (da[plane] > 0.0f) {
              first = std::max(first, da[plane] / (da[plane] - db[plane]));
            }
            else if (db[plane] > 0.0f) {
              last = std::min(last, da[plane] / (da[plane] - db[plane]));
            }
          }
          if (first < last) {
            add_line(math::interpolate(a, b, first), math::interpolate(a, b, last));
          }
        }
      }
    }
  }

  GPU_select_load_id(select_id);
  const uint pos = GPU_vertformat_attr_add(
      immVertexFormat(), "pos", gpu::VertAttrType::SFLOAT_32_32_32);
  immBindBuiltinProgram(GPU_SHADER_3D_POLYLINE_UNIFORM_COLOR);
  float viewport[4];
  GPU_viewport_size_get_f(viewport);
  immUniform2fv("viewportSize", &viewport[2]);
  immUniform1f("lineWidth", 7.0f);
  immUniformColor4f(1.0f, 1.0f, 1.0f, 1.0f);
  immBegin(GPU_PRIM_LINES, lines.size());
  for (const float3 &point : lines) {
    immVertex3fv(pos, point);
  }
  immEnd();
  immUnbindProgram();
}

static wmOperatorStatus cubemap_size_invoke(bContext *C, wmGizmo *gz, const wmEvent *event)
{
  wmGizmoProperty *prop = WM_gizmo_target_property_find(gz, "radius");
  float2 center;
  if (!WM_gizmo_target_property_is_valid(prop) ||
      ED_view3d_project_float_global(CTX_wm_region(C), gz->matrix_basis[3], center, V3D_PROJ_TEST_NOP) !=
          V3D_PROJ_RET_OK)
  {
    return OPERATOR_CANCELLED;
  }
  auto *drag = MEM_new_zeroed<CubemapSizeDrag>(__func__);
  drag->start_mouse = float2(float(event->mval[0]), float(event->mval[1]));
  drag->start_radius = WM_gizmo_target_property_float_get(gz, prop);
  const float2 radial = drag->start_mouse - center;
  const float dist_sq = math::length_squared(radial);
  drag->pixels_to_radius = dist_sq >= 64.0f ? radial * (drag->start_radius / dist_sq) :
                                             float2(0.0f, drag->start_radius / 80.0f);
  gz->interaction_data = drag;
  return OPERATOR_RUNNING_MODAL;
}

static wmOperatorStatus cubemap_size_modal(
    bContext *C, wmGizmo *gz, const wmEvent *event, eWM_GizmoFlagTweak flags)
{
  if (event->type == MOUSEMOVE && gz->interaction_data) {
    const auto &drag = *static_cast<const CubemapSizeDrag *>(gz->interaction_data);
    const float2 mouse(float(event->mval[0]), float(event->mval[1]));
    const float precision = (flags & WM_GIZMO_TWEAK_PRECISE) ? 0.1f : 1.0f;
    const float radius = drag.start_radius + precision *
                                              math::dot(mouse - drag.start_mouse,
                                                        drag.pixels_to_radius);
    WM_gizmo_target_property_float_set(
        C, gz, WM_gizmo_target_property_find(gz, "radius"), radius);
    ED_region_tag_redraw_editor_overlays(CTX_wm_region(C));
  }
  return OPERATOR_RUNNING_MODAL;
}

static void cubemap_size_exit(bContext *C, wmGizmo *gz, bool cancel)
{
  wmGizmoProperty *prop = WM_gizmo_target_property_find(gz, "radius");
  if (!WM_gizmo_target_property_is_valid(prop)) {
    return;
  }
  if (cancel && gz->interaction_data) {
    const auto &drag = *static_cast<const CubemapSizeDrag *>(gz->interaction_data);
    WM_gizmo_target_property_float_set(C, gz, prop, drag.start_radius);
  }
}

void VIEW3D_GT_cubemap_display_size(wmGizmoType *gzt)
{
  gzt->idname = "VIEW3D_GT_cubemap_display_size";
  gzt->struct_size = sizeof(CameraGuideGizmo);
  gzt->draw = cubemap_size_draw;
  gzt->draw_select = cubemap_size_draw_select;
  gzt->invoke = cubemap_size_invoke;
  gzt->modal = cubemap_size_modal;
  gzt->exit = cubemap_size_exit;
  WM_gizmotype_target_property_def(gzt, "radius", PROP_FLOAT, 1);
}


static const char *cylindrical_limit_property(const int limit)
{
  constexpr const char *properties[] = {"central_cylindrical_range_u_min",
                                         "central_cylindrical_range_u_max",
                                         "central_cylindrical_range_v_min",
                                         "central_cylindrical_range_v_max"};
  return properties[limit];
}

struct CylindricalLimitGeometry {
  float3 point, axis, side;
  float2 property_per_pixel;
  float pixels;
};

static bool cylindrical_limit_geometry(const bContext *C,
                                       const CameraGuideGizmo &gizmo,
                                       CylindricalLimitGeometry &geom)
{
  const RegionView3D *rv3d = CTX_wm_region_view3d(C);
  if (!rv3d || !gizmo.camera) {
    return false;
  }
  const camera::CylindricalGuide guide(*gizmo.camera);
  const float4x4 matrix(gizmo.matrix_basis);
  const bool longitude = gizmo.limit < 2;
  const float outward = gizmo.limit % 2 == 0 ? -1.0f : 1.0f;
  const float angle = longitude ? (gizmo.limit == 0 ? guide.start : guide.end) :
                                  guide.mid_angle();
  const float y = longitude ? (guide.bottom + guide.top) * 0.5f :
                              (gizmo.limit == 2 ? guide.bottom : guide.top);
  geom.point = math::transform_point(matrix, guide.point(angle, y));
  /* Project the local derivative to get drag sensitivity in radians or height units. */
  const float3 world_step = float3x3(matrix.view<3, 3>()) *
                            (longitude ?
                                 float3(std::cos(angle), 0.0f, std::sin(angle)) * guide.radius :
                                 float3(0, guide.radius / gizmo.camera->central_cylindrical_radius, 0));
  geom.pixels = ED_view3d_pixel_size_no_ui_scale(rv3d, geom.point);
  if (!std::isfinite(geom.pixels) || geom.pixels <= 0.0f ||
      math::length_squared(world_step) <= 1e-16f)
  {
    return false;
  }
  const float scale = 12.0f * geom.pixels / math::length(world_step);
  float2 a, b;
  const ARegion *region = CTX_wm_region(C);
  if (ED_view3d_project_float_global(region, geom.point, a, V3D_PROJ_TEST_NOP) !=
      V3D_PROJ_RET_OK)
  {
    return false;
  }
  const float3 step_point = geom.point + world_step * scale;
  const bool projected = ED_view3d_project_float_global(region, step_point, b,
                                                        V3D_PROJ_TEST_NOP) == V3D_PROJ_RET_OK;
  const float2 step = projected ? b - a : float2(0);
  const float length = math::length(step);
  const bool edge_on = length < 4.0f;
  const float2 direction = edge_on ? (longitude ? float2(1, 0) : float2(0, 1)) :
                                    step / length;
  geom.property_per_pixel = direction * (scale / std::max(length, 4.0f));
  const float3 view_x = float3(rv3d->viewinv[0]);
  const float3 view_y = float3(rv3d->viewinv[1]);
  geom.axis = outward * (view_x * direction.x + view_y * direction.y);
  geom.side = view_x * -direction.y + view_y * direction.x;
  return true;
}

static void cylindrical_limit_draw_impl(const bContext *C, wmGizmo *gz, const int select_id)
{
  CylindricalLimitGeometry g;
  if (!cylindrical_limit_geometry(C, *static_cast<const CameraGuideGizmo *>(gz), g)) {
    return;
  }
  const bool picking = select_id >= 0;
  if (picking) {
    GPU_select_load_id(select_id);
  }
  const uint pos = GPU_vertformat_attr_add(
      immVertexFormat(), "pos", gpu::VertAttrType::SFLOAT_32_32_32);
  immBindBuiltinProgram(GPU_SHADER_3D_UNIFORM_COLOR);
  const float *color = (gz->state & WM_GIZMO_STATE_HIGHLIGHT) ? gz->color_hi : gz->color;
  immUniformColor4f(color[0], color[1], color[2], 1.0f);
  const float3 base = g.point + 8.0f * g.pixels * g.axis;
  const float3 tip = g.point + (picking ? 24.0f : 20.0f) * g.pixels * g.axis;
  const float3 wing = (picking ? 8.0f : 5.0f) * g.pixels * g.side;
  immBegin(GPU_PRIM_TRIS, 3);
  immVertex3fv(pos, base - wing);
  immVertex3fv(pos, base + wing);
  immVertex3fv(pos, tip);
  immEnd();
  immUnbindProgram();
}

static void cylindrical_limit_draw(const bContext *C, wmGizmo *gz)
{
  cylindrical_limit_draw_impl(C, gz, -1);
}

static void cylindrical_limit_draw_select(const bContext *C, wmGizmo *gz, int select_id)
{
  cylindrical_limit_draw_impl(C, gz, select_id);
}

struct CylindricalDrag {
  float2 start_mouse, property_per_pixel;
  float initial;
};

static wmOperatorStatus cylindrical_limit_invoke(bContext *C, wmGizmo *gz, const wmEvent *event)
{
  CylindricalLimitGeometry g;
  wmGizmoProperty *prop = WM_gizmo_target_property_find(gz, "limit");
  if (!WM_gizmo_target_property_is_valid(prop) ||
      !cylindrical_limit_geometry(C, *static_cast<const CameraGuideGizmo *>(gz), g))
  {
    return OPERATOR_CANCELLED;
  }
  auto *drag = MEM_new<CylindricalDrag>(
      __func__,
      CylindricalDrag{float2(float(event->mval[0]), float(event->mval[1])),
                      g.property_per_pixel,
                      WM_gizmo_target_property_float_get(gz, prop)});
  gz->interaction_data = drag;
  return OPERATOR_RUNNING_MODAL;
}

static wmOperatorStatus cylindrical_limit_modal(
    bContext *C, wmGizmo *gz, const wmEvent *event, eWM_GizmoFlagTweak flags)
{
  if (event->type == MOUSEMOVE && gz->interaction_data) {
    const auto &widget = *static_cast<const CameraGuideGizmo *>(gz);
    const auto &drag = *static_cast<const CylindricalDrag *>(gz->interaction_data);
    const float2 mouse(float(event->mval[0]), float(event->mval[1]));
    const float precision = (flags & WM_GIZMO_TWEAK_PRECISE) ? 0.1f : 1.0f;
    float value = drag.initial + precision * math::dot(mouse - drag.start_mouse,
                                                         drag.property_per_pixel);
    const Camera &cam = *widget.camera;
    constexpr float tau = float(2.0 * M_PI);
    constexpr float min_span = 1e-4f;
    switch (widget.limit) {
      case 0:
        value = std::clamp(value, cam.central_cylindrical_range_u_max - tau,
                           cam.central_cylindrical_range_u_max - min_span);
        break;
      case 1:
        value = std::clamp(value, cam.central_cylindrical_range_u_min + min_span,
                           cam.central_cylindrical_range_u_min + tau);
        break;
      case 2:
        value = std::min(value, cam.central_cylindrical_range_v_max -
                                    min_span * cam.central_cylindrical_radius);
        break;
      case 3:
        value = std::max(value, cam.central_cylindrical_range_v_min +
                                    min_span * cam.central_cylindrical_radius);
        break;
    }
    WM_gizmo_target_property_float_set(C, gz, WM_gizmo_target_property_find(gz, "limit"), value);
    ED_region_tag_redraw_editor_overlays(CTX_wm_region(C));
  }
  return OPERATOR_RUNNING_MODAL;
}

static void cylindrical_limit_exit(bContext *C, wmGizmo *gz, bool cancel)
{
  if (cancel && gz->interaction_data) {
    const auto &drag = *static_cast<const CylindricalDrag *>(gz->interaction_data);
    WM_gizmo_target_property_float_set(
        C, gz, WM_gizmo_target_property_find(gz, "limit"), drag.initial);
  }
}

void VIEW3D_GT_cylindrical_limit(wmGizmoType *gzt)
{
  gzt->idname = "VIEW3D_GT_cylindrical_limit";
  gzt->struct_size = sizeof(CameraGuideGizmo);
  gzt->draw = cylindrical_limit_draw;
  gzt->draw_select = cylindrical_limit_draw_select;
  gzt->invoke = cylindrical_limit_invoke;
  gzt->modal = cylindrical_limit_modal;
  gzt->exit = cylindrical_limit_exit;
  WM_gizmotype_target_property_def(gzt, "limit", PROP_FLOAT, 1);
}

struct CameraWidgetGroup {
  wmGizmo *dop_dist;
  wmGizmo *focal_len;
  wmGizmo *ortho_scale;
  wmGizmo *cubemap_radius;
  wmGizmo *cylindrical_limits[4];
};

static bool WIDGETGROUP_camera_poll(const bContext *C, wmGizmoGroupType * /*gzgt*/)
{
  View3D *v3d = CTX_wm_view3d(C);
  if (v3d->gizmo_flag & (V3D_GIZMO_HIDE | V3D_GIZMO_HIDE_CONTEXT)) {
    return false;
  }
  if ((v3d->gizmo_show_camera & V3D_GIZMO_SHOW_CAMERA_LENS) == 0 &&
      (v3d->gizmo_show_camera & V3D_GIZMO_SHOW_CAMERA_DOF_DIST) == 0)
  {
    return false;
  }

  const Main *bmain = CTX_data_main(C);
  const Scene *scene = CTX_data_scene(C);
  ViewLayer *view_layer = CTX_data_view_layer(C);
  BKE_view_layer_synced_ensure(*bmain, scene, view_layer);
  Base *base = BKE_view_layer_active_base_get(view_layer);
  if (base && BASE_SELECTABLE(v3d, base)) {
    Object *ob = base->object;
    if (ob->type == OB_CAMERA) {
      const Camera *camera = id_cast<Camera *>(ob->data);
      /* TODO: support overrides. */
      if (BKE_id_is_editable(CTX_data_main(C), &camera->id)) {
        return true;
      }
    }
  }
  return false;
}

static void WIDGETGROUP_camera_setup(const bContext *C, wmGizmoGroup *gzgroup)
{
  const Main *bmain = CTX_data_main(C);
  const Scene *scene = CTX_data_scene(C);
  ViewLayer *view_layer = CTX_data_view_layer(C);
  BKE_view_layer_synced_ensure(*bmain, scene, view_layer);
  Object *ob = BKE_view_layer_active_object_get(view_layer);
  const float4x4 &ob_mat = ob->object_to_world();
  float dir[3];

  const wmGizmoType *gzt_arrow = WM_gizmotype_find("GIZMO_GT_arrow_3d", true);
  const wmGizmoType *gzt_cage2d = WM_gizmotype_find("GIZMO_GT_cage_2d", true);

  CameraWidgetGroup *cagzgroup = MEM_new_zeroed<CameraWidgetGroup>(__func__);
  gzgroup->customdata = cagzgroup;

  negate_v3_v3(dir, ob_mat.ptr()[2]);

  /* dof distance */
  {
    wmGizmo *gz;
    gz = cagzgroup->dop_dist = WM_gizmo_new_ptr(gzt_arrow, gzgroup, nullptr);
    RNA_enum_set(gz->ptr, "draw_style", ED_GIZMO_ARROW_STYLE_CROSS);
    WM_gizmo_set_flag(gz, WM_GIZMO_DRAW_HOVER | WM_GIZMO_DRAW_NO_SCALE, true);

    ui::theme::get_color_3fv(TH_GIZMO_A, gz->color);
    ui::theme::get_color_3fv(TH_GIZMO_HI, gz->color_hi);
  }

  /* focal length
   * - logic/calculations are similar to BKE_camera_view_frame_ex, better keep in sync */
  {
    wmGizmo *gz;
    gz = cagzgroup->focal_len = WM_gizmo_new_ptr(gzt_arrow, gzgroup, nullptr);
    gz->flag |= WM_GIZMO_DRAW_NO_SCALE;
    RNA_enum_set(gz->ptr, "draw_style", ED_GIZMO_ARROW_STYLE_CONE);
    RNA_enum_set(gz->ptr, "transform", ED_GIZMO_ARROW_XFORM_FLAG_CONSTRAINED);

    ui::theme::get_color_3fv(TH_GIZMO_PRIMARY, gz->color);
    ui::theme::get_color_3fv(TH_GIZMO_HI, gz->color_hi);

    gz = cagzgroup->ortho_scale = WM_gizmo_new_ptr(gzt_cage2d, gzgroup, nullptr);
    gz->flag |= WM_GIZMO_DRAW_NO_SCALE;
    RNA_enum_set(gz->ptr,
                 "transform",
                 ED_GIZMO_CAGE_XFORM_FLAG_SCALE | ED_GIZMO_CAGE_XFORM_FLAG_SCALE_UNIFORM);

    ui::theme::get_color_3fv(TH_GIZMO_PRIMARY, gz->color);
    ui::theme::get_color_3fv(TH_GIZMO_HI, gz->color_hi);
  }

  {
    wmGizmo *gz = cagzgroup->cubemap_radius = WM_gizmo_new(
        "VIEW3D_GT_cubemap_display_size", gzgroup, nullptr);
    WM_gizmo_set_flag(gz, WM_GIZMO_DRAW_MODAL | WM_GIZMO_DRAW_NO_SCALE, true);
    WM_gizmo_set_flag(gz, WM_GIZMO_HIDDEN, true);
  }

  for (const int i : IndexRange(4)) {
    wmGizmo *gz = cagzgroup->cylindrical_limits[i] = WM_gizmo_new(
        "VIEW3D_GT_cylindrical_limit", gzgroup, nullptr);
    static_cast<CameraGuideGizmo *>(gz)->limit = i;
    WM_gizmo_set_flag(gz, WM_GIZMO_DRAW_MODAL | WM_GIZMO_DRAW_NO_SCALE | WM_GIZMO_HIDDEN, true);
    ui::theme::get_color_3fv(TH_GIZMO_PRIMARY, gz->color);
    ui::theme::get_color_3fv(TH_GIZMO_HI, gz->color_hi);
  }

  /* All gizmos must perform undo. */
  for (wmGizmo &gz : gzgroup->gizmos) {
    WM_gizmo_set_flag(&gz, WM_GIZMO_NEEDS_UNDO, true);
  }
}

static void gizmo_orthoscale_prop_matrix_get(const wmGizmo * /*gz*/,
                                             wmGizmoProperty *gz_prop,
                                             void *value_p)
{
  BLI_assert(gz_prop->type->array_length == 16);
  float (*matrix)[4] = static_cast<float (*)[4]>(value_p);

  const bContext *C = static_cast<const bContext *>(gz_prop->custom_func.user_data);
  const Main *bmain = CTX_data_main(C);
  Scene *scene = CTX_data_scene(C);
  ViewLayer *view_layer = CTX_data_view_layer(C);
  BKE_view_layer_synced_ensure(*bmain, scene, view_layer);

  const Object *ob = static_cast<const Object *>(BKE_view_layer_active_object_get(view_layer));
  Camera *camera = id_cast<Camera *>(ob->data);

  float gizmo_scale = camera->ortho_scale;
  unit_m4(matrix);
  matrix[0][0] = gizmo_scale;
  matrix[1][1] = gizmo_scale;

  /* This needs to be included, because we overwrite the whole matrix.
   * We could investigate if the offset matrix could be added *afterwards*,
   * then this wouldn't be needed. */
  const float4x4 &ob_mat = ob->object_to_world();
  const float matrix_sign = is_negative_m4(ob_mat.ptr()) ? -1.0f : 1.0f;

  matrix[3][0] = camera->shiftx * gizmo_scale * -matrix_sign;
  matrix[3][1] = camera->shifty * gizmo_scale;
}

static void gizmo_orthoscale_prop_matrix_set(const wmGizmo * /*gz*/,
                                             wmGizmoProperty *gz_prop,
                                             const void *value_p)
{
  const float (*matrix)[4] = static_cast<const float (*)[4]>(value_p);
  BLI_assert(gz_prop->type->array_length == 16);

  const bContext *C = static_cast<const bContext *>(gz_prop->custom_func.user_data);
  const Main *bmain = CTX_data_main(C);
  Scene *scene = CTX_data_scene(C);
  ViewLayer *view_layer = CTX_data_view_layer(C);
  BKE_view_layer_synced_ensure(*bmain, scene, view_layer);

  const Object *ob = static_cast<const Object *>(BKE_view_layer_active_object_get(view_layer));
  Camera *camera = id_cast<Camera *>(ob->data);

  PointerRNA camera_ptr = RNA_pointer_create_discrete(&camera->id, RNA_Camera, camera);
  PropertyRNA *ortho_scale_prop = RNA_struct_find_property(&camera_ptr, "ortho_scale");

  float ortho_scale = len_v3(matrix[0]);
  RNA_property_float_set(&camera_ptr, ortho_scale_prop, ortho_scale);

  DEG_id_tag_update(&camera->id, ID_RECALC_PARAMETERS);
  RNA_property_update_main(CTX_data_main(C), scene, &camera_ptr, ortho_scale_prop);
}

static void WIDGETGROUP_camera_refresh(const bContext *C, wmGizmoGroup *gzgroup)
{
  if (!gzgroup->customdata) {
    return;
  }

  CameraWidgetGroup *cagzgroup = static_cast<CameraWidgetGroup *>(gzgroup->customdata);
  View3D *v3d = CTX_wm_view3d(C);
  const Main *bmain = CTX_data_main(C);
  const Scene *scene = CTX_data_scene(C);
  ViewLayer *view_layer = CTX_data_view_layer(C);
  BKE_view_layer_synced_ensure(*bmain, scene, view_layer);
  Object *ob = BKE_view_layer_active_object_get(view_layer);
  Camera *ca = id_cast<Camera *>(ob->data);
  const float4x4 &ob_mat = ob->object_to_world();
  float dir[3];

  PointerRNA camera_ptr = RNA_pointer_create_discrete(&ca->id, RNA_Camera, ca);

  const bool is_modal = WM_gizmo_group_is_modal(gzgroup);

  negate_v3_v3(dir, ob_mat.ptr()[2]);

  if ((ca->flag & CAM_SHOWLIMITS) && (v3d->gizmo_show_camera & V3D_GIZMO_SHOW_CAMERA_DOF_DIST)) {
    WM_gizmo_set_matrix_location(cagzgroup->dop_dist, ob_mat.location());
    WM_gizmo_set_matrix_rotation_from_yz_axis(cagzgroup->dop_dist, ob_mat.ptr()[1], dir);

    /* TODO: investigate why this doesn't work. */
    if (false) {
      WM_gizmo_set_scale(cagzgroup->dop_dist, ca->drawsize);
    }
    else {
      mul_v3_fl(cagzgroup->dop_dist->matrix_basis[0], ca->drawsize);
      mul_v3_fl(cagzgroup->dop_dist->matrix_basis[1], ca->drawsize);
    }
    WM_gizmo_set_flag(cagzgroup->dop_dist, WM_GIZMO_HIDDEN, false);

    /* Need to set property here for undo. TODO: would prefer to do this in _init. */
    PointerRNA camera_dof_ptr = RNA_pointer_create_discrete(
        &ca->id, RNA_CameraDOFSettings, &ca->dof);
    WM_gizmo_target_property_def_rna(
        cagzgroup->dop_dist, "offset", &camera_dof_ptr, "focus_distance", -1);
  }
  else {
    WM_gizmo_set_flag(cagzgroup->dop_dist, WM_GIZMO_HIDDEN, true);
  }

  const bool is_equiangular_cubemap = ca->type == CAM_PANO &&
                                      ca->panorama_type == CAM_PANORAMA_EQUIANGULAR_CUBEMAP_FACE;
  const bool is_cylindrical = ca->type == CAM_PANO &&
                              ca->panorama_type == CAM_PANORAMA_CENTRAL_CYLINDRICAL;
  wmGizmo *radius = cagzgroup->cubemap_radius;
  const RegionView3D *rv3d = CTX_wm_region_view3d(C);
  const bool is_camera_view = v3d->camera == ob && rv3d && rv3d->persp == RV3D_CAMOB;
  const bool has_stereo_overlay = v3d->camera == ob && (scene->r.scemode & R_MULTIVIEW) &&
                                  v3d->stereo3d_flag;
  const bool show_radius = (is_equiangular_cubemap || is_cylindrical) && !is_camera_view && !has_stereo_overlay &&
                           !(v3d->flag2 & V3D_HIDE_OVERLAYS) &&
                           !(v3d->overlay.flag & V3D_OVERLAY_HIDE_OBJECT_XTRAS) &&
                           (v3d->gizmo_show_camera & V3D_GIZMO_SHOW_CAMERA_LENS);
  WM_gizmo_set_flag(radius, WM_GIZMO_HIDDEN, !show_radius);
  for (const int i : IndexRange(4)) {
    wmGizmo *gz = cagzgroup->cylindrical_limits[i];
    const bool visible = show_radius && is_cylindrical;
    WM_gizmo_set_flag(gz, WM_GIZMO_HIDDEN, !visible);
    if (visible && !is_modal) {
      static_cast<CameraGuideGizmo *>(gz)->camera = ca;
      copy_m4_m4(gz->matrix_basis, ob_mat.ptr());
      normalize_m4(gz->matrix_basis);
      WM_gizmo_target_property_def_rna(gz, "limit", &camera_ptr, cylindrical_limit_property(i), -1);
    }
  }
  if (is_equiangular_cubemap || is_cylindrical) {
    /* The wire handle scales the guide without changing the projection. */
    WM_gizmo_set_flag(cagzgroup->focal_len, WM_GIZMO_HIDDEN, true);
    WM_gizmo_set_flag(cagzgroup->ortho_scale, WM_GIZMO_HIDDEN, true);
    if (show_radius && !is_modal) {
      static_cast<CameraGuideGizmo *>(radius)->camera = is_cylindrical ? ca : nullptr;
      copy_m4_m4(radius->matrix_basis, ob_mat.ptr());
      normalize_m4(radius->matrix_basis);
      WM_gizmo_target_property_def_rna(radius, "radius", &camera_ptr, "display_size", -1);
    }
    return;
  }

  /* TODO: make focal length/ortho ob_scale_inv widget optional. */
  const float aspx = float(scene->r.xsch) * scene->r.xasp;
  const float aspy = float(scene->r.ysch) * scene->r.yasp;
  const bool is_ortho = (ca->type == CAM_ORTHO);
  const int sensor_fit = BKE_camera_sensor_fit(ca->sensor_fit, aspx, aspy);
  /* Important to use camera value, not calculated fit since 'AUTO' uses width always. */
  const float sensor_size = BKE_camera_sensor_size(ca->sensor_fit, ca->sensor_x, ca->sensor_y);
  wmGizmo *widget = is_ortho ? cagzgroup->ortho_scale : cagzgroup->focal_len;
  /* Only for perspective cameras (orthographic cameras are not scaled). */
  float scale_matrix = 1.0f;
  {
    float offset[3];
    float aspect[2];

    WM_gizmo_set_flag(widget, WM_GIZMO_HIDDEN, false);
    WM_gizmo_set_flag(
        is_ortho ? cagzgroup->focal_len : cagzgroup->ortho_scale, WM_GIZMO_HIDDEN, true);

    /* account for lens shifting */
    offset[0] = ((ob->scale[0] > 0.0f) ? -2.0f : 2.0f) * ca->shiftx;
    offset[1] = 2.0f * ca->shifty;
    offset[2] = 0.0f;

    /* get aspect */
    aspect[0] = (sensor_fit == CAMERA_SENSOR_FIT_HOR) ? 1.0f : aspx / aspy;
    aspect[1] = (sensor_fit == CAMERA_SENSOR_FIT_HOR) ? aspy / aspx : 1.0f;

    unit_m4(widget->matrix_basis);

    blender::float3 gizmo_location;
    if (is_ortho) {
      float zscale_or_one = ob->scale[2] == 0.0f ? 1.0f : fabsf(ob->scale[2]);
      blender::float3 local_gizmo_location = blender::float3{
          0.0f, 0.0f, -1.0f * ca->drawsize / zscale_or_one};
      gizmo_location = blender::math::transform_point(ob_mat, local_gizmo_location);
    }
    else {
      gizmo_location = ob_mat.location();
    }
    WM_gizmo_set_matrix_location(widget, gizmo_location);

    const float *gizmo_y_axis = ob_mat.ptr()[1];
    WM_gizmo_set_matrix_rotation_from_yz_axis(widget, gizmo_y_axis, dir);

    if (is_ortho) {
      RNA_float_set_array(widget->ptr, "dimensions", aspect);

      /* Set the pivot for scaling. Handles the case where the lens shifting is not zero and the
       * gizmo should scale around the lens center instead of the gizmo center. */
      const float pivot[2] = {ca->shiftx, -ca->shifty};
      RNA_float_set_array(widget->ptr, "pivot", pivot);

      mul_v2_fl(offset, ca->ortho_scale * 0.5f);
      WM_gizmo_set_matrix_offset_location(widget, offset);
    }
    else {
      RNA_float_set_array(widget->ptr, "aspect", aspect);
      WM_gizmo_set_matrix_offset_location(widget, offset);

      const float ob_scale_inv[3] = {
          1.0f / len_v3(ob_mat.ptr()[0]),
          1.0f / len_v3(ob_mat.ptr()[1]),
          1.0f / len_v3(ob_mat.ptr()[2]),
      };
      const float ob_scale_uniform_inv = (ob_scale_inv[0] + ob_scale_inv[1] + ob_scale_inv[2]) /
                                         3.0f;
      scale_matrix = (ca->drawsize * 0.5f) / ob_scale_uniform_inv;
      mul_v3_fl(widget->matrix_basis[0], scale_matrix);
      mul_v3_fl(widget->matrix_basis[1], scale_matrix);
    }
  }

  /* Define & update properties.
   *
   * Check modal to prevent feedback loop for orthographic cameras,
   * where the range is based on the scale, see: #141667. */
  if (!is_modal) {
    if (is_ortho) {
      PropertyRNA *ortho_scale_prop = RNA_struct_find_property(&camera_ptr, "ortho_scale");
      const wmGizmoPropertyType *gz_prop_type = WM_gizmotype_target_property_find(widget->type,
                                                                                  "matrix");

      wmGizmoPropertyFnParams params{};
      params.value_get_fn = gizmo_orthoscale_prop_matrix_get;
      params.value_set_fn = gizmo_orthoscale_prop_matrix_set;
      params.range_get_fn = nullptr;
      params.user_data = (void *)C;
      // params.user_data = ob;

      WM_gizmo_target_property_def_func(widget, "matrix", &params);
      WM_gizmo_target_property_def_rna_ptr(
          widget, gz_prop_type, &camera_ptr, ortho_scale_prop, -1);
    }
    else {
      PropertyRNA *prop = RNA_struct_find_property(&camera_ptr, "lens");
      const wmGizmoPropertyType *gz_prop_type = WM_gizmotype_target_property_find(widget->type,
                                                                                  "offset");

      WM_gizmo_target_property_clear_rna_ptr(widget, gz_prop_type);

      float min, max, range;
      float step, precision;

      /* get property range */
      RNA_property_float_ui_range(&camera_ptr, prop, &min, &max, &step, &precision);
      range = max - min;

      ED_gizmo_arrow3d_set_range_fac(
          widget,
          scale_matrix * range /
              /* Half sensor, intentionally use sensor from camera and not calculated above. */
              (0.5f * sensor_size));

      WM_gizmo_target_property_def_rna_ptr(widget, gz_prop_type, &camera_ptr, prop, -1);
    }
  }

  /* This could be handled more elegantly (split into two gizmo groups). */
  if ((v3d->gizmo_show_camera & V3D_GIZMO_SHOW_CAMERA_LENS) == 0) {
    WM_gizmo_set_flag(cagzgroup->focal_len, WM_GIZMO_HIDDEN, true);
    WM_gizmo_set_flag(cagzgroup->ortho_scale, WM_GIZMO_HIDDEN, true);
  }
}

static void WIDGETGROUP_camera_message_subscribe(const bContext *C,
                                                 wmGizmoGroup *gzgroup,
                                                 wmMsgBus *mbus)
{
  ARegion *region = CTX_wm_region(C);
  const Main *bmain = CTX_data_main(C);
  const Scene *scene = CTX_data_scene(C);
  ViewLayer *view_layer = CTX_data_view_layer(C);
  BKE_view_layer_synced_ensure(*bmain, scene, view_layer);
  Object *ob = BKE_view_layer_active_object_get(view_layer);
  Camera *ca = id_cast<Camera *>(ob->data);

  wmMsgSubscribeValue msg_sub_value_gz_tag_refresh{};
  msg_sub_value_gz_tag_refresh.owner = region;
  msg_sub_value_gz_tag_refresh.user_data = gzgroup->parent_gzmap;
  msg_sub_value_gz_tag_refresh.notify = WM_gizmo_do_msg_notify_tag_refresh;

  {
    const PropertyRNA *props[] = {
        &rna_CameraDOFSettings_focus_distance,
        &rna_Camera_display_size,
        &rna_Camera_ortho_scale,
        &rna_Camera_sensor_fit,
        &rna_Camera_sensor_width,
        &rna_Camera_sensor_height,
        &rna_Camera_shift_x,
        &rna_Camera_shift_y,
        &rna_Camera_type,
        &rna_Camera_panorama_type,
        &rna_Camera_lens,
    };

    PointerRNA idptr = RNA_id_pointer_create(&ca->id);

    for (int i = 0; i < ARRAY_SIZE(props); i++) {
      WM_msg_subscribe_rna(mbus, &idptr, props[i], &msg_sub_value_gz_tag_refresh, __func__);
    }
  }

  /* Subscribe to render settings */
  {
    WM_msg_subscribe_rna_anon_prop(
        mbus, RenderSettings, resolution_x, &msg_sub_value_gz_tag_refresh);
    WM_msg_subscribe_rna_anon_prop(
        mbus, RenderSettings, resolution_y, &msg_sub_value_gz_tag_refresh);
    WM_msg_subscribe_rna_anon_prop(
        mbus, RenderSettings, pixel_aspect_x, &msg_sub_value_gz_tag_refresh);
    WM_msg_subscribe_rna_anon_prop(
        mbus, RenderSettings, pixel_aspect_y, &msg_sub_value_gz_tag_refresh);
  }
}

void VIEW3D_GGT_camera(wmGizmoGroupType *gzgt)
{
  gzgt->name = "Camera Widgets";
  gzgt->idname = "VIEW3D_GGT_camera";

  gzgt->flag = (WM_GIZMOGROUPTYPE_PERSISTENT | WM_GIZMOGROUPTYPE_3D | WM_GIZMOGROUPTYPE_DEPTH_3D);

  gzgt->poll = WIDGETGROUP_camera_poll;
  gzgt->setup = WIDGETGROUP_camera_setup;
  gzgt->setup_keymap = WM_gizmogroup_setup_keymap_generic_maybe_drag;
  gzgt->refresh = WIDGETGROUP_camera_refresh;
  gzgt->message_subscribe = WIDGETGROUP_camera_message_subscribe;
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name CameraView Gizmos
 * \{ */

struct CameraViewWidgetGroup {
  Scene *scene;
  bool is_camera;

  wmGizmo *border;

  struct {
    rctf *edit_border;
    rctf view_border;
    float roll;
    bool flipped_x;
  } state;
};

/* scale callbacks */
static void gizmo_render_border_prop_matrix_get(const wmGizmo * /*gz*/,
                                                wmGizmoProperty *gz_prop,
                                                void *value_p)
{
  float (*matrix)[4] = static_cast<float (*)[4]>(value_p);
  BLI_assert(gz_prop->type->array_length == 16);
  CameraViewWidgetGroup *viewgroup = static_cast<CameraViewWidgetGroup *>(
      gz_prop->custom_func.user_data);
  const rctf *border = viewgroup->state.edit_border;

  unit_m4(matrix);
  matrix[0][0] = BLI_rctf_size_x(border);
  matrix[1][1] = BLI_rctf_size_y(border);
  matrix[3][0] = BLI_rctf_cent_x(border);
  matrix[3][1] = BLI_rctf_cent_y(border);
}

static void gizmo_render_border_prop_matrix_set(const wmGizmo * /*gz*/,
                                                wmGizmoProperty *gz_prop,
                                                const void *value_p)
{
  const float (*matrix)[4] = static_cast<const float (*)[4]>(value_p);
  CameraViewWidgetGroup *viewgroup = static_cast<CameraViewWidgetGroup *>(
      gz_prop->custom_func.user_data);
  rctf *border = viewgroup->state.edit_border;
  BLI_assert(gz_prop->type->array_length == 16);

  rctf rect{};
  rect.xmin = 0;
  rect.ymin = 0;
  rect.xmax = 1;
  rect.ymax = 1;
  BLI_rctf_resize(border, len_v3(matrix[0]), len_v3(matrix[1]));
  BLI_rctf_recenter(border, matrix[3][0], matrix[3][1]);
  BLI_rctf_isect(&rect, border, border);

  if (viewgroup->is_camera) {
    DEG_id_tag_update(&viewgroup->scene->id, ID_RECALC_SYNC_TO_EVAL);
  }
}

static bool WIDGETGROUP_camera_view_poll(const bContext *C, wmGizmoGroupType * /*gzgt*/)
{
  const Main *bmain = CTX_data_main(C);
  Scene *scene = CTX_data_scene(C);

  /* This is just so the border isn't always in the way,
   * stealing mouse clicks from regular usage.
   * We could change the rules for when to show. */
  {
    ViewLayer *view_layer = CTX_data_view_layer(C);
    BKE_view_layer_synced_ensure(*bmain, scene, view_layer);
    if (scene->camera != BKE_view_layer_active_object_get(view_layer)) {
      return false;
    }
  }

  View3D *v3d = CTX_wm_view3d(C);
  if (v3d->gizmo_flag & (V3D_GIZMO_HIDE | V3D_GIZMO_HIDE_CONTEXT)) {
    return false;
  }

  ARegion *region = CTX_wm_region(C);
  RegionView3D *rv3d = static_cast<RegionView3D *>(region->regiondata);
  if (rv3d->persp == RV3D_CAMOB) {
    if (scene->r.mode & R_BORDER) {
      /* TODO: support overrides. */
      if (BKE_id_is_editable(CTX_data_main(C), &scene->id)) {
        return true;
      }
    }
  }
  else if (v3d->flag2 & V3D_RENDER_BORDER) {
    return true;
  }
  return false;
}

static void WIDGETGROUP_camera_view_setup(const bContext * /*C*/, wmGizmoGroup *gzgroup)
{
  CameraViewWidgetGroup *viewgroup = MEM_new<CameraViewWidgetGroup>(__func__);

  viewgroup->border = WM_gizmo_new("GIZMO_GT_cage_2d", gzgroup, nullptr);

  RNA_enum_set(viewgroup->border->ptr,
               "transform",
               ED_GIZMO_CAGE_XFORM_FLAG_TRANSLATE | ED_GIZMO_CAGE_XFORM_FLAG_SCALE);
  /* Box style is more subtle in this case. */
  RNA_enum_set(viewgroup->border->ptr, "draw_style", ED_GIZMO_CAGE2D_STYLE_BOX);

  WM_gizmo_set_scale(viewgroup->border, 10.0f / 0.15f);

  gzgroup->customdata = viewgroup;

  /* NOTE: #WM_GIZMO_NEEDS_UNDO is set on refresh and depends on modifying a camera object. */
}

static void WIDGETGROUP_camera_view_draw_prepare(const bContext *C, wmGizmoGroup *gzgroup)
{
  CameraViewWidgetGroup *viewgroup = static_cast<CameraViewWidgetGroup *>(gzgroup->customdata);

  ARegion *region = CTX_wm_region(C);
  /* Drawing code should happen with fully evaluated graph. */
  Depsgraph *depsgraph = CTX_data_expect_evaluated_depsgraph(C);
  RegionView3D *rv3d = static_cast<RegionView3D *>(region->regiondata);
  if (rv3d->persp == RV3D_CAMOB) {
    Scene *scene = CTX_data_scene(C);
    View3D *v3d = CTX_wm_view3d(C);
    viewgroup->state.view_border = BKE_camera_view_border(
        scene, depsgraph, v3d, rv3d, region->winx, region->winy, false, false, true);
    viewgroup->state.roll = rv3d->camroll;
    viewgroup->state.flipped_x = (rv3d->rflag & RV3D_FLIP_X) != 0;
  }
  else {
    rctf rect{};
    rect.xmin = 0;
    rect.ymin = 0;
    rect.xmax = region->winx;
    rect.ymax = region->winy;
    viewgroup->state.view_border = rect;
    viewgroup->state.roll = 0.0f;
    viewgroup->state.flipped_x = false;
  }

  wmGizmo *gz = viewgroup->border;
  unit_m4(gz->matrix_space);
  mul_v3_fl(gz->matrix_space[0], BLI_rctf_size_x(&viewgroup->state.view_border));
  mul_v3_fl(gz->matrix_space[1], BLI_rctf_size_y(&viewgroup->state.view_border));
  gz->matrix_space[3][0] = viewgroup->state.view_border.xmin;
  gz->matrix_space[3][1] = viewgroup->state.view_border.ymin;

  /* Apply roll and flip. */
  if (viewgroup->state.roll != 0.0f || viewgroup->state.flipped_x) {
    const int center_x = region->winx / 2;
    const int center_y = region->winy / 2;
    gz->matrix_space[3][0] -= center_x;
    gz->matrix_space[3][1] -= center_y;

    transpose_m4(gz->matrix_space);
    rotate_m4(gz->matrix_space, 'Z', -viewgroup->state.roll);

    /* Apply flip. */
    if (viewgroup->state.flipped_x) {
      negate_v4(gz->matrix_space[0]);
    }

    transpose_m4(gz->matrix_space);

    gz->matrix_space[3][0] += center_x;
    gz->matrix_space[3][1] += center_y;
  }
}

static void WIDGETGROUP_camera_view_refresh(const bContext *C, wmGizmoGroup *gzgroup)
{
  CameraViewWidgetGroup *viewgroup = static_cast<CameraViewWidgetGroup *>(gzgroup->customdata);

  View3D *v3d = CTX_wm_view3d(C);
  ARegion *region = CTX_wm_region(C);
  RegionView3D *rv3d = static_cast<RegionView3D *>(region->regiondata);
  Scene *scene = CTX_data_scene(C);

  viewgroup->scene = scene;

  {
    wmGizmo *gz = viewgroup->border;
    WM_gizmo_set_flag(gz, WM_GIZMO_HIDDEN, false);

    RNA_enum_set(viewgroup->border->ptr,
                 "transform",
                 ED_GIZMO_CAGE_XFORM_FLAG_TRANSLATE | ED_GIZMO_CAGE_XFORM_FLAG_SCALE);

    if (rv3d->persp == RV3D_CAMOB) {
      viewgroup->state.edit_border = &scene->r.border;
      viewgroup->is_camera = true;
      viewgroup->state.roll = rv3d->camroll;
      viewgroup->state.flipped_x = (rv3d->rflag & RV3D_FLIP_X) != 0;
    }
    else {
      viewgroup->state.edit_border = &v3d->render_border;
      viewgroup->is_camera = false;
      viewgroup->state.roll = 0.0f;
      viewgroup->state.flipped_x = false;
    }

    wmGizmoPropertyFnParams params{};
    params.value_get_fn = gizmo_render_border_prop_matrix_get;
    params.value_set_fn = gizmo_render_border_prop_matrix_set;
    params.range_get_fn = nullptr;
    params.user_data = viewgroup;
    WM_gizmo_target_property_def_func(gz, "matrix", &params);

    WM_gizmo_set_flag(gz, WM_GIZMO_NEEDS_UNDO, viewgroup->is_camera);
  }
}

void VIEW3D_GGT_camera_view(wmGizmoGroupType *gzgt)
{
  gzgt->name = "Camera View Widgets";
  gzgt->idname = "VIEW3D_GGT_camera_view";

  gzgt->flag = (WM_GIZMOGROUPTYPE_PERSISTENT | WM_GIZMOGROUPTYPE_SCALE);

  gzgt->poll = WIDGETGROUP_camera_view_poll;
  gzgt->setup = WIDGETGROUP_camera_view_setup;
  gzgt->draw_prepare = WIDGETGROUP_camera_view_draw_prepare;
  gzgt->refresh = WIDGETGROUP_camera_view_refresh;
}

/** \} */

}  // namespace blender

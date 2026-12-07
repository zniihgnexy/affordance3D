"""Action-guidance stills (scripts/make_ar_guidance.py): the geometry on synthetic parts, the projection, the values table
and the drawing. MuJoCo and RoboCasa are not needed; the check module's own tests are skipped without MuJoCo."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from affordance3d.arsim import camera as C
from affordance3d.experiment import load_config
from report import ar_guidance as G
from report import ar_guidance_draw as D

REPO = Path(__file__).resolve().parents[1]
CONFIG = load_config(REPO / "configs/report/ar_guidance.yaml")
SIM = load_config(REPO / CONFIG["sim_config"])
TEXT, GEO = CONFIG["text"], CONFIG["geometry"]
UP = np.array(GEO["up"])


def _part(joint, axis, pivot, thetas, box_before, box_now, name="p", unit=None):
    visit = lambda theta, box: {"theta": theta, "axis_world": axis, "pivot_world": pivot, "aabb_world": box}  # noqa: E731
    return {"id": 1, "name": name, "joint_type": joint, "unit": unit or ("m" if joint == "prismatic" else "rad"),
            "visits": [visit(thetas[0], box_before), visit(thetas[1], box_now)]}


def _drawer():
    """Closed drawer front at x = 2.1; pulled out 0.29 m along +x (axis -x, theta -0.29), handle on its front."""
    return _part("prismatic", [-1.0, 0.0, 0.0], [2.1, -4.4, 0.2], (0.0, -0.29), [[1.5, -4.7, 0.05], [2.1, -4.1, 0.34]],
                 [[1.79, -4.7, 0.05], [2.39, -4.1, 0.34]], "drawer_slidejoint")


HANDLE = (np.array([2.36, -4.53, 0.177]), np.array([2.39, -4.32, 0.217]))  # a bar on the pulled-out front


def _door():
    """Door hinged at x = 3.0, free edge at x = 3.5 when closed, opened by theta = -1.0 rad about +z."""
    return _part("revolute", [0.0, 0.0, 1.0], [3.0, -0.99, 0.5], (0.0, -1.0), [[3.0, -1.0, 0.1], [3.5, -0.98, 0.9]],
                 [[2.98, -1.0, 0.1], [3.3, -0.4, 0.9]], "cab_doorhinge")


PANEL = (np.array([3.0, -1.0, 0.1]), np.array([3.5, -0.98, 0.9]))
EYE = np.array([3.2, -3.0, 1.5])  # looks at the door's -y face


def _object():
    return {"id": 9, "name": "obj_00", "category": "shaker", "unit": None,
            "visits": [{"pos": [2.4, -0.5, 0.97], "aabb_world": [[2.35, -0.55, 0.92], [2.45, -0.45, 1.02]]},
                       {"pos": [1.35, -4.33, 0.97], "aabb_world": [[1.30, -4.38, 0.92], [1.40, -4.28, 1.02]]}]}


# ---------------------------------------------------------------------------------------------------- projection
def test_projection_puts_the_target_in_the_middle_and_keeps_sides():
    cam = G.camera_of({"eye": [0.0, 0.0, 1.5], "target": [3.0, 1.0, 0.5], "fovy_deg": 60}, 1280, 720)
    assert cam.project(np.array([3.0, 1.0, 0.5]))[0, :2] == pytest.approx([640.0, 360.0])
    assert cam.project(np.array([3.0, 1.0, 0.5]))[0, 2] == pytest.approx(np.linalg.norm([3.0, 1.0, -1.0]))
    x, y, depth = cam.project(cam.eye + cam.forward * 2 + 0.2 * cam.right + 0.1 * cam.up)[0]
    assert (x, y, depth) == pytest.approx((640 + 623.538 * 0.1, 360 - 623.538 * 0.05, 2.0), abs=1e-2)  # f = 360 / tan(30 deg)
    assert cam.project(cam.eye - cam.forward)[0, 2] < 0  # behind the eye
    assert cam.in_frame(cam.eye + cam.forward) and not cam.in_frame(cam.eye - cam.forward)


def test_projection_agrees_with_the_viewers_view_project_up_to_the_y_flip():
    view = C.look_at(np.array([3.4, -5.8, 1.45]), np.array([2.1, -4.42, 0.25]), 60.0)
    cam = G.Cam.of(view, 1280, 720)
    for point in ([2.4, -4.4, 0.2], [1.8, -4.1, 0.3], [2.1, -4.9, 0.05]):
        x, y_bottom = view.project(np.array(point), 1280, 720)
        assert cam.project(np.array(point))[0, :2] == pytest.approx([x, 720 - y_bottom])


def test_ray_inverts_project():
    cam = G.camera_of({"eye": [3.4, -5.8, 1.45], "target": [2.1, -4.42, 0.25], "fovy_deg": 60}, 1280, 720)
    point = np.array([2.4, -4.4, 0.2])
    x, y, depth = cam.project(point)[0]
    assert cam.eye + cam.ray(x, y) * np.linalg.norm(point - cam.eye) == pytest.approx(point, abs=1e-9)


# ---------------------------------------------------------------------------------------------------- the drawer
def test_drawer_contact_is_on_the_handles_outer_face_and_the_arrow_is_as_long_as_the_joint_change():
    g = G.drawer_guidance(_drawer(), HANDLE, TEXT)
    assert g.contact == pytest.approx([2.39, -4.425, 0.197])  # the handle's centre line, on its outermost (+x) face
    assert g.normal == pytest.approx([1.0, 0.0, 0.0])
    assert g.delta == pytest.approx(0.29) and g.amount == pytest.approx(29.0) and g.amount_unit == "cm"
    assert np.linalg.norm(g.path[-1] - g.path[0]) == pytest.approx(g.delta)  # arrow length = delta
    assert g.path[0] == pytest.approx(g.contact)
    assert g.path[-1] - g.path[0] == pytest.approx([-0.29, 0.0, 0.0])  # pushed in, to the closed pose
    assert g.label == "Push 29 cm to close (restore)"


def test_drawer_ghost_is_the_closed_pose_and_the_arrow_ends_where_the_handle_is_when_closed():
    part = _drawer()
    g = G.drawer_guidance(part, HANDLE, TEXT)
    assert g.ghost_box[0] == pytest.approx([1.5, -4.7, 0.05]) and g.ghost_box[1] == pytest.approx([2.1, -4.1, 0.34])
    closed_handle = (HANDLE[0] - [0.29, 0, 0], HANDLE[1] - [0.29, 0, 0])  # the handle moves with the drawer
    assert g.path[-1] == pytest.approx(G.outer_face_point(closed_handle, np.array([1.0, 0.0, 0.0])))
    assert g.extra["front_face_centre_from_aabb"][0] == pytest.approx(2.39)  # the meta.json-only cross-check: same plane


# ---------------------------------------------------------------------------------------------------- the door
def test_door_hotspot_sits_inside_the_free_edge_on_the_face_the_camera_sees():
    g = G.door_guidance(_door(), PANEL, EYE, TEXT, 0.04, 41)
    pivot = np.array([3.0, -0.99, 0.5])
    closed = g.extra["contact_closed_pose"]
    assert closed == pytest.approx([3.46, -1.0, 0.5], abs=0.01)  # 4 cm inside the free edge, the -y face (toward the eye), mid height
    assert g.extra["free_edge_radius"] == pytest.approx(np.hypot(0.5, 0.01))  # the panel's far corner from the hinge axis
    assert g.extra["radius"] == pytest.approx(g.extra["free_edge_radius"] - 0.04)
    assert np.linalg.norm((closed - pivot)[:2]) == pytest.approx(g.extra["radius"], abs=0.001)
    assert g.normal == pytest.approx([np.sin(-1.0), -np.cos(-1.0), 0.0])  # the face normal (0, -1, 0) turned by theta = -1 rad
    away = G.door_guidance(_door(), PANEL, np.array([3.2, 3.0, 1.5]), TEXT, 0.04, 41)
    assert away.extra["contact_closed_pose"][1] == pytest.approx(-0.98, abs=0.01)  # the other face: the camera is on the +y side


def test_door_arc_runs_about_the_hinge_and_ends_at_the_closed_pose_contact():
    g = G.door_guidance(_door(), PANEL, EYE, TEXT, 0.04, 41)
    pivot = np.array([3.0, -0.99, 0.5])
    assert len(g.path) == 41
    radius = np.linalg.norm(g.path[:, :2] - pivot[:2], axis=1)
    assert radius == pytest.approx(np.full(41, radius[0]), abs=1e-9)  # a circle about the hinge
    assert g.path[:, 2] == pytest.approx(np.full(41, 0.5))
    assert g.path[-1] == pytest.approx(g.extra["contact_closed_pose"])  # arc end = the contact in the closed pose
    assert g.path[0] == pytest.approx(g.contact)
    a0, a1 = (g.path[i, :2] - pivot[:2] for i in (0, -1))
    assert np.arctan2(a1[1], a1[0]) - np.arctan2(a0[1], a0[0]) == pytest.approx(1.0)  # closing swing = +1.0 rad (right-hand)
    assert g.delta == pytest.approx(1.0) and g.amount == pytest.approx(np.degrees(1.0)) and g.amount_unit == "deg"
    assert g.label == f"Close: swing {np.degrees(1.0):.0f}° about hinge"


def test_door_contact_in_the_open_pose_is_the_closed_contact_turned_by_theta():
    g = G.door_guidance(_door(), PANEL, EYE, TEXT, 0.04, 41)
    pivot = np.array([3.0, -0.99, 0.5])
    rel = g.extra["contact_closed_pose"] - pivot
    c, s = np.cos(-1.0), np.sin(-1.0)  # theta = -1.0 rad about +z
    assert g.contact == pytest.approx(pivot + [c * rel[0] - s * rel[1], s * rel[0] + c * rel[1], rel[2]])


# ---------------------------------------------------------------------------------------------------- the object
def test_object_target_is_the_foot_of_its_box_and_the_old_place_is_kept():
    g = G.object_guidance(_object(), TEXT, SIM["overlay"]["names"]["objects"], GEO["object_foot_lift_m"], UP)
    assert g.contact == pytest.approx([1.35, -4.33, 0.92 + 0.004])
    assert g.extra["foot_old"] == pytest.approx([2.4, -0.5, 0.924])
    assert g.extra["top_now"] == pytest.approx([1.35, -4.33, 1.02])
    assert g.amount == pytest.approx(np.linalg.norm([1.05, 3.83, 0.0])) and g.amount_unit == "m"
    assert g.label == f"Shaker: now here (moved {g.amount:.1f} m)"


# ---------------------------------------------------------------------------------------------------- values table
def test_record_puts_the_drawn_value_next_to_metas_and_the_camera_next_to_both():
    part = _drawer()
    spec = {"name": "guidance_restore_drawer", "pair": "pair_x", "eye": [3.4, -5.8, 1.45], "target": [2.1, -4.42, 0.25],
            "fovy_deg": 60}
    cam = G.camera_of(spec, 1280, 720)
    change = {"category": "articulation", "target": part["name"], "delta": -0.29, "unit": "m"}
    row = G.record_of(G.drawer_guidance(part, HANDLE, TEXT), cam, spec, part, change)
    assert json.loads(json.dumps(row)) == row  # plain JSON
    assert row["drawn"]["amount"] == pytest.approx(29.0) and row["meta_json"]["amount"] == pytest.approx(29.0)
    assert row["meta_json"]["diff_drawn_minus_meta"] == pytest.approx(0.0)
    assert row["meta_json"]["theta_before"] == 0.0 and row["meta_json"]["theta_now"] == -0.29
    assert row["pixels"]["contact"] == pytest.approx(cam.project(np.array([2.39, -4.425, 0.197]))[0, :2], abs=0.01)
    assert row["camera"]["intrinsics"]["fx"] == pytest.approx(623.538, abs=1e-3) and row["camera"]["eye"] == [3.4, -5.8, 1.45]
    assert row["image"] == "guidance_restore_drawer.png" and row["image_plain"] == "guidance_restore_drawer_plain.png"
    assert G.amount_in_meta({"unit": "rad"}, {"delta": -1.178291}) == pytest.approx(67.5111, abs=1e-3)
    assert G.amount_in_meta({"unit": None}, {"distance_m": 4.000521}) == pytest.approx(4.000521)


def test_outer_face_point_and_corners():
    box = (np.array([0.0, 0.0, 0.0]), np.array([2.0, 1.0, 1.0]))
    assert G.outer_face_point(box, np.array([1.0, 0.0, 0.0])) == pytest.approx([2.0, 0.5, 0.5])
    assert G.outer_face_point(box, np.array([0.0, -1.0, 0.0])) == pytest.approx([1.0, 0.0, 0.5])
    corners = G.box_corners(*box)
    assert corners.shape == (8, 3) and corners.min(axis=0) == pytest.approx([0, 0, 0]) and corners.max(axis=0) == pytest.approx([2, 1, 1])


# ---------------------------------------------------------------------------------------------------- drawing
FONTS = [p for p in CONFIG["font"]["files"] if Path(p).exists()]


@pytest.mark.skipif(not FONTS, reason="no Mac system font from the config's font.files here")
def test_every_kind_draws_on_a_blank_frame_and_the_plain_one_has_only_the_badge():
    cam = G.camera_of({"eye": [3.4, -5.8, 1.45], "target": [2.1, -4.42, 0.25], "fovy_deg": 60}, 1280, 720)
    blank = Image.new("RGB", (1280, 720), (120, 120, 120))
    badge = SIM["overlay"]["text"]["badge"]
    guides = [G.drawer_guidance(_drawer(), HANDLE, TEXT), G.door_guidance(_door(), PANEL, EYE, TEXT, 0.04, 41),
              G.object_guidance(_object(), TEXT, {}, 0.004, UP)]
    for g in guides:
        overlay, plain = D.render_still(g, cam, blank, CONFIG["style"], TEXT, FONTS, badge)
        a, b = np.asarray(overlay).astype(int), np.asarray(plain).astype(int)
        assert overlay.size == plain.size == (1280, 720)
        assert (a != b).any() and (b != 120).any()  # something is drawn; the plain one has the badge
        corner = np.zeros((720, 1280), bool)
        corner[:60, 640:] = True  # the badge: top right
        assert not (b != 120)[~corner].any(), g.kind  # nothing but the badge on the plain still


def test_circle_points_are_on_the_circle_in_the_plane():
    pts = D.circle_points([1.0, 2.0, 3.0], [0.0, 0.0, 2.0], 0.5, 16)
    assert np.linalg.norm(pts - [1.0, 2.0, 3.0], axis=1) == pytest.approx(np.full(16, 0.5))
    assert pts[:, 2] == pytest.approx(np.full(16, 3.0))


# ---------------------------------------------------------------------------------------------------- config, script
def _script():
    spec = importlib.util.spec_from_file_location("make_ar_guidance", REPO / "scripts" / "make_ar_guidance.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_config_views_are_drawable_and_survive_the_json_run_record():
    assert json.loads(json.dumps(CONFIG)) == CONFIG  # run_folder compares the config with its JSON copy
    assert {v["kind"] for v in CONFIG["views"]} == set(D.DRAW)
    assert _script().pairs_of(CONFIG) == ["pair_0085", "pair_0092"]
    assert {v["pair"] for v in CONFIG["views"]} <= set(SIM["pairs"])
    assert len({v["name"] for v in CONFIG["views"]}) == len(CONFIG["views"])
    assert "Illustration: simulator ground truth, not method output" == SIM["overlay"]["text"]["badge"]


def test_publish_merges_the_checks_into_values_json_and_needs_every_file(tmp_path):
    script = _script()
    cfg = {**CONFIG, "publish_dir": str(tmp_path / "published")}  # an absolute path replaces the repo root
    out = tmp_path / "run"
    out.mkdir()
    with pytest.raises(SystemExit):
        script.publish(cfg, out)  # nothing there yet
    names = [v["name"] for v in CONFIG["views"]]
    for name in names:
        Image.new("RGB", (4, 4)).save(out / f"{name}.png")
        Image.new("RGB", (4, 4)).save(out / f"{name}_plain.png")
    (out / "guidance.json").write_text(json.dumps({"illustration": "x", "images": [{"image": f"{n}.png"} for n in names]}))
    (out / "check.json").write_text(json.dumps({"tolerances": {}, "all_passed": True,
                                                "images": {n: {"box_now": {"iou": 1.0, "pass": True}} for n in names}}))
    (out / "resolved_config.json").write_text(json.dumps({"config": {"_source": {"config": "c.yaml", "overrides": []}},
                                                          "commit": "abc1234"}))
    script.publish(cfg, out)
    values = json.loads((tmp_path / "published" / "values.json").read_text())
    assert values["commit"] == "abc1234" and values["all_checks_passed"] is True
    assert all(row["checks"]["box_now"]["pass"] for row in values["images"])
    assert sorted(p.name for p in (tmp_path / "published").glob("*.png")) == sorted(f"{n}{s}.png" for n in names for s in ("", "_plain"))


# ---------------------------------------------------------------------------------------------------- check module
def test_check_verdicts_follow_the_config_tolerances():
    pytest.importorskip("mujoco")
    pytest.importorskip("cv2")
    from report import ar_guidance_check as X

    chk = CONFIG["check"]
    assert X.verdict("box_now", {"iou": chk["min_box_iou"]}, chk) and not X.verdict("box_ghost", {"iou": 0.5}, chk)
    assert X.verdict("part_mask_now_vs_aabb_now", {"share_inside_projected_aabb": 1.0}, chk)
    assert not X.verdict("part_mask_x", {"share_inside_projected_aabb": 0.5}, chk)
    hit = {"hits_expected_part": True, "hit_minus_point_m": 0.01}
    assert X.verdict("ray_at_contact_now", hit, chk)
    assert not X.verdict("ray_at_contact_now", {**hit, "hits_expected_part": False}, chk)
    assert not X.verdict("ray_at_contact_now", {**hit, "hit_minus_point_m": 0.5}, chk)
    assert not X.verdict("ray_at_contact_now", {**hit, "hit_minus_point_m": None}, chk)


def test_hull_mask_covers_the_projected_polygon():
    pytest.importorskip("cv2")
    pytest.importorskip("mujoco")
    from report import ar_guidance_check as X

    mask = X.hull_mask(np.array([[10.0, 10.0], [30.0, 10.0], [30.0, 20.0], [10.0, 20.0], [20.0, 15.0]]), 64, 48, 4)
    assert mask.sum() == pytest.approx(20 * 10, abs=4) and X.bbox(mask) == [10, 10, 30, 20]

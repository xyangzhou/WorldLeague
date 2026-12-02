"""Measure collision geometry for container placement during worldleague scene initialization."""
from __future__ import annotations

import numpy as np


FLOOR_CATEGORIES = frozenset({"floors", "floor", "ground", "lawn", "driveway"})
BASE_AABB_TOLERANCE_M = .002


def _array(value):
    return np.asarray(value.detach().cpu().numpy() if hasattr(value, "detach") else value, dtype=float)


def _box(value):
    result = np.stack([_array(part) for part in value])
    if result.shape != (2, 3) or not np.isfinite(result).all() or np.any(result[0] > result[1]):
        raise ValueError("A finite ordered native world AABB is required.")
    return result.tolist()


def _optional_bool(obj, name):
    value = getattr(obj, name, None)
    return None if value is None else bool(value)


def _kind(obj):
    value = getattr(obj, "prim_type", None)
    if hasattr(value, "name"):
        return value.name.upper()
    if isinstance(value, (int, np.integer)):
        return {0: "RIGID", 1: "CLOTH"}.get(int(value), f"UNKNOWN_{int(value)}")
    return str(value).rsplit(".", 1)[-1].upper() if value is not None else "UNKNOWN"


def _collision_rows(obj, skipped):
    if bool(getattr(obj, "visual_only", False)) or _optional_bool(obj, "collision_enabled") is False:
        skipped.append({"object": str(obj.name), "reason": "visual_only_or_object_collisions_disabled"})
        return []
    rows = []
    for link_name, link in sorted(getattr(obj, "links", {}).items()):
        for mesh_name, mesh in sorted(getattr(link, "collision_meshes", {}).items()):
            name = f"{obj.name}::{link_name}::{mesh_name}"
            enabled = _optional_bool(mesh, "collision_enabled")
            if bool(getattr(link, "visual_only", False)) or bool(getattr(mesh, "visual_only", False)) or enabled is not True:
                skipped.append({"object": str(obj.name), "mesh": name, "collision_enabled": enabled,
                                "reason": "visual_only_or_collision_disabled_or_unavailable"})
                continue
            rows.append({"name": name, "parent_object": str(obj.name), "link_name": str(link_name),
                "mesh_name": str(mesh_name), "prim_path": str(mesh.prim_path), "aabb": _box(mesh.aabb),
                "collision_enabled": True, "collision_geometry_kind": "native_collision_mesh_world_aabb"})
    return rows


def _base_world_vertices(link, base_aabb):
    """Use measured collision vertices when they represent the complete base."""
    if getattr(link, "visual_only", False):
        return None
    vertices = []
    try:
        for _, mesh in sorted(link.collision_meshes.items()):
            enabled = _optional_bool(mesh, "collision_enabled")
            if enabled is None:
                return None
            if not enabled or getattr(mesh, "visual_only", False):
                continue
            points, transform = _array(mesh.points), _array(mesh.scaled_transform)
            if (points.ndim != 2 or points.shape[1] != 3 or not len(points)
                    or transform.shape != (4, 4)
                    or not np.allclose(transform[3], [0., 0., 0., 1.], rtol=0., atol=1e-8)):
                return None
            vertices.append((np.column_stack((points, np.ones(len(points)))) @ transform.T)[:, :3])
    except Exception:
        # A simulator mesh may not expose CPU vertices. The navigator uses the measured AABB.
        return None
    if not vertices:
        return None
    world = np.concatenate(vertices)
    if len(world) < 4 or not np.isfinite(world).all():
        return None
    extrema = np.stack((world.min(axis=0), world.max(axis=0)))
    return world if np.max(np.abs(extrema - base_aabb)) <= BASE_AABB_TOLERANCE_M else None


def _floor_measurement(robot, collision_rows):
    base = np.asarray(robot["base_aabb"])
    candidates = []
    for row in collision_rows:
        if row["role"] != "floor":
            continue
        box = np.asarray(row["aabb"])
        overlap = np.minimum(base[1, :2], box[1, :2]) - np.maximum(base[0, :2], box[0, :2])
        if np.all(overlap > 0) and box[1, 2] <= base[0, 2] + .03:
            candidates.append((abs(float(base[0, 2] - box[1, 2])), row["name"], float(box[1, 2])))
    if not candidates:
        raise ValueError("No enabled actual floor-category collision AABB supports a measured floor_z beneath the robot.")
    _, _, height = min(candidates)
    return height


def navigation_inventory(session):
    """Measure the base footprint, floor and obstacles used for native M3 placement."""
    robot = session.robot
    position, orientation = [_array(part).tolist() for part in robot.get_position_orientation()]
    link = robot.links[robot.base_footprint_link_name]
    base_aabb = _box(link.aabb)
    base = {"position": position, "orientation": orientation, "base_aabb": base_aabb,
            "base_world_vertices": _base_world_vertices(link, base_aabb)}
    rows = []
    for obj in session.env.scene.objects:
        if obj is robot:
            continue
        meshes = _collision_rows(obj, [])
        role = "floor" if str(obj.category).lower() in FLOOR_CATEGORIES else "background"
        rows.extend(dict(mesh, role=role) for mesh in meshes)
        if (not meshes and _kind(obj) != "RIGID" and not getattr(obj, "visual_only", False)
                and _optional_bool(obj, "collision_enabled") is not False):
            rows.append({"name": str(obj.name), "aabb": _box(obj.aabb), "role": "background"})
    return {"robot": base, "objects": rows, "floor_z": _floor_measurement(base, rows)}

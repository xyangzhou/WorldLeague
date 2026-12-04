"""Prepare room and passage choices on a template fixture. Used by worldleague template-fixture."""

from pathlib import Path

import numpy as np
from scipy import ndimage
from scipy.spatial.transform import Rotation


def array(value):
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def describe_rooms(session, tray=None, *, vary_start=False, task_room=None):
    """Measure the furnished floor, room labels and usable starts once during construction."""
    import cv2
    from omnigibson.macros import gm

    scene = session.env.scene
    seg = scene.seg_map
    layout_dir = Path(gm.DATA_PATH) / "behavior-1k-assets" / "scenes" / scene.scene_model / "layout"
    read = lambda name: cv2.imread(str(layout_dir / name), cv2.IMREAD_GRAYSCALE)
    raw_labels = read("floor_insseg_0.png")
    raw_floor = read("floor_trav_0.png")
    raw_res = float(seg.map_default_resolution)
    pixel_counts = np.bincount(raw_labels.ravel(), minlength=256)
    free_counts = np.bincount(raw_labels[raw_floor == 255], minlength=256)
    names = {int(i): name for i, name in seg.room_ins_id_to_ins_name.items()}
    # The runtime room lookup can use a one-metre grid. Use the metric
    # installation maps for doorway clearance and the original cell counts for area.
    stride = 4
    labels = raw_labels[::stride, ::stride].copy()
    floor = raw_floor[::stride, ::stride] == 255
    labels[~np.isin(labels, list(names))] = 0
    res = raw_res * stride
    robot = session.robot
    pos, quat = (array(v) for v in robot.get_position_orientation())
    rooms = {}
    for i, name in names.items():
        if tray is None and not vary_start and task_room and name != task_room:
            continue
        cells = np.argwhere(labels == i)
        if not len(cells):
            continue
        xy_bounds = (np.stack([cells.min(axis=0), cells.max(axis=0)])[:, ::-1] - np.array(labels.shape)[::-1] / 2) * res
        rooms[name] = {"area_m2": float(pixel_counts[i] * raw_res**2),
                       "free_area_m2": float(free_counts[i] * raw_res**2),
                       "bbox_xy_m": xy_bounds.tolist()}
    room = seg.get_room_instance_by_point(pos[:2])
    starts = [{"position": pos.tolist(), "orientation": quat.tolist(), "room": room}]
    result = {"rooms": rooms, "start_room": room, "starts": starts, "resolution_m": res}
    if tray is None and not vary_start:
        return result
    lateral = Rotation.from_quat(quat).apply([0., 1., 0.])
    base = robot.links[robot.base_footprint_link_name]
    chassis = array(base.collision_boundary_points_world)
    lateral_extents = chassis @ lateral
    if tray is not None:
        plate = array(tray.root_link.collision_boundary_points_world)
        lateral_extents = np.concatenate((lateral_extents, plate @ lateral))
    width = float(np.ptp(lateral_extents))
    # Use the parked footprint for nearby starts. Door connectivity allows base
    # reorientation and tray-arm adjustment during the interaction.
    distances = ndimage.distance_transform_edt(np.pad(floor, 1))[1:-1, 1:-1] * res
    available = floor & (distances >= width / 2)
    # Nearby free positions use the same heading. Bound displacement to one
    # chassis width to retain the source start region and pickup apparatus.
    if room:
        ij = (pos[:2][::-1] / res + np.array(labels.shape) / 2).astype(int)
        cells = np.argwhere(available & (labels == seg.room_ins_name_to_ins_id[room]))
        delta = cells - ij
        close = cells[(np.linalg.norm(delta, axis=1) * res <= width) & np.any(delta != 0, axis=1)]
        if len(close):
            for axis in (0, 1):
                for idx in (np.argmin(close[:, axis]), np.argmax(close[:, axis])):
                    xy = ((close[idx] - np.array(labels.shape) / 2) * res)[::-1]
                    entry = {"position": [*xy.tolist(), float(pos[2])], "orientation": quat.tolist(), "room": room}
                    if entry not in starts:
                        starts.append(entry)
    if tray is None:
        return result
    furnished = {}
    for room_id, name in names.items():
        cells = np.argwhere((labels == room_id) & available)
        if len(cells):
            clearance = distances[cells[:, 0], cells[:, 1]]
            best = clearance.argmax()
            xy = ((cells[best] - np.array(labels.shape) / 2) * res)[::-1]
            furnished[name] = {"position": [*xy.tolist(), float(pos[2])], "clearance": float(clearance[best])}
    # The furnished map with open doors permits turning the chassis and moving the tray arm.
    passage_floor = read("floor_trav_open_door_0.png")[::stride, ::stride] == 255
    # Door thresholds can be unlabeled. Extend labels only across walkable
    # cells, so the two sides of a wall never become a traversable edge.
    passage_distances = ndimage.distance_transform_edt(np.pad(passage_floor, 1))[1:-1, 1:-1] * res
    grown = np.where(passage_floor, labels, 0).copy()
    frontier = passage_floor & (grown == 0)
    while frontier.any():
        adjacent = ndimage.maximum_filter(grown, footprint=ndimage.generate_binary_structure(2, 1))
        reached = frontier & (adjacent != 0)
        if not reached.any():
            break
        grown[reached] = adjacent[reached]
        frontier[reached] = False
    passages = {}
    for left, right, a, b in ((grown[:-1], grown[1:], passage_distances[:-1], passage_distances[1:]),
                                (grown[:, :-1], grown[:, 1:], passage_distances[:, :-1], passage_distances[:, 1:])):
        mask = (left != right) & (left != 0) & (right != 0)
        for first, second, clearance in zip(left[mask], right[mask], np.minimum(a[mask], b[mask])):
            pair = tuple(sorted((names[int(first)], names[int(second)])))
            passages[pair] = max(passages.get(pair, 0.), float(2 * clearance))
    adjacency = {name: [] for name in rooms}
    for first, second in sorted(passages):
        adjacency[first].append(second)
        adjacency[second].append(first)
    result.update(adjacency=adjacency, furnished_starts=furnished,
                  passages=[[a, b, w] for (a, b), w in sorted(passages.items())],
                  initial_lateral_span_m=width)
    return result

"""Measure anchor room relations from live native room masks.

Run through a room_relative_anchors task with ``worldleague scene``.
"""

import numpy as np
from scipy.ndimage import distance_transform_edt

from . import active_layout
from .cognitive_mapping_regional_boundary import RegionalOperationEvaluator, _anchor_state, _query_region
from .cognitive_mapping_visit_reports import SourceAnswerMappingEvaluator, native_array


def configure_scene(config, parameters):
    receipt = active_layout.configure_scene(config, parameters)
    config['scene']['seg_map_resolution'] = .10
    return receipt


def postprocess_joint_world(session, parameters):
    return active_layout.postprocess_joint_world(session, parameters)


def initialize_scene(session, parameters):
    for sensor in session.robot.sensors.values():
        if 'rgb' in sensor.modalities and 'seg_instance' not in sensor.modalities:
            sensor.add_modality('seg_instance')
    return {'anchor_segmentation_enabled': True}


def native_relation(scene, objects, parameters):
    states = [_anchor_state(obj) for obj in objects]
    regions = [_query_region(scene, state['centre_xy']) for state in states]
    expected = parameters['target_regions']
    result = {'native_anchor_states': states, 'native_anchor_seg_regions': regions,
              'region_relation_consistent': regions == expected}
    if parameters['source_task_type'] == 'object_closer_region':
        seg = scene.seg_map
        import torch

        point = torch.tensor(states[0]['centre_xy'], dtype=torch.float32)
        cell = tuple(native_array(seg.world_to_map(point)).astype(int).tolist())
        labels = native_array(seg.room_ins_map)
        distances = {}
        if all(0 <= axis < bound for axis, bound in zip(cell, labels.shape)):
            for region in parameters['candidate_regions']:
                identifier = seg.room_ins_name_to_ins_id.get(region)
                mask = labels == identifier
                if mask.any():
                    distances[region] = float(distance_transform_edt(~mask)[cell] * seg.map_resolution)
        selected = min(distances, key=distances.get) if distances else None
        result.update(native_region_distances=distances, native_selected_region=selected,
                      region_relation_consistent=selected == expected[0] and
                      len(distances) == len(parameters['candidate_regions']))
    return result


class InventoryAnchorVisits(RegionalOperationEvaluator):
    def _begin_baseline(self):
        self.initial_anchors = [_anchor_state(self.bound[k]) for k in self.config['binding_keys']]
        self.relation_evidence = native_relation(self.session.env.scene, list(self.bound.values()), self.parameters)


def create_evaluator(session, controller, config, output):
    native = InventoryAnchorVisits(session, controller, config, output)
    return SourceAnswerMappingEvaluator(session, controller, config, output, native)

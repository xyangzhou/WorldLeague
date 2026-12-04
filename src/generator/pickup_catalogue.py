"""Catalogue whole-object pickup candidates from the installed BEHAVIOR-1K metadata.

Run `python -m generator.pickup_catalogue --asset-root PATH --bddl-data PATH`.
Use the behavior-1k-assets directory and BDDL's generated_data directory as inputs,
with the BDDL package available to Python for reading its activity definitions.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from contextlib import redirect_stdout
import json
import math
from pathlib import Path
import sys

from .behavior_assets import asset_models, scene_names


# BDDL synsets whose everyday use entails handling the whole item.
PORTABLE_FAMILIES = {
    "Food and ingredients handled as discrete items": """
        food.n.01 food.n.02 produce.n.01 agave.n.01 chicken_tender.n.01
        chestnut.n.03 chives.n.01 cinnamon_bark.n.01 drumstick.n.02
        gourd.n.02 hazelnut.n.02 lemon_peel.n.01 lemon_zest.n.01 peppermint.n.01
        shiitake.n.01 walnut.n.01 walnut_meat.n.01
    """,
    "Portable vessels, tableware and utensils": """
        tableware.n.01 drinking_vessel.n.01 bottle.n.01 bottle.n.03 jar.n.01
        bowl.n.01 can.n.01 canister.n.02 bucket.n.01 pan.n.01 pot.n.01 pot.n.04
        receptacle.n.01 kitchen_utensil.n.01 chopping_board.n.01 chopping_block.n.01
        colander.n.01 mortar.n.03 pepper_mill.n.01 shaker.n.03 cloche.n.01
        ice_cube.n.01 ice.n.01 kitchen_scale.n.01 test_tube.n.01 graduated_cylinder.n.01
        funnel.n.02 lid.n.02 squeeze_bottle.n.01 glass.n.01 water_glass.n.02
        wineglass.n.01 beer_glass.n.01 pitcher.n.02 cream_pitcher.n.02
        soup_ladle.n.01 tongs.n.01 peeler.n.03 server.n.04 straw.n.04
        china.n.02 knife_block.n.01 watering_can.n.01
    """,
    "Portable packages, bags and boxes": """
        bag.n.01 bag.n.04 bag.n.06 basket.n.01 case.n.05 carton.n.02 package.n.02
        atomizer.n.01 aerosol.n.02 matchbox.n.01 gift_box.n.01 lunch_box.n.01
        packing_box.n.02 pencil_box.n.01 pizza_box.n.01 shoebox.n.02
        storage_container.n.01 toolbox.n.01 toy_box.n.01 tupperware.n.01
        first_aid_kit.n.01 fishing_gear.n.01 liquid_carton.n.01
    """,
    "Hand tools, cleaning supplies and personal care implements": """
        hand_tool.n.01 cutting_implement.n.01 cleaning_implement.n.01 toiletry.n.01
        bandage.n.01 bar_soap.n.01 comb.n.01 cosmetic.n.01 cotton.n.01
        emery_paper.n.01 hand_blower.n.01 iron.n.04 loofa.n.01 paintbrush.n.01
        scrub_brush.n.01 soap_dish.n.01 sponge.n.01 steel_wool.n.01
        straightener.n.01 whetstone.n.01
    """,
    "Clothing and loose household textiles": """
        clothing.n.01 footwear.n.01 footwear.n.02 handwear.n.01 jewelry.n.01
        linen.n.03 piece_of_cloth.n.01 bedclothes.n.01 cushion.n.03
        hanger.n.02 spectacles.n.01 goggles.n.02 sunglasses.n.02 watch.n.01
        rope.n.01 string.n.01 bow.n.08 lace.n.01
    """,
    "Books, paper and stationery": """
        book.n.01 book.n.02 paper.n.01 product.n.02 writing_implement.n.01
        card.n.04 credit_card.n.01 document.n.01 document.n.02 folder.n.02
        bookend.n.01 bulldog_clip.n.01 envelope.n.01 eraser.n.01 glue_stick.n.01
        adhesive_tape.n.01 gummed_label.n.01 paper_clip.n.01 stapler.n.01 rule.n.12
        cellulose_tape_dispenser.n.01 clipboard.n.01 mail.n.04 menu.n.01
        pencil_holder.n.01 postage.n.02 receipt.n.02 scroll.n.02 straight_pin.n.01
    """,
    "Handheld electronics, controls and instruments": """
        portable_computer.n.01 alarm_clock.n.01 battery.n.02 calculator.n.02
        caliper.n.01 cellular_telephone.n.01 compact_disc.n.01 digital_camera.n.01
        electric_hand_mixer.n.01 flashlight.n.01 gaming_controller.n.01
        hand_glass.n.02 headset.n.01 meat_thermometer.n.01 mouse.n.04
        portable_game_console.n.01 radio_receiver.n.01 sandglass.n.01 scale.n.07
        self-registering_thermometer.n.01 syringe.n.01 usb_drive.n.01
        desk_phone.n.01 disk_drive.n.01 keyboard.n.01 phonograph_record.n.01
    """,
    "Portable games, toys and sports objects": """
        ball.n.01 board_game.n.01 computer_game.n.01 jigsaw_puzzle.n.01
        jigsaw_puzzle_piece.n.01 alphabet_abacus.n.01 beach_toy.n.01 doll.n.01
        dreidel.n.01 snow_globe.n.01 teddy.n.01 toy_car.n.01 toy_dice.n.01
        toy_figure.n.01 train_set.n.01 baseball_bat.n.01 baseball_glove.n.01
        cue.n.04 golf_club.n.02 puck.n.02 hockey_stick.n.01
        ice_skate.n.01 die.n.01 beach_ball.n.01 tennis_racket.n.01 chess_set.n.01
    """,
    "Portable household objects": """
        candle.n.01 candlestick.n.01 coaster.n.03 desktop_organizer.n.01
        glass_lantern.n.01 picture_frame.n.01 table_lamp.n.01 reed_diffuser.n.01
        globe.n.03 money.n.01 cork.n.04 key.n.01 outline_vase.n.01 trophy.n.02
        umbrella.n.01 paper_lantern.n.01 goblet.n.01 shot_glass.n.01
        conditioner__dispenser.n.01 shampoo__dispenser.n.01
        test_tube_rack.n.01 toaster.n.02
    """,
    "Loose fuel, flowers and natural objects handled as individual pieces": """
        firewood.n.01 log.n.01 flower.n.02 petal.n.01 cutting.n.02 pinecone.n.01
        seashell.n.01 sunflower.n.01 lily.n.01 dahlia.n.01 flower_bud.n.01
    """,
    "Whole musical instruments handled by hand": """
        cymbal.n.01 guitar.n.01 saxophone.n.01 trombone.n.01 trumpet.n.01 violin.n.01
    """,
}

NONPORTABLE_FAMILIES = {
    "Building surfaces and architectural installations": """
        ceiling.n.01 wall.n.01 floor.n.01 roof.n.01 barrier.n.01 window.n.01
        column.n.07 stairway.n.01 structural_element.n.01 baseboard.n.01
        carrel.n.02 pergola.n.01 countertop.n.01 driveway.n.01 skeleton.n.04
        downlight.n.01 room_light.n.01 chandelier.n.01 ventilator.n.01
        switch.n.01 fire_alarm.n.02 fire_sprinkler.n.01 window_blind.n.01
    """,
    "Furniture or building components used as installed parts": """
        handle.n.01 bookcase_back.n.01 bookcase_baseboard.n.01 bookcase_shelf.n.01
        bookcase_side.n.01 bookcase_top.n.01 cabinet_base.n.01 cabinet_door.n.01
        desk_bracket.n.01 desk_leg.n.01 desk_top.n.01 wall_socket.n.01
        ceiling_rack.n.01 toilet_paper_holder.n.01 towel_rack.n.01
    """,
    "Room furniture and facility equipment": """
        armchair.n.01 bed.n.01 bench.n.01 bookcase.n.01 cabinet.n.01 crib.n.01
        sofa.n.01 wardrobe.n.01 table.n.02 grocery_shelf.n.01
        commercial_kitchen_shelf.n.01 stadium_stand.n.01 piano.n.01
        treadmill.n.01 parallel_bars.n.01 pommel_horse.n.01
        case.n.20 cabinet.n.03 vending_machine.n.01 mattress.n.01
        bench_press.n.01 grandfather_clock.n.01 hutch.n.01 photocopier.n.01
        punching_bag.n.02 chaise_longue.n.01 swivel_chair.n.01
    """,
    "Full-size appliances and plumbing installations": """
        bathtub.n.01 clothes_dryer.n.01 deep-freeze.n.02 dishwasher.n.01
        drinking_fountain.n.01 electric_refrigerator.n.01 fireplace.n.01
        grocery_fridge.n.01 hot_tub.n.02 oven.n.01 range_hood.n.01 shower.n.01
        sink.n.01 stove.n.01 toilet.n.02 urinal.n.01 washer.n.03
        beer_tap.n.01 hand_dryer.n.01 hot-water_heater.n.01 radiator.n.02
        shower_stall.n.01 showerhead.n.01 swimming_pool.n.01 water_cooler.n.01
        electric_cauldron.n.01
    """,
    "Vehicles and permanent outdoor equipment": """
        bicycle.n.01 car.n.01 recreational_vehicle.n.01 swing_set.n.01 barrow.n.03
        chicken_coop.n.01 basket.n.03 tree.n.01 lawn.n.01
    """,
}

MOUNTED_CATEGORIES = frozenset("""
    background ceiling_air_conditioner ceiling_fan ceiling_mounted_projector paver
    wall_mounted_loudspeaker wall_mounted_soap_dispenser wall_mounted_tv
""".split())
AMBIGUOUS_FAMILIES = {
    "The installed family spans portable items and room-size display or floor assets": """
        painting.n.01 pot_plant.n.01 rug.n.01
    """,
    "A changed activity placement leaves the whole-object lifting method open": """
        air_conditioner.n.01 beer_barrel.n.01 cash_register.n.01 lawn_chair.n.01
        popper.n.03 printer.n.03 tuna.n.02
    """,
}
PACKAGE_TYPES = frozenset("""
    atomizer bag bottle box bucket can carton case cup jar jug pack package
    packet sack shaker tin tray tub tube
""".split())
PACKAGED_FORMS = frozenset(("bottled", "boxed", "canned", "packaged", "wrapped"))
PLACEMENT_PREDICATES = frozenset(("inside", "ontop", "draped"))
DEFORMATION_FLAGS = ("cloth", "softBody", "rope")
RECORDED_FLAGS = (
    "rigidBody", "deformable", *DEFORMATION_FLAGS, "sceneObject", "attachable", "assembleable",
    "heatable", "flammable", "heatSource", "coldSource",
)


def _read_json(path):
    return json.loads(path.read_text())


def _taxonomy(path):
    """Index every installed category's BDDL synsets and all ancestral paths."""
    by_category = defaultdict(dict)
    stack = [(_read_json(path), ())]
    while stack:
        node, parents = stack.pop()
        synset = node["name"]
        lineage = (*parents, synset)
        for category in node.get("categories", ()):
            ancestors, abilities = by_category[category].setdefault(synset, (set(), node["abilities"]))
            ancestors.update(lineage)
        stack.extend((child, lineage) for child in node.get("children", ()))
    return by_category


def _taxonomy_evidence(families, ancestors):
    for role, names in families.items():
        matches = sorted(ancestors.intersection(names.split()))
        if matches:
            return {"synsets": matches, "reason": role}
    return None


def _package_evidence(synset):
    noun = synset.split(".", 1)[0]
    prefix, separator, suffix = noun.partition("__")
    if not separator:
        return None
    package_type = prefix if suffix.startswith("of__") else suffix.rsplit("__", 1)[-1]
    if package_type in PACKAGE_TYPES:
        return {"synsets": [synset], "reason": f"BDDL names an individual {package_type} of a product"}
    if prefix in PACKAGED_FORMS:
        return {"synsets": [synset], "reason": f"BDDL identifies a product sold as a {prefix} item"}
    return None


def _portable_evidence(synset, ancestors):
    return _taxonomy_evidence(PORTABLE_FAMILIES, ancestors) or (synset and _package_evidence(synset))


def _slice_evidence(path, portable_synsets):
    if not path.is_file():
        return {}
    evidence = {}
    for origin, abilities in _read_json(path).items():
        derivative = abilities.get("sliceable", {}).get("sliceable_derivative_synset")
        if derivative and origin in portable_synsets:
            evidence[derivative] = {
                "synsets": [derivative, origin],
                "reason": "BDDL identifies the model as a discrete cut piece of a portable object",
            }
    return evidence


def _goal_placements(expression, objects, variables):
    """Read positive placements in conjunctive and quantified BDDL goals."""
    if not isinstance(expression, list) or not expression:
        return
    operation = expression[0]
    if operation == "and":
        for child in expression[1:]:
            yield from _goal_placements(child, objects, variables)
    elif operation in ("forall", "exists", "forn"):
        if operation == "forn" and int(expression[1][0]) < 1:
            return
        variable, _, synset = expression[-2]
        bindings = {**variables, variable: objects.get(synset, ())}
        yield from _goal_placements(expression[-1], objects, bindings)
    elif operation in PLACEMENT_PREDICATES:
        _, subject, destination = expression
        if destination in variables:
            return
        for member in variables.get(subject, (subject.lstrip("?"),)):
            yield operation, member, destination.lstrip("?")


def _activity_transfers(activity_root):
    """Find native activities that give whole items an explicit new placement."""
    problem_paths = sorted(activity_root.glob("*/problem*.bddl"))
    if not problem_paths:
        return {}, 0
    from bddl.parsing import parse_problem

    examples = {}
    for path in problem_paths:
        with redirect_stdout(sys.stderr):
            _, objects, initial, goals = parse_problem(
                path.parent.name, None, "omnigibson", predefined_problem=path.read_text()
            )
        synsets = {name: synset for synset, names in objects.items() for name in names}
        room_objects = {atom[1] for atom in initial if atom[0] == "inroom"}
        initial_placements = defaultdict(list)
        for atom in initial:
            if atom[0] in PLACEMENT_PREDICATES:
                initial_placements[atom[1]].append(atom)
        destinations = defaultdict(list)
        for goal in goals:
            for placement in _goal_placements(goal, objects, {}):
                destinations[placement[1]].append(placement)
        for subject, placements in destinations.items():
            synset = synsets.get(subject)
            if not synset or synset in examples or subject in room_objects:
                continue
            sources = initial_placements.get(subject, ())
            for placement in placements:
                destination = placement[2]
                # Use an explicit distinct destination with no unchanged initial
                # placement that could witness the same goal.
                if any(start[2] == destination for start in sources):
                    continue
                source = next((start for start in sources if not any(
                    other[2] == destination for other in (
                        *initial_placements.get(start[2], ()), *destinations.get(start[2], ())
                    )
                )), None)
                if source:
                    examples[synset] = {
                        "initial_placement": source,
                        "goal_placement": list(placement),
                    }
                    break
    return examples, len(problem_paths)


def _layout_occurrences(asset_path):
    """Count layout presence without deriving portability from scene mounting."""
    occurrences = Counter()
    layouts = scene_names(asset_path)
    for name in layouts:
        objects = _read_json(asset_path / "scenes" / name / "json" / f"{name}_best.json")
        pairs = set()
        for record in objects["objects_info"]["init_info"].values():
            args = record.get("args", {})
            pairs.add((args.get("category"), args.get("model")))
        occurrences.update(pairs)
    return layouts, occurrences


def _archive(model_path, model):
    for suffix in (".usdz.encrypted", ".usdz", ".usd"):
        file_path = model_path / "usd" / f"{model}{suffix}"
        if file_path.is_file():
            return file_path
    return None


def _category_annotation(category_entries):
    if len(category_entries) != 1:
        return None, set(), {}
    synset, (ancestors, flags) = next(iter(category_entries.items()))
    return synset, ancestors, flags


def _classify(row, installed, excluded, supported, ambiguity, activity):
    synset = row["bddl_synset"]
    if not synset or row["native_type"] is None:
        return "unresolved", {"reason": "The category lacks an unambiguous BDDL physical type"}
    if not installed:
        return "unresolved", {"reason": "The installed model archive or matching upstream model record is missing"}
    if excluded:
        return "nonportable", excluded
    if ambiguity:
        if activity:
            ambiguity = {**ambiguity, "activity_transfer": activity}
        return "unresolved", ambiguity
    if activity:
        evidence = supported or {"synsets": [synset], "reason": "A BDDL activity moves the whole item to a new placement"}
        return "portable", {**evidence, "activity_transfer": activity}
    if not supported:
        return "unresolved", {"reason": "The taxonomy does not establish carrying the entire model"}
    return "portable", supported


def build_catalogue(asset_root, bddl_data, activity_root=None):
    """Return the full installed model accounting and its portable subset."""
    asset_root = Path(asset_root).resolve()
    bddl_data = Path(bddl_data).resolve()
    activity_root = Path(activity_root).resolve() if activity_root else bddl_data.parent / "activity_definitions"
    objects = asset_root / "objects"
    hierarchy_path = bddl_data / "output_hierarchy_properties.json"
    inventory_path = bddl_data / "object_inventory.json"
    ability_params_path = bddl_data / "propagated_annots_params.json"
    category_specs_path = asset_root / "metadata" / "avg_category_specs.json"
    taxonomy = _taxonomy(hierarchy_path)
    inventory = _read_json(inventory_path)
    category_specs = _read_json(category_specs_path)
    activity_examples, activity_count = _activity_transfers(activity_root)
    layouts, layout_counts = _layout_occurrences(asset_root)
    categories = sorted(p.name for p in objects.iterdir() if p.is_dir() and not p.name.startswith("."))
    portable_synsets = {
        synset for entries in taxonomy.values() for synset, (ancestors, _) in entries.items()
        if _portable_evidence(synset, ancestors)
    }
    cut_pieces = _slice_evidence(ability_params_path, portable_synsets)
    rows = []
    matched_models = 0
    for category in categories:
        synset, ancestors, abilities = _category_annotation(taxonomy.get(category, {}))
        excluded = _taxonomy_evidence(NONPORTABLE_FAMILIES, ancestors)
        if category in MOUNTED_CATEGORIES:
            excluded = {"synsets": [synset], "reason": "The native category names an installation model"}
        supported = _portable_evidence(synset, ancestors) or cut_pieces.get(synset)
        ambiguity = _taxonomy_evidence(AMBIGUOUS_FAMILIES, ancestors)
        deformation = next((flag for flag in DEFORMATION_FLAGS if flag in abilities), None)
        if "deformable" in abilities:
            native_type = "deformable"
        elif "rigidBody" in abilities:
            native_type = "rigid"
        else:
            native_type = None
        # BDDL's DatasetObject sampler uses the cloth prim only for the cloth ability.
        prim_type = ("cloth" if deformation == "cloth" else "rigid") if native_type else None
        mass = category_specs.get(category, {}).get("mass")
        for model in asset_models(asset_root, category):
            key = f"{category}-{model}"
            provider = inventory["providers"].get(key)
            dimensions = inventory["bounding_box_sizes"].get(model) if provider is not None else None
            if dimensions is not None and not (len(dimensions) == 3 and all(math.isfinite(d) and d >= 0 for d in dimensions)):
                dimensions = None
            archive = _archive(objects / category / model, model)
            matched_models += provider is not None
            row = {
                "category": category,
                "model": model,
                "dimensions_m": dimensions,
                "category_average_mass_kg": mass,
                "native_type": native_type,
                "native_deformation_type": deformation,
                "native_prim_type": prim_type,
                "bddl_synset": synset,
                "bddl_flags": [flag for flag in RECORDED_FLAGS if flag in abilities],
                "meta_links": inventory["meta_links"].get(key, []),
                "attachment_pairs": inventory["attachment_pairs"].get(key, {}),
                "furnished_layout_count": layout_counts[category, model],
            }
            row["status"], row["evidence"] = _classify(
                row, archive is not None and provider is not None, excluded, supported, ambiguity, activity_examples.get(synset))
            rows.append(row)

    portable = [row for row in rows if row["status"] == "portable"]
    statuses = Counter(row["status"] for row in rows)
    counts = {
        "installed_categories": len(categories),
        "installed_models": len(rows),
        "upstream_matched_models": matched_models,
        "models_with_dimensions": sum(row["dimensions_m"] is not None for row in rows),
        "bddl_problems_scanned": activity_count,
        "portable_models_with_activity_evidence": sum("activity_transfer" in row["evidence"] for row in portable),
        "furnished_layouts": len(layouts),
        "models_in_furnished_layouts": sum(bool(row["furnished_layout_count"]) for row in rows),
        "portable": statuses["portable"],
        "nonportable": statuses["nonportable"],
        "unresolved": statuses["unresolved"],
        "portable_absent_from_furnished_layouts": sum(not row["furnished_layout_count"] for row in portable),
        "portable_native_types": dict(Counter(row["native_type"] for row in portable)),
    }
    header = {
        "schema_version": 1,
        "metadata_notes": [
            "Dimensions are the upstream unscaled object-frame X, Y and Z bounding-box extents in metres.",
            "The BDDL physical type and the OmniGibson BDDL sampler's prim type are recorded separately.",
            "The category mass is an average. Default rigid DatasetObjects distribute it across colliding links by volume.",
            "Native rigid assisted grasp requires finger contacts, a qualifying ray result and a contacted link at or below 10 kg. The fixed-base non-root exception describes articulated interactions.",
            "Portable classifications describe whole-object carry candidates from model metadata and BDDL use. No robot trials were performed for this inventory.",
            "Native attachment tags and presence in furnished scenes are observations about the asset or its use.",
        ],
        "counts": counts,
    }
    return {**header, "models": rows}, {**header, "models": portable}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--asset-root", type=Path, required=True)
    parser.add_argument("--bddl-data", type=Path, required=True)
    parser.add_argument("--bddl-activities", type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/inventory"))
    args = parser.parse_args()
    full, candidates = build_catalogue(args.asset_root, args.bddl_data, args.bddl_activities)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for filename, catalogue in (("models.json", full), ("pickup-candidates.json", candidates)):
        (args.output_dir / filename).write_text(json.dumps(catalogue, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(full["counts"], indent=2))


if __name__ == "__main__":
    main()

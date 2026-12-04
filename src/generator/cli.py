"""Generator commands. Run worldleague generate --help."""

import json
import os
from pathlib import Path

from common.io import benchmark_root

from . import data_root


def add_commands(cmd):
    generation = cmd.add_parser("generate", help="Generate an offline training pool from a released template")
    generation.add_argument("--template", required=True, help="Released template ID or release JSON")
    generation.add_argument("--seed", type=int, required=True)
    generation.add_argument("--count", type=int, required=True)
    generation.add_argument("--candidate-budget", type=int, help="Maximum attempts (default: unlimited)")
    generation.add_argument("--output", type=Path, required=True)
    fixture = cmd.add_parser("template-fixture", help="Measure a named development fixture in simulation")
    fixtures = fixture.add_mutually_exclusive_group(required=True)
    fixtures.add_argument("--source", help="Named development source")
    fixtures.add_argument("--scene-template", help="Bind a named development fixture to inventory sites")
    fixture.add_argument("--inventory", type=Path, default=data_root() / "inventory", help="Room and pickup inventory directory")
    fixture.add_argument("--scene-name", help="Select a compatible installed layout for this fixture")
    fixture.add_argument("--branch", help="Select a mechanism or calibration group for the named development fixture")
    fixtures.add_argument("--layout", help="Build an ordered pickup fixture in this BEHAVIOR-1K scene")
    fixtures.add_argument("--covered-item", help="Build a concealment fixture with CATEGORY or CATEGORY/MODEL")
    fixtures.add_argument("--definition", type=Path, help="Authored development fixture JSON for any template")
    fixture.add_argument("--pickup", action="append", help="Pickup asset CATEGORY or CATEGORY/MODEL for the layout")
    fixture.add_argument("--assets", type=Path, help="Directory containing installed BEHAVIOR-1K scenes and objects")
    fixture.add_argument("--gpu", type=int, required=True)
    fixture.add_argument("--output", type=Path, required=True)
    prepare = cmd.add_parser("template-prepare", help="Build linked sampling domains from measured fixtures")
    prepare.add_argument("--template", required=True)
    prepare.add_argument("--inventory", type=Path, default=data_root() / "inventory", help="Directory with room and pickup inventories")
    prepare.add_argument("--fixtures", type=Path, required=True)
    prepare.add_argument("--output", type=Path, required=True)


def run_generator(parser, args):
    if args.command == "generate":
        from .batch import generate
        summary = generate(args.template, benchmark_root(), args.output, args.seed, args.count,
                           args.candidate_budget)
        print(json.dumps(summary))
        return 0
    if args.command == "template-prepare":
        from .scene_release import prepare
        release = prepare(args.template, args.inventory, benchmark_root(), args.fixtures, args.output)
        print(json.dumps({"release": str(args.output), "choices": len(release["branches"])}))
        return 0
    if args.command == "template-fixture":
        from .fixture import measure
        from .templates import declarations, layout_reference, write_reference
        alias = args.source
        if args.assets:
            os.environ["OMNIGIBSON_DATA_PATH"] = str(args.assets.resolve().parent)
        if args.pickup and not args.layout:
            parser.error("--pickup belongs to an ordered pickup --layout")
        if args.scene_template:
            from .scene_release import development_fixture, prepared_choices
            if not (args.scene_name and args.branch):
                parser.error("Select --scene-name and --branch for the fixture.")
            spec, choices = prepared_choices(args.scene_template, args.inventory, benchmark_root(), args.output)
            matches = [c for c in choices if c["scene"] == args.scene_name
                       and args.branch in (c["branch"], c.get("calibration"))]
            last_failure = "The selected scene and branch have no eligible site binding."
            for choice in sorted(matches, key=lambda c: -c.get("fixture_preference", 0)):
                try:
                    alias = development_fixture(spec, choice, args.inventory, args.output)
                    break
                except ValueError as error:
                    last_failure = str(error)
            else:
                parser.error(last_failure)
        if args.layout:
            pickups = [(token.partition("/")[0], token.partition("/")[2] or None) for token in args.pickup or []]
            alias = layout_reference(benchmark_root(), args.output, args.layout, pickups or None, args.assets)
        if args.covered_item:
            from .cover_asset import author
            category, _, model = args.covered_item.partition("/")
            spec = declarations()["d2-uncover-hidden-objects"]
            base = author(spec, benchmark_root(), category, model or None, args.assets)
            alias = write_reference(spec["id"], base, args.output)
        if args.definition:
            base = json.loads(args.definition.read_text())
            alias = write_reference(base["template"], base, args.output)
        print(measure(alias, args.gpu, args.output))
        return 0

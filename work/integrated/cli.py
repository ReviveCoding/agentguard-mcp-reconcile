"""Plan and validate without starting a study."""

import argparse
import json
from pathlib import Path

TRACKS = tuple("E" + str(i) for i in range(8))


def execute(track, options, output, e5_resume=None):
    from .study import execute_study

    return execute_study(track, options, output, e5_resume=e5_resume)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "mode", nargs="?", choices=("plan", "validate", "run", "read-e0", "status"), default="plan"
    )
    parser.add_argument("track", nargs="?", choices=TRACKS)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--role")
    parser.add_argument("--delivery")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--resume-e5", type=Path, help="Verified E5 reconciliation record")
    ns = parser.parse_args(argv)
    if ns.resume_e5 is not None and (ns.mode, ns.track) != ("run", "E5"):
        parser.error("--resume-e5 requires run E5")
    from .config import LOAD_DESIGN, configuration, prerequisites

    try:
        options = configuration(ns.track, ns.config, ns.role, ns.delivery)
        if ns.mode == "run":
            if ns.track in (None, "E0") or ns.out is None:
                parser.error("run needs an E1–E7 track and an exclusive --out directory")
            missing = prerequisites(ns.track, options)
            if missing:
                raise ValueError(f"Execution inputs required: {missing}")
            result = execute(ns.track, options, ns.out, e5_resume=ns.resume_e5)
        elif ns.mode == "status":
            if ns.out is None:
                parser.error("status needs an existing integrated --out")
            from .study import status

            result = status(ns.out)
        elif ns.mode == "read-e0":
            if ns.track != "E0":
                parser.error("read-e0 requires E0")
            from .e0 import read_result

            result = read_result()
        else:
            from .e0 import readiness

            result = {
                "tracks": [ns.track] if ns.track else TRACKS,
                "configuration": options,
                "required_for_execution": prerequisites(ns.track, options),
            }
            from .study import inventory, validate_final, sources

            inventory(options, options.get("final") if (options.get("final") or {}).get("n") else None)
            if ns.track in (None, "E6"):
                result["load_design"] = LOAD_DESIGN
            if ns.track == "E7" and options["operation"] == "power":
                from .inference import planning_scenarios

                result["planned_scenarios"] = [s["name"] for s in planning_scenarios(options)]
            if ns.track in (None, "E7"):
                result["final_missing"] = validate_final(options, require=False)
                result["evaluation_hashes"] = sources()
            if ns.track in (None, "E0"):
                result["e0"] = readiness()
                if ns.mode == "validate" and not result["e0"]["ready"]:
                    print(json.dumps(result))
                    return 1
        print(json.dumps(result, ensure_ascii=False, allow_nan=False))
        return 0
    except (ValueError, OSError, KeyError) as exc:
        parser.exit(2, f"{exc}\n")

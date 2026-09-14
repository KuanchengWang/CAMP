"""Re-run the bundling step a teleop script performs on clean shutdown.

Walks ``<root>/<ENV_NAME>/raw/`` (the per-episode directories written by
``DataCollectionWrapper``) and writes a single ``demo.hdf5`` next to it, using
the same ``env_info`` json the teleop scripts store.

    python scripts/tools/bundle_demos.py --env UncoverBlockVisionHard --root ./custom_dataset
"""
import argparse
import json

from robosuite.controllers import load_composite_controller_config
from memory_manip_bench.teleop.dataset_utils import gather_demonstrations_as_hdf5
from memory_manip_bench.teleop.teleop_session import init_teleop_session, compile_session


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--env", required=True, help="robosuite env name, e.g. UncoverBlockVisionHard")
    ap.add_argument("--root", default="./custom_dataset", help="teleop session root")
    ap.add_argument("--robot", default="Panda")
    ap.add_argument("--controller", default="BASIC")
    args = ap.parse_args()

    controller_config = load_composite_controller_config(controller=args.controller, robot=args.robot)
    env_info_json = json.dumps({
        "env_name": args.env,
        "robots": [args.robot],
        "controller_configs": controller_config,
    })
    session = init_teleop_session(args.env, root_dir=args.root)
    print(f"[bundle] raw_dir={session['raw_dir']}")
    print(f"[bundle] final_out_dir={session['final_out_dir']}")
    print(f"[bundle] num_saved (from session.json)={session['num_saved']}")
    compile_session(session, env_info_json, gather_demonstrations_as_hdf5)


if __name__ == "__main__":
    main()

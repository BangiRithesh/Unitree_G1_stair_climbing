"""Evaluate the same declared simulation scenarios for every controller revision."""
import argparse
import json
from pathlib import Path

import mujoco
import numpy as np

from gait import Course
from walk import run


SCENARIOS = [
    ("flat", Course(0., .30, 5), 1., 1.),
    ("short stairs", Course(.06, .28, 3), 1., 1.),
    ("eight centimetres", Course(.08, .30, 5), 1., 1.),
    ("original course dimensions", Course(.10, .30, 5), 1., 1.),
    ("ten steps", Course(.10, .30, 10), 1., 1.),
    ("lower friction and heavier pelvis", Course(.10, .30, 5), .8, 1.08),
    ("taller steps", Course(.12, .30, 5), 1., 1.),
    ("upper landing stop", Course(.10, .30, 5, ascend_only=True), 1., 1.),
]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stress", action="store_true", help="Use seeded terrain variations and taller stairs")
    p.add_argument("--policy", help="Optional PPO residual model")
    p.add_argument("--json", type=Path, help="Write the complete results here")
    args = p.parse_args()
    policy = None
    if args.policy:
        from stable_baselines3 import PPO
        policy = PPO.load(args.policy, device="cpu")
    cases = []
    scenarios = SCENARIOS
    if args.stress:
        rng = np.random.default_rng(3209)
        scenarios = [
            (f"variation {i+1}", Course(rng.uniform(.06, .12), rng.uniform(.28, .32),
                                        int(rng.integers(3, 8)), start=rng.uniform(1.5, 2.2)),
             rng.uniform(.75, 1.1), rng.uniform(.90, 1.1)) for i in range(6)
        ]
        scenarios += [("14 cm rise", Course(.14), 1., 1.), ("16 cm rise", Course(.16), 1., 1.)]
    for name, course, friction, mass in scenarios:
        result = run(course, friction=friction, mass_scale=mass, policy=policy)
        cases.append(dict(name=name, approach_m=course.start, landing_m=course.landing, ascend_only=course.ascend_only, friction=friction, pelvis_mass_scale=mass, **result))
        print(f"{name:34s} {result['status']:12s} x={result['final_x']:.2f} m", flush=True)
    passed = sum(row["status"] == "complete" for row in cases)
    report = dict(mujoco=mujoco.__version__, policy=args.policy or "model-based",
                  passed=passed, total=len(cases), scenarios=cases)
    print(f"{passed}/{len(cases)} completed.")
    if args.json:
        args.json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return 0 if passed == len(cases) else 1


if __name__ == "__main__":
    raise SystemExit(main())

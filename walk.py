"""Run one course with the model-based controller, optionally with a PPO residual."""
import argparse
from contextlib import nullcontext
import json
import time

from controller import Course, Walker


def run(course, headless=True, friction=1., mass_scale=1., policy=None, rise_error=0., adaptation='off', edge_error=0.):
    """Run one simulation and return completion and contact metrics."""
    robot = Walker(course, friction=friction, mass_scale=mass_scale, rise_error=rise_error, adaptation=adaptation, edge_error=edge_error)
    viewer_context = nullcontext()
    if not headless:
        from mujoco import viewer
        viewer_context = viewer.launch_passive(robot.model, robot.data)
    if policy is not None:
        from learn import observation, residual_torque
    residual = None
    with viewer_context as window:
        if window:
            window.update_hfield(0)
            window.cam.distance = 3.2
            window.cam.azimuth = 104
            window.cam.elevation = -12

        start = time.monotonic()
        tick = 0
        while robot.result is None:
            if policy is not None and tick % 4 == 0:
                residual = residual_torque(policy.predict(observation(robot), deterministic=True)[0])
            robot.step(residual)
            if window and tick % 4 == 0:
                if not window.is_running():
                    robot.result = "viewer closed"
                    break
                window.cam.lookat[:] = robot.data.subtree_com[robot.root]
                window.sync()
                time.sleep(max(0., start + robot.data.time - time.monotonic()))
            tick += 1
    return dict(status=robot.result, absolute_motor_work_J=round(robot.work,2),
                loaded_pad_slip_sum_m=round(robot.pad_slip,4), loaded_ankle_travel_m=round(robot.slip,3), peak_pad_force_N=round(robot.peak_force,1), rise=course.rise, tread=course.tread, steps=course.count,
                ascent_treads_loaded=len(robot.seen), descent_treads_loaded=len(robot.descended),
                ascent_first_foot=["LR"[robot.first_foot[i]] for i in sorted(robot.first_foot)],
                final_x=round(robot.data.qpos[0], 3),
                finish_x=round(course.finish, 3), sim_seconds=round(robot.data.time, 2),
                peak_pelvis_tilt_deg=round(robot.peak_tilt, 2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rise", type=float, default=.10, help="Step height in metres")
    parser.add_argument("--tread", type=float, default=.30)
    parser.add_argument("--steps", type=int, default=5)
    parser.add_argument("--ascent-only", action="store_true", help="Stop on the upper landing")
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--policy", help="Optional residual PPO checkpoint from learn.py")
    parser.add_argument("--rise-error", type=float, default=0., help="Signed error in estimated riser height, metres")
    parser.add_argument("--adaptation", choices=("off","timing","height","both"), default="off")
    parser.add_argument("--edge-error", type=float, default=0., help="Signed error in the estimated staircase start, metres")
    args = parser.parse_args()
    policy = None
    if args.policy:
        from stable_baselines3 import PPO
        policy = PPO.load(args.policy, device="cpu")
    result = run(Course(args.rise, args.tread, args.steps, ascend_only=args.ascent_only), args.headless, policy=policy, rise_error=args.rise_error, adaptation=args.adaptation, edge_error=args.edge_error)
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if result["status"] == "complete" else 1)

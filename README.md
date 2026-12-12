# Unitree G1 Stair Climbing

A MuJoCo project for stair locomotion with the 29-DoF Unitree G1. On the default course, the model-based controller climbs five 10 cm risers, crosses a landing, descends five steps, and stops upright. The run takes 42.32 seconds of simulation time.

## Demo videos

### Full staircase run

The G1 alternates feet on the way up, places both feet on each tread on the way down, and stops on level ground. [Open MP4](g1_stairs_demo.mp4)

https://github.com/user-attachments/assets/71609f9c-851d-447f-bb17-489a2eec7165

### Contact correction comparison

Both panels replay seed 8101. The left uses a fixed stair estimate. The right updates the estimated riser height from foot contacts. [Open MP4](contact_comparison.mp4)

https://github.com/user-attachments/assets/0e1bae0f-b712-434f-a30c-c11b56b1deee

## Run the simulation

From the repository root in PowerShell, using Python 3.13 and the pinned MuJoCo 3.12.0 environment:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python walk.py
```

The default demo runs without a policy checkpoint. Add `--headless` for a JSON report without a viewer. Course dimensions are in metres.

```powershell
python walk.py --headless
python walk.py --steps 10 --rise 0.10 --tread 0.30
python walk.py --ascent-only --rise 0.16
```

## How it works

- **Footsteps and balance.** The gait planner picks footholds from the stair geometry, shifts the centre of mass toward the support leg, and lifts the swing foot over the higher of its two target surfaces. At rises of 15 cm and above, the trailing foot joins the leading foot before the next ascent. During descent, both feet land on each tread.
- **Torque control.** At 200 Hz, the controller tracks centre-of-mass, pelvis and foot references from MuJoCo state. Inverse dynamics and the planned support distribution determine the joint torques, which are clipped to the model's actuator limits.
- **Contact correction.** When a loaded sole pad is near the estimated centre of a tread, its height and tread index give an updated estimate of the common riser height. The filtered estimate adjusts the ankle and centre-of-mass references. The staircase edge estimate stays fixed.

A run completes when the robot passes the finish line, loads every required tread, and stops upright with both feet supported and base speed below 0.10 m/s. The controller assumes straight stairs with uniform risers, an initial geometry estimate, and access to simulated body and foot poses. All results are from simulation.

## Recorded results

| Controller | Standard suite | Stress suite |
| --- | ---: | ---: |
| Model-based | [8/8](results.json) | [6/8](stress_results.json) |
| Model-based + PPO residual | [6/8](ppo_results.json) | [4/8](ppo_stress_results.json) |

The model-based controller completed the full 14 cm course. At 16 cm it could climb and stop on the upper landing, but fell on the full-course descent. Another seeded stress course ended in body contact during descent. The stress cases vary several course and dynamics parameters, so these runs give individual outcomes rather than a riser-height limit.

On matched courses with injected riser errors, the fixed-estimate controller completed 13/40 trials and contact height correction completed 36/40. On a separate set with both riser and edge errors, the counts were 1/12 and 6/12. The [contact experiment report](CONTACT_RESULTS.md) includes the paired outcomes, the timing variants, and the force, work and slip measurements.

## Reproduce the experiments

```powershell
python evaluate.py --json local-baseline.json
python evaluate.py --stress --json local-stress.json
python evaluate.py --policy runs/ppo_32768/final_model.zip --json local-ppo.json
python evaluate.py --stress --policy runs/ppo_32768/final_model.zip --json local-ppo-stress.json
```

`evaluate.py` returns exit code 1 if any scenario fails. The bundled PPO checkpoint was trained for 32,768 steps with four workers and seed 17. It updates at 50 Hz and adds up to ±3 N·m per leg joint. To train another run, use `python learn.py --workers 4 --steps 250000 --seed 17 --out runs/experiment1`. Use `--resume` with a checkpoint and a fresh output directory to continue training.

```powershell
python walk.py --rise-error -0.008
python walk.py --rise-error -0.008 --adaptation height
python uncertainty.py
python holdout.py
python summarize.py
```

The last three commands regenerate `uncertainty.csv`, `holdout.csv`, and `CONTACT_RESULTS.md` in place. To regenerate the side-by-side MP4, install the optional packages with `python -m pip install opencv-python imageio imageio-ffmpeg`, then run `python comparison_video.py`.

## Project files

| Files | Purpose |
| --- | --- |
| [walk.py](walk.py), [gait.py](gait.py), [controller.py](controller.py) | Simulation entry point, foothold and motion planning, torque and contact control |
| [g1_walk.xml](g1_walk.xml), [g1_29dof.xml](g1_29dof.xml), [meshes/](meshes/) | MuJoCo scene, robot model, and geometry |
| [learn.py](learn.py), [evaluate.py](evaluate.py) | PPO residual training and repeatable evaluation suites |
| [uncertainty.py](uncertainty.py), [holdout.py](holdout.py), [summarize.py](summarize.py), [comparison_video.py](comparison_video.py) | Matched trials, independent trials, report generation, and side-by-side video rendering |
| [uncertainty.csv](uncertainty.csv), [holdout.csv](holdout.csv), [training.log](training.log), [final_model.zip](runs/ppo_32768/final_model.zip) | Per-trial data, training output, and the checkpoint used for the recorded PPO runs |

The G1 model and meshes are based on the [Unitree Robotics MuJoCo assets](https://github.com/unitreerobotics/unitree_mujoco/tree/main/unitree_robots/g1). The upstream notice accompanies the model in [LICENSE-UNITREE](LICENSE-UNITREE).

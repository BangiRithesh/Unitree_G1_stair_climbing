"""Matched riser-estimation experiment. Run python uncertainty.py from this folder."""
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from gait import Course
from walk import run


def trial(job):
    seed, mode = job
    rng = np.random.default_rng(seed)
    course = Course(rng.uniform(.065,.105), rng.uniform(.28,.315),
                    int(rng.integers(2,5)), start=rng.uniform(.85,1.35))
    error = (-1 if seed%2 else 1)*(.004,.008,.012,.016)[(seed//2)%4]
    friction = rng.uniform(.85,1.05)
    mass = rng.uniform(.96,1.04)
    result = run(course, friction=friction, mass_scale=mass,
                 rise_error=0. if mode=="oracle" else error,
                 adaptation="off" if mode=="oracle" else mode)
    result.pop("ascent_first_foot")
    return dict(seed=seed,mode=mode,error_m=0 if mode=="oracle" else error,
                approach=course.start,friction=friction,pelvis_mass_scale=mass,**result)


if __name__ == "__main__":
    modes = ("oracle","off","timing","height","both")
    jobs = [(seed,mode) for seed in range(8100,8140) for mode in modes]
    with ProcessPoolExecutor(6) as pool, Path("uncertainty.csv").open("w",newline="") as f:
        writer = None
        for index,row in enumerate(pool.map(trial,jobs)):
            if writer is None:
                writer = csv.DictWriter(f,fieldnames=row.keys())
                writer.writeheader()
            writer.writerow(row)
            f.flush()
            if (index+1)%20==0:
                print(f"{index+1}/{len(jobs)}",flush=True)

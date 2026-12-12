"""Independent paired trials with errors in both riser height and staircase position."""
import csv
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from walk import run
from gait import Course

def trial(job):
    seed,mode=job
    rng=np.random.default_rng(seed)
    c=Course(rng.uniform(.065,.105),rng.uniform(.28,.315),int(rng.integers(2,5)),start=rng.uniform(.85,1.35))
    error=rng.choice([-1,1])*rng.uniform(.004,.016)
    edge=rng.uniform(-.025,.025)
    friction=rng.uniform(.85,1.05)
    mass=rng.uniform(.96,1.04)
    result=run(c,friction=friction,mass_scale=mass,rise_error=error,edge_error=edge,adaptation=mode)
    return dict(seed=seed,mode=mode,rise_error_m=error,edge_error_m=edge,**result)

if __name__=='__main__':
    with ProcessPoolExecutor(4) as pool, open('holdout.csv','w',newline='') as out:
        writer=None
        for row in pool.map(trial,[(i,m) for i in range(9300,9312) for m in ('off','height')]):
            if writer is None:
                writer=csv.DictWriter(out,fieldnames=row)
                writer.writeheader()
            writer.writerow(row)
            out.flush()

"""Render a matched trial with the same course and erroneous map in both panels."""
import csv
from pathlib import Path
import cv2
import imageio.v2 as imageio
import mujoco
import numpy as np
from controller import Walker
from gait import Course

def main():
    rows = list(csv.DictReader(Path('uncertainty.csv').open()))
    trial = next(row for row in rows if row['seed']=='8101' and row['mode']=='height')
    course = Course(float(trial['rise']),float(trial['tread']),int(trial['steps']),float(trial['approach']))
    robots = [Walker(course, friction=float(trial['friction']), mass_scale=float(trial['pelvis_mass_scale']),
                     rise_error=float(trial['error_m']), adaptation=mode) for mode in ('off','height')]
    cameras = [mujoco.MjvCamera(),mujoco.MjvCamera()]
    with mujoco.Renderer(robots[0].model,272,480) as left, mujoco.Renderer(robots[1].model,272,480) as right, imageio.get_writer('contact_comparison.mp4',fps=25,codec='libx264',ffmpeg_params=['-crf','23','-movflags','+faststart']) as writer:
        tick=0
        while any(r.result is None for r in robots):
            for r in robots:
                r.step()
            # Sample the 200 Hz simulation at 25 fps for real-time playback.
            if tick%8==0:
                frames=[]
                for r,ren,cam,title in zip(robots,(left,right),cameras,('Fixed stair estimate','Contact height correction')):
                    cam.azimuth,cam.elevation,cam.distance=105,-13,3.
                    cam.lookat[:]=r.data.subtree_com[r.root]
                    ren.update_scene(r.data, camera=cam)
                    frame=ren.render().copy()
                    cv2.putText(frame,title,(12,26),0,.62,(255,255,255),2)
                    cv2.putText(frame,f"{r.data.time:.1f}s   {r.result or 'walking'}",(12,254),0,.58,(255,255,255),2)
                    frames.append(frame)
                writer.append_data(np.hstack(frames))
            tick+=1
    print([r.result for r in robots])
if __name__=='__main__':
    main()

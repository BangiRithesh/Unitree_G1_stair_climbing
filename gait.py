"""Footstep and centre-of-mass references for a measured, straight staircase."""
from dataclasses import dataclass

import numpy as np
from scipy.interpolate import CubicSpline


@dataclass(frozen=True)
class Course:
    rise: float = .10
    tread: float = .30
    count: int = 5
    start: float = 2.
    landing: float = 1.2
    ascend_only: bool = False

    def __post_init__(self):
        if not (.0 <= self.rise <= .20 and .25 <= self.tread <= .38 and self.count >= 1):
            raise ValueError("Use a rise of 0..0.20 m, tread of 0.25..0.38 m and a positive step count.")
        if not (.5 <= self.start and self.landing >= self.tread):
            raise ValueError("The approach must be at least 0.5 m and the landing at least one tread long.")
        if self.down + self.count*self.tread + 1.2 > 18.8 or self.count * self.rise > 2.35:
            raise ValueError("Course exceeds the heightfield.")

    @property
    def down(self):
        return self.start + self.count * self.tread + self.landing

    @property
    def finish(self):
        if self.ascend_only:
            return self.down - .3
        return self.down + self.count * self.tread + 1.2

    def height(self, x):
        up = np.clip(np.floor((x - self.start) / self.tread) + 1, 0, self.count)
        down = np.clip(np.floor((x - self.down) / self.tread) + 1, 0, self.count)
        return (up - down) * self.rise

    def centers(self, start_x):
        # End each level stretch half a tread before its outgoing edge.
        before = self.start - self.tread / 2
        approach = np.linspace(start_x, before, int(np.ceil((before - start_x) / self.tread)) + 1)[1:]
        ascent = self.start + (np.arange(self.count) + .5) * self.tread
        landing = np.linspace(ascent[-1], self.down - self.tread / 2,
                              round(self.landing / self.tread) + 1)[1:]
        if self.ascend_only:
            return np.concatenate((approach, ascent, landing))
        descent = self.down + (np.arange(self.count) + .5) * self.tread
        exit_walk = np.linspace(descent[-1], self.finish + .15, 6)[1:]
        return np.concatenate((approach, ascent, landing, descent, exit_walk))


def smooth(u):
    u = np.clip(u, 0., 1.)
    return u**3 * (10 + u * (-15 + 6 * u))


class Gait:
    """Each phase transfers load, lifts one foot, advances it, then sets it down."""
    transfer = .32
    swing = .90
    hold = .03
    settle = 1.

    def __init__(self, course, ankles, com, clearance=.055):
        self.course = course
        self.clearance = clearance
        self.period = self.transfer + self.swing + self.hold
        self.initial_com = com.copy()
        self.support_height = com[2] - ankles[:, 2].mean()
        self.poses = [ankles.copy()]
        centers = course.centers(ankles[:, 0].mean() + .035)
        sequence = []
        for x in centers:
            # On steep ascents, bring the trailing leg onto the same tread
            # before asking the leading knee to clear another riser.
            if course.rise >= .15 and course.start-course.tread < x < course.start+course.count*course.tread:
                sequence.append(x)
            sequence.append(x)
            if not course.ascend_only and course.down - course.tread <= x < course.down + course.count*course.tread:
                margin = min(.055, course.tread/2 - .095)
                sequence[-1] -= margin
                sequence.append(x + margin)
        for i, x in enumerate([*sequence, centers[-1]]):
            feet = self.poses[-1].copy()
            feet[i % 2, 0] = x - .035
            feet[i % 2, 2] = ankles[i % 2, 2] + course.height(x)
            self.poses.append(feet)
        self.duration = self.settle + (len(self.poses) - 1) * self.period + self.transfer + 1.

        # Invert the linear inverted pendulum relation p = c - h/g * c''.
        # A two-sided exponential kernel previews the next support change.
        self.grid = np.arange(0, self.duration + .03, .01)
        zmp = np.array([self._phase(t)[0][:3] for t in self.grid])
        omega = np.sqrt(9.81 / self.support_height)
        kernel = np.exp(-omega * np.abs(np.arange(-200, 201) * .01))
        kernel /= kernel.sum()
        preview = np.column_stack([
            np.convolve(np.pad(axis, 200, mode="edge"), kernel, mode="valid")
            for axis in zmp.T
        ])

        self.com_spline = CubicSpline(self.grid, preview, axis=0)

    def over(self, ankle):
        return ankle + np.array([.035, 0., self.support_height])

    def _phase(self, time):
        t = max(0., time - self.settle)
        i = min(int(t / self.period), len(self.poses) - 1)
        phase = t - i * self.period
        feet = self.poses[i].copy()
        moving = i % 2
        stance = 1 - moving
        begin = self.initial_com if i == 0 else self.over(feet[moving])
        end = self.over(feet[stance])
        finished = i == len(self.poses) - 1
        if finished:
            end = self.over(feet.mean(axis=0))
        com = begin + (end - begin) * smooth(phase / self.transfer)
        single = None
        if not finished and phase >= self.transfer:
            u = min(1., (phase - self.transfer) / self.swing)
            goal = self.poses[i + 1][moving]
            start = feet[moving].copy()
            peak = max(start[2], goal[2]) + self.clearance
            feet[moving, 0] += (goal[0] - start[0]) * smooth((u - .16) / .68)
            feet[moving, 2] += ((peak - start[2]) * smooth(u / .40)
                                + (goal[2] - peak) * smooth((u - .60) / .40))
            if u < 1.:
                single = stance
        pitch = np.zeros(2)
        use_toe_off = self.course.ascend_only or feet[:, 0].max() < self.course.down - .5
        if not finished and i > 0 and use_toe_off:
            pitch[moving] = .48 * smooth(phase / self.transfer) * (1 - smooth((phase - self.transfer) / (.48*self.swing)))
        for f, angle in enumerate(pitch):
            feet[f, 0] += .12*(1-np.cos(angle)) + .035*np.sin(angle)
            feet[f, 2] += .12*np.sin(angle) + .035*(np.cos(angle)-1)
        return np.concatenate((com, feet.ravel(), pitch)), single, i

    def sample(self, time):
        """Return the centre of mass, ankle positions and pitches, support foot, and phase index."""
        ref, support, index = self._phase(time)
        ref[:3] = self.com_spline(min(time, self.grid[-1]))
        ref[2] = min(ref[2], self.com_spline(min(time + .67, self.grid[-1]))[2])
        return ref, support, index

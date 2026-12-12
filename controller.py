"""Torque control of the free-floating Unitree G1 in MuJoCo."""
from pathlib import Path
from dataclasses import replace

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from gait import Course, Gait, smooth


class Walker:
    def __init__(self, course=Course(), clearance=.055, friction=1., mass_scale=1., rise_error=0., adaptation='off', edge_error=0.):
        self.course = course
        self.model = m = mujoco.MjModel.from_xml_path(str(Path(__file__).with_name("g1_walk.xml")))
        width = int(m.hfield_ncol[0])
        half_length = m.hfield_size[0, 0]
        x = np.linspace(-half_length, half_length, width)
        m.hfield_data.reshape(-1, width)[:] = course.height(x) / m.hfield_size[0, 2]
        colliders = (m.geom_bodyid != 0) & (m.geom_contype != 0)
        m.geom_contype[colliders] |= 2
        m.body_contype[np.unique(m.geom_bodyid[colliders])] |= 2
        floor = m.geom("floor").id
        m.geom_contype[floor] = m.geom_conaffinity[floor] = 0
        self.data = d = mujoco.MjData(m)
        self.root = m.body("pelvis").id
        self.feet = [m.body(side + "_ankle_roll_link").id for side in ("left", "right")]
        self.ground = set(np.flatnonzero(m.geom_bodyid == 0))
        self.pads = [np.flatnonzero((m.geom_bodyid == foot) &
                    (m.geom_type == mujoco.mjtGeom.mjGEOM_SPHERE)) for foot in self.feet]
        m.geom_friction[:, 0] = friction
        m.body_mass[self.root] *= mass_scale
        m.body_inertia[self.root] *= mass_scale
        mujoco.mj_setConst(m, d)
        self.joints = m.actuator_trnid[:, 0]
        self.qa = m.jnt_qposadr[self.joints]
        self.va = m.jnt_dofadr[self.joints]
        self.rest = np.zeros(m.nu)
        for idx, joint in enumerate(self.joints):
            name = m.joint(joint).name
            for suffix, angle in (("hip_pitch_joint", -.65), ("knee_joint", 1.30),
                                  ("ankle_pitch_joint", -.65), ("elbow_joint", .65)):
                if name.endswith(suffix):
                    self.rest[idx] = angle
            sign = 1 if name.startswith("left") else -1
            if name.endswith("hip_roll_joint"):
                self.rest[idx] = -.085 * sign
            if name.endswith("ankle_roll_joint"):
                self.rest[idx] = .085 * sign
            if name.endswith("shoulder_roll_joint"):
                self.rest[idx] = .18 * sign
        d.qpos[self.qa] = self.rest
        mujoco.mj_forward(m, d)
        d.qpos[2] -= (d.geom_xpos[self.pads, 2] - m.geom_size[self.pads, 0]).min() + .0003
        mujoco.mj_forward(m, d)
        # Keep the planner's estimate separate from the simulated terrain.
        self.plan = replace(course, rise=course.rise + rise_error, start=course.start + edge_error)
        if adaptation not in ('off', 'height', 'timing', 'both'):
            raise ValueError('Unknown adaptation mode')
        self.adaptation = adaptation
        self.clock = 0.
        self.delay = 0.
        self.pad_slip = 0.
        self.previous_pads = {}
        self.height_error = self.filtered_error = 0.
        self.work = self.slip = self.peak_force = 0.
        self.last_positions = d.xpos[self.feet].copy()
        self.last_loaded = set()
        self.probe = None
        if adaptation in ('height', 'both'):
            # Estimate trajectory sensitivity without querying the world's heightfield.
            self.probe_delta = -.0001 if .1499 <= self.plan.rise < .15 or self.plan.rise > .1999 else .0001
            probe_course = replace(self.plan, rise=self.plan.rise + self.probe_delta)
            self.probe = Gait(probe_course, d.xpos[self.feet], d.subtree_com[self.root], clearance)
        self.gait = Gait(self.plan, d.xpos[self.feet], d.subtree_com[self.root], clearance)
        self.previous_ref = self.gait.sample(0)[0]
        self.previous_velocity = np.zeros(11)
        self.previous_jac = None
        self.gain = np.r_[np.full(3, 90.), np.full(3, 150.), np.tile([320.]*3 + [210.]*3, 2)]
        self.jac = np.zeros((18, m.nv))

        self.seen = set()
        self.peak_tilt = 0.
        self.descended = set()
        self.first_foot = {}
        self.contact_force = np.empty(6)
        self.result = None

    def torque(self, residual=None):
        m, d = self.model, self.data
        dt = m.opt.timestep
        ref, support, _ = self.gait.sample(self.clock)
        if self.probe is not None:
            self.filtered_error += .06 * (self.height_error - self.filtered_error)
            probe_ref = self.probe.sample(self.clock)[0]
            # Correct the vertical references for the centre of mass and both ankles.
            for k in (2, 5, 8):
                ref[k] += self.filtered_error * (probe_ref[k]-ref[k]) / self.probe_delta
        vel = (ref - self.previous_ref) / dt
        acc = (vel - self.previous_velocity) / dt
        self.previous_velocity, self.previous_ref = vel, ref
        J = self.jac
        mujoco.mj_jacSubtreeCom(m, d, J[:3], self.root)
        pelvis_rot = d.xmat[self.root].reshape(3, 3)
        J[3:6, 3:6] = pelvis_rot
        err = np.zeros(18)
        err[:3] = ref[:3] - d.subtree_com[self.root]
        err[3:6] = -Rotation.from_matrix(pelvis_rot).as_rotvec()
        if not self.plan.ascend_only:
            # Lean into the descent to keep the loaded ankle within dorsiflexion range.
            approach = smooth((ref[0] - self.plan.down + .85) / .65)
            exit_phase = smooth((ref[0] - self.plan.down - self.plan.count*self.plan.tread) / .75)
            steepness = smooth((self.plan.rise - .12) / .02)
            lean = min(.48, 4.8*self.plan.rise) + .16*steepness
            err[4] += lean * approach * (1 - exit_phase)
        desired_v = np.zeros(18)
        desired_a = np.zeros(18)
        desired_v[:3], desired_a[:3] = vel[:3], acc[:3]
        for f, body in enumerate(self.feet):
            i, k = 6 + 6*f, 3 + 3*f
            mujoco.mj_jacBody(m, d, J[i:i+3], J[i+3:i+6], body)
            err[i:i+3] = ref[k:k+3] - d.xpos[body]
            err[i+3:i+6] = -Rotation.from_matrix(d.xmat[body].reshape(3, 3)).as_rotvec()
            err[i+4] += ref[9+f]
            desired_v[i+4], desired_a[i+4] = vel[9+f], acc[9+f]
            desired_v[i:i+3], desired_a[i:i+3] = vel[k:k+3], acc[k:k+3]
        task = desired_a + self.gain * err + 2*np.sqrt(self.gain)*(desired_v - J @ d.qvel)
        if self.previous_jac is not None:
            task -= ((J - self.previous_jac) @ d.qvel) / dt
        self.previous_jac = J.copy()
        # Six floating-base coordinates, twelve leg joints, then the upper body.
        qacc = np.zeros(m.nv)
        qacc[18:] = 160*(self.rest[12:] - d.qpos[self.qa[12:]]) - 24*d.qvel[18:]
        qacc[:18] = np.linalg.lstsq(J[:, :18], task - J[:, 18:] @ qacc[18:], rcond=.015)[0]
        generalized = np.empty(m.nv)
        mujoco.mj_mulM(m, d, generalized, qacc)
        generalized += d.qfrc_bias - d.qfrc_passive
        force = generalized[:3].copy()
        moment = pelvis_rot @ generalized[3:6]
        centers = d.xpos[self.feet].copy()
        centers[:, 0] += .035
        arms = centers - d.qpos[:3]
        if support is None:
            # Share the vertical load so the two sole moments stay small.
            moment_left = np.cross(arms[0], force)
            delta = np.cross(arms[1], force) - moment_left
            right = np.clip((moment - moment_left) @ delta / max(delta @ delta, 1e-9), 0., 1.)
        else:
            right = float(support)
        moment -= np.cross((1-right)*arms[0] + right*arms[1], force)
        for f, fraction in enumerate((1-right, right)):
            i = 6 + 6*f
            ankle_moment = moment + np.cross(centers[f] - d.xpos[self.feet[f]], force)
            generalized -= fraction * (J[i:i+3].T @ force + J[i+3:i+6].T @ ankle_moment)
        tau = generalized[self.va]
        if residual is not None:
            tau[:12] += residual
        d.ctrl[:] = np.clip(tau, *m.actuator_ctrlrange.T)

    def step(self, residual=None):
        if self.result:
            return
        self.torque(residual)
        self.work += self.model.opt.timestep * np.abs(self.data.ctrl*self.data.qvel[self.va]).sum()
        mujoco.mj_step(self.model, self.data)
        d = self.data
        tilt = np.rad2deg(np.arccos(np.clip(d.xmat[self.root, 8], -1., 1.)))
        self.peak_tilt = max(self.peak_tilt, tilt)
        supported = set()
        pads = {}
        for ci, contact in enumerate(d.contact):
            if (not any(g in self.ground for g in contact.geom)) or contact.efc_address < 0:
                continue
            other = contact.geom[0] if contact.geom[1] in self.ground else contact.geom[1]
            if self.model.geom_bodyid[other] not in self.feet:
                self.result = "body contact"
                return
            mujoco.mj_contactForce(self.model, d, ci, self.contact_force)
            self.peak_force = max(self.peak_force, float(self.contact_force[0]))
            if self.contact_force[0] < 5 or abs(contact.frame[2]) < .8:
                continue
            foot = self.feet.index(self.model.geom_bodyid[other])
            supported.add(foot)
            # Measure slip by tracking the same point on the pad between frames.
            if other not in pads:
                rotation = d.geom_xmat[other].reshape(3, 3)
                origin = d.geom_xpos[other]
                if other in self.previous_pads:
                    local, old_world = self.previous_pads[other]
                    motion = origin + rotation @ local - old_world
                    normal = contact.frame[:3]
                    self.pad_slip += np.linalg.norm(motion - normal*(normal @ motion))
                pads[other] = (rotation.T @ (contact.pos-origin), contact.pos.copy())
            x = contact.pos[0]
            if self.probe is not None and self.plan.start <= x < self.plan.start+self.plan.count*self.plan.tread:
                level = 1 + int((x-self.plan.start)/self.plan.tread)
                center = self.plan.start+(level-.5)*self.plan.tread
                if abs(x-center) < .36*self.plan.tread:
                    # Near the tread centre, sole height divided by level estimates one riser.
                    sole = d.geom_xpos[other,2]-self.model.geom_size[other,0]
                    self.height_error = np.clip(sole/level-self.plan.rise,-.025,.025)
            if self.course.start <= x < self.course.start + self.course.count*self.course.tread:
                tread = int((x-self.course.start)/self.course.tread)
                self.seen.add(tread)
                self.first_foot.setdefault(tread, foot)
            if self.course.down <= x < self.course.down + self.course.count*self.course.tread:
                self.descended.add(int((x-self.course.down)/self.course.tread))
        self.previous_pads = pads
        for f in supported & self.last_loaded:
            self.slip += np.linalg.norm(d.xpos[self.feet[f], :2]-self.last_positions[f,:2])
        self.last_positions[:] = d.xpos[self.feet]
        self.last_loaded = supported
        clock_step = self.model.opt.timestep
        if self.adaptation in ('timing','both'):
            t = self.clock-self.gait.settle
            index = int(max(0., t)/self.gait.period)
            phase = t-index*self.gait.period
            if (index < len(self.gait.poses)-1 and phase >= self.gait.transfer+self.gait.swing
                    and self.plan.start < self.gait.poses[index+1][index%2,0] < self.plan.down+self.plan.count*self.plan.tread
                    and index%2 not in supported and self.delay < .08):
                self.delay += clock_step
                clock_step *= .75
            elif phase < self.gait.transfer:
                self.delay = 0.
        self.clock += clock_step
        if tilt > 45 or not np.isfinite(d.qpos).all():
            self.result = "fell"
        elif self.clock >= self.gait.duration:
            stopped = np.linalg.norm(d.qvel[:3]) < .10 and tilt < 12
            descent_done = self.course.ascend_only or len(self.descended) == self.course.count
            self.result = ("complete" if stopped and len(supported) == 2 and descent_done and d.qpos[0] >= self.course.finish
                           and len(self.seen) == self.course.count else "incomplete")

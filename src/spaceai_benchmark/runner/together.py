"""Episodes side by side in one model, a world each.

    python -m spaceai_benchmark.runner.together < jobs

A job is one line, tab separated: the log file, then the arguments of `run_episode`. Its log ends with its exit code,
the one of `run_episode`. A substep is a fixed number of kernel launches and costs nearly the same for many small worlds as for one,
so rows run in bundles (tools/dp_eval_shard.sh, TOGETHER).

Each row is `episode.episode`, which plans, measures and writes the files of a run alone. What touches the model it asks for,
and here every row's ask is answered at once: the scene, the substeps, the images and the policy's actions. Worlds do not meet,
and each object keeps the particle colours it has alone, so its vertices are solved in the same order. The sums over contacts are
exact (`sim.on_grid`) and each row's images are drawn from a model of its own (`tofu_cameras.DrawnCell`), so on one card a
row gives the arrays it gives alone, to the byte. A row that ends or fails before the others leaves its gripper where it is, and
they go on. Every run.json says how many ran together (timing.worlds, timing.world).
"""

import contextlib
import os
import sys
import time
import traceback
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import warp as wp

import newton

from .. import policy as P
from . import settled, sim
from .episode import PolicyError, StageClock, episode, out_of_memory
from .manifest import POLICY_FAILED

# Settings the rows of one model share, and those that only a run alone knows.
SHARED = ("device", "use_graph", "iterations", "solver_steps", "fps", "substeps", "dt_s", "contact_ke", "contact_kd",
          "soft_contact_gap_m", "friction_epsilon_m_s", "fast_math", "policy_hz")
ALONE = ("settle_only", "barrier_dir", "cam_bench")
# Arrays of a settled state that the solver has once in a model, whatever its worlds.
ONE_PER_MODEL = ("solver._rigid_pose_rebaseline_mask", "solver.body_body_contact_penalty_k", "solver.body_body_contact_lambda")


@wp.kernel
def object_stats_each(q: wp.array(dtype=wp.vec3), m: wp.array(dtype=float), inv_mass: wp.array(dtype=float), size: int,
                      k_ptr: wp.array(dtype=wp.int32), out_com: wp.array2d(dtype=wp.vec3d), out_min_z: wp.array2d(dtype=float),
                      out_lo: wp.array3d(dtype=float), out_hi: wp.array3d(dtype=float)):
    """`sim.object_stats` for worlds of `size` particles."""
    i = wp.tid()
    k, w, p = k_ptr[0], i // size, q[i]
    wp.atomic_add(out_com, k, w, sim.on_grid(p * (m[i] * inv_mass[w])))
    wp.atomic_min(out_min_z, k, w, p[2])
    for c in range(3):
        wp.atomic_min(out_lo, k, w, c, p[c])
        wp.atomic_max(out_hi, k, w, c, p[c])


@wp.kernel
def count_each(count: wp.array(dtype=wp.int32), shape: wp.array(dtype=wp.int32), shape_world: wp.array(dtype=wp.int32),
               k_ptr: wp.array(dtype=wp.int32), out_count: wp.array2d(dtype=wp.int32)):
    c = wp.tid()
    if c < count[0]:
        wp.atomic_add(out_count, k_ptr[0], shape_world[shape[c]], 1)


class World(sim.Scene):
    """One row's scene, in the model of `Worlds`."""

    def __init__(self, s, card, verts, tets, initial_poses, rot_xyzw, arm_q0):
        self.mu, self.initial_poses = card["mu"], initial_poses
        self.builder = b = self.add(s, card, verts, tets, initial_poses, rot_xyzw, arm_q0)
        self.table = super().slots(b.body_label, b.shape_body)     # with the ids it has alone, which its records keep
        b.color()
        self.colours = np.full(b.particle_count, -1)
        for i, group in enumerate(b.particle_color_groups):
            self.colours[np.asarray(group)] = i

    def slots(self):
        return self.table

    def join(self, all_, world, body0, shape0):
        """Take its place in the finished model: from here its ids are the model's."""
        self.all, self.world, self.model, self.builder, self.body0 = all_, world, all_.model, None, body0
        self.state0, self.state1, self.soft_contact_max = all_.state0, all_.state1, all_.soft_contact_max
        self.size = len(self.colours)
        mass = self.model.particle_mass[world * self.size:(world + 1) * self.size].numpy()
        self.object_mass_kg = float(mass.astype(np.float64).sum())
        for ids in (self.pad_body, self.link_body, self.kin_body, self.arm_body):
            ids[:] = [body0 + i for i in ids]
        for ids in (self.pad_shape, self.link_shape, self.arm_shape, *self.cell_shapes.values()):
            ids[:] = [shape0 + i for i in ids]

    def restore(self, arrays):
        present = dict(settled.saved_arrays(self.all))
        if missing := sorted(set(present) - set(arrays)):
            raise ValueError(f"settled state lacks {missing}")
        for name, a in present.items():
            v = arrays[name]
            if name in ONE_PER_MODEL:
                value = self.all.constants.setdefault(name, v.reshape(-1)[0])
                if (v != value).any():
                    raise ValueError(f"{name}: not one value for all worlds, and the solver has one for the model")
                a.fill_(value)
                continue
            part = a[self.world * len(v):(self.world + 1) * len(v)]
            if len(a) != len(v) * self.all.worlds or part.numpy().shape != v.shape:
                raise ValueError(f"{name}: saved shape {v.shape}, {a.numpy().shape} for {self.all.worlds} worlds")
            part.assign(v)
        wp.synchronize_device(self.model.device)
        return sorted(present)

    def particles(self):
        return self.all.particles()[self.world * self.size:(self.world + 1) * self.size]


class Worlds(sim.Scene):
    """The model of all the rows."""

    def __init__(self, scenes):
        self.settings, self.worlds, self.constants = scenes[0].settings, len(scenes), {}
        for key in SHARED:
            if len({one.settings.get(key) for one in scenes}) > 1:
                raise ValueError(f"rows of one model have one {key}")
        if len({(one.mu, len(one.colours), len(one.kin_body)) for one in scenes}) > 1:
            raise ValueError("rows of one model have one friction, mesh and gripper")
        master = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
        first = []
        for one in scenes:
            first.append((master.body_count, master.shape_count))
            master.add_world(one.builder)
        master.color()
        colours = np.concatenate([one.colours for one in scenes])
        master.set_coloring([np.nonzero(colours == i)[0] for i in range(colours.max() + 1)])
        self.finish(master.finalize(), scenes[0].mu, self.worlds)
        self.scenes = scenes
        for w, (one, (body0, shape0)) in enumerate(zip(scenes, first)):
            one.join(self, w, body0, shape0)
        self.pad_body, self.kin_body = ([b for one in scenes for b in getattr(one, name)] for name in ("pad_body", "kin_body"))

    def slots(self):
        """`Scene.slots` with the slots of the worlds one after another."""
        shapes, names, keys, jaws, kinds = zip(*(one.table for one in self.scenes))
        n = len(names[0])
        return (np.concatenate([np.where(s < 0, s, s + w * n) for w, s in enumerate(shapes)]), sum(names, []), sum(keys, []),
                [j if j < 0 else 2 * w + j for w, some in enumerate(jaws) for j in some], sum(kinds, []))


class Steppers(sim.Stepper):
    """The substeps of all the worlds and their records."""

    def __init__(self, scene, n_substeps, use_graph):
        self.windows, self.read_at = {}, None
        super().__init__(scene, n_substeps, use_graph)
        self.poses = self.pose_host.numpy().reshape(self.n, scene.worlds, -1, 7)
        for w, one in enumerate(scene.scenes):
            for j, (p, q) in enumerate(one.initial_poses):
                self.poses[:, w, j, :3], self.poses[:, w, j, 3:] = p, q

    def make_state_records(self):
        dev, W = self.device, self.scene.worlds
        self.inv_mass = wp.array([1.0 / one.object_mass_kg for one in self.scene.scenes], dtype=float, device=dev)
        self.rec_com = wp.zeros((self.n, W), dtype=wp.vec3d, device=dev)
        self.rec_min_z = wp.full((self.n, W), 1.0e9, dtype=float, device=dev)
        self.rec_lo = wp.full((self.n, W, 3), 1.0e9, dtype=float, device=dev)
        self.rec_hi = wp.full((self.n, W, 3), -1.0e9, dtype=float, device=dev)
        self.rec_each = wp.zeros((self.n, W), dtype=wp.int32, device=dev)
        self.rec_count, self.rec_rigid = (wp.zeros(self.n, dtype=wp.int32, device=dev) for _ in range(2))

    def record_state(self, state):
        model, c = self.scene.model, self.scene.contacts
        wp.launch(object_stats_each, dim=model.particle_count,
                  inputs=[state.particle_q, model.particle_mass, self.inv_mass, self.scene.scenes[0].size, self.k_ptr],
                  outputs=[self.rec_com, self.rec_min_z, self.rec_lo, self.rec_hi], device=self.device)
        wp.launch(count_each, dim=c.soft_contact_max,
                  inputs=[c.soft_contact_count, c.soft_contact_shape, model.shape_world, self.k_ptr], outputs=[self.rec_each],
                  device=self.device)
        wp.launch(sim.record_misc, dim=self.n_pads,
                  inputs=[c.soft_contact_count, c.rigid_contact_count, state.body_q, self.pad_body, self.k_ptr],
                  outputs=[self.rec_count, self.rec_rigid, self.rec_pad], device=self.device)

    def run(self, n, live):
        """The next `n` substeps; the worlds not in `live` stand where they are."""
        k, m = self.k_host, self.nkin
        for w in set(range(self.scene.worlds)) - set(live):
            self.poses[k:k + n, w] = self.poses[k - 1, w]
        if self.pose_host is not self.pose_dev:
            wp.copy(self.pose_dev, self.pose_host, dest_offset=m * k, src_offset=m * k, count=m * n)
        self.windows.clear()
        super().run(n)

    def window(self, a, b):
        """Slot forces [b - a, worlds, slots, 3] and pad poses [b - a, worlds, 2, 7] of substeps a .. b - 1."""
        if (a, b) not in self.windows:
            m, shape = self.n_pads, (b - a, self.scene.worlds, -1)
            self.windows[a, b] = (self.rec_g[a:b].numpy().reshape(*shape, 3), self.rec_pad[m * a:m * b].numpy().reshape(*shape, 7))
        return self.windows[a, b]

    def raw_records(self):
        """Every world's records on the host, read once after the last substep."""
        if self.read_at != self.k_host:
            wp.synchronize_device(self.device)
            peak, room = int(self.rec_count.numpy().max()), int(self.scene.contacts.soft_contact_max)
            if peak >= room or self.rec_rigid.numpy().any():
                raise Lost(f"no row of this run counts: {peak} contacts in {room}, or bodies of two worlds in contact")
            shape = (self.n, self.scene.worlds, -1)
            self.raw = {
                "g": self.rec_g.numpy().reshape(*shape, 3), "normal_sum": self.rec_n.numpy().reshape(shape),
                "active": self.rec_active.numpy().reshape(shape), "clamped": self.rec_clamped.numpy().reshape(shape),
                "outward": self.rec_outward.numpy().reshape(shape), "com": self.rec_com.numpy(), "min_z": self.rec_min_z.numpy(),
                "bbox_min": self.rec_lo.numpy(), "bbox_max": self.rec_hi.numpy(), "count": self.rec_each.numpy(),
                "rigid_count": np.zeros((self.n, self.scene.worlds), dtype=np.int32),
                "pad_pose": self.rec_pad.numpy().reshape(*shape, 7)}
            self.read_at = self.k_host
        return self.raw


class WorldStepper(sim.Stepper):
    """One row's part of `Steppers`."""

    def __init__(self, all_, scene, n):
        self.all, self.world, self.n, self.steps, self.device = all_, scene.world, n, all_.steps, all_.device
        self.graph, self.graph_error, self.capture_s = all_.graph, all_.graph_error, all_.capture_s
        _, self.slot_names, self.slot_keys, _, self.slot_kind = scene.slots()

    def set_counter(self, k):
        self.all.set_counter(k)

    def upload(self, k0, poses):
        if k0 != self.all.k_host:
            raise RuntimeError(f"poses for substep {k0}, the model is at {self.all.k_host}")
        self.all.poses[k0:k0 + len(poses), self.world] = poses

    def run(self, n):
        raise RuntimeError("the worlds of a model run together")

    def window(self, a, b):
        g, pose = self.all.window(a, b)
        return g[:, self.world, :2].astype(np.float64), pose[:, self.world].astype(np.float64)

    def raw_records(self):
        return {name: v[:self.n, self.world] for name, v in self.all.raw_records().items()}


class Lost(RuntimeError):
    """What ends every row of the model."""


class Model:
    """Answers the asks of the rows: {row: Ask} of one kind -> the answers in the same order. An answer may be an exception,
    which is that row's alone; one that is raised here is every row's."""

    KINDS = ("scene", "stepper", "rig", "render", "act", "run")     # substeps last: when no row wants anything else first

    def __init__(self, policies, beside):
        self.policies, self.beside, self.scenes, self.rigs = policies, beside, {}, {}
        self.pool = ThreadPoolExecutor(min(16, len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else 4))

    def scene(self, asks):
        t0 = time.perf_counter()
        scenes = [World(*ask.args) for ask in asks.values()]
        self.scenes = dict(zip(asks, scenes))
        self.all = Worlds(scenes)
        build_s = time.perf_counter() - t0
        for row, one in self.scenes.items():
            one.build_s = build_s
            self.beside[row].update(worlds=len(scenes), world=one.world)
        return scenes

    def stepper(self, asks):
        self.steppers = Steppers(self.all, max(ask.args[1] for ask in asks.values()), self.all.settings["use_graph"])
        return [WorldStepper(self.steppers, *ask.args[:2]) for ask in asks.values()]

    def rig(self, asks):
        for row, ask in asks.items():
            self.rigs[row] = ask.do(*ask.args, beside=next(iter(self.rigs.values()), None))
        return list(self.rigs.values())

    def render(self, asks):
        rigs, state = [self.rigs[row] for row in asks], self.all.state0
        for one, ask in zip(rigs, asks.values()):
            one.aim(*ask.args, ask.kwargs["arm_q"])
        for one in rigs:
            one.trace(one.scene.follow(state))
        packed = [one.read() for one in rigs]
        return list(self.pool.map(lambda one, p, ask: one.finish(p, ask.kwargs.get("step")), rigs, packed, asks.values()))

    def act(self, asks):
        """The policies' actions. An error of the batch they prepare together is each row's, as the policy has no answer for any."""
        try:
            P.together([self.policies[row] for row in asks], [ask.args[0] for ask in asks.values()])
        except Exception as exc:
            if out_of_memory(exc):
                raise
            return [exc] * len(asks)
        actions = []
        for ask in asks.values():
            try:
                actions.append(ask.do(*ask.args))
            except Exception as exc:
                actions.append(exc)
        return actions

    def run(self, asks):
        n, = {ask.args[0] for ask in asks.values()}
        self.steppers.run(n, [self.scenes[row].world for row in asks])
        return [None] * len(asks)


def run_together(jobs, logs=None):
    """Run [(settings, policy, out folder)] side by side; returns for each its run, or the exception that ended it. `logs`: a file
    for what each row prints."""
    policies = [policy for _, policy, _ in jobs]
    if len({id(p) for p in policies}) != len(jobs):
        raise ValueError("every row needs a policy object of its own")
    for s, _, _ in jobs:
        if s.get("start_state") != "restore" or any(s.get(key) for key in ALONE):
            raise ValueError("rows of one model restore their settled start, without " + ", ".join(ALONE))
    clock, beside = StageClock(), [{} for _ in jobs]
    rows = [episode(*job, clock, one) for job, one in zip(jobs, beside)]
    model, asks, ended = Model(policies, beside), {}, [None] * len(jobs)

    def go_on(row, answer=None):
        asks.pop(row, None)
        with contextlib.redirect_stdout(logs[row]) if logs else contextlib.nullcontext():
            try:
                asks[row] = rows[row].throw(answer) if isinstance(answer, Exception) else rows[row].send(answer)
            except StopIteration as end:
                ended[row] = end.value
            except Lost:
                raise
            except Exception as exc:
                traceback.print_exc(file=sys.stdout)
                ended[row] = exc

    try:
        for row in range(len(jobs)):
            go_on(row)
        while asks:
            kind = next(k for k in model.KINDS if any(ask.what == k for ask in asks.values()))
            some = {row: ask for row, ask in asks.items() if ask.what == kind}
            for row, answer in zip(some, getattr(model, kind)(some)):
                go_on(row, answer)
    except Exception as exc:
        traceback.print_exc()
        ended = [exc if one is None else one for one in ended]
    return ended


def main() -> int:
    from .run_episode import prepare

    lines = [line.rstrip("\n").split("\t") for line in sys.stdin if line.strip()]
    logs = [open(log, "w", buffering=1) for log, *_ in lines]
    ready = []
    for log, (_, *args) in zip(logs, lines):
        with contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
            try:
                ready.append(prepare(args))
            except (Exception, SystemExit) as exc:
                ready.append(exc)
    rows = [i for i, one in enumerate(ready) if not isinstance(one, BaseException)]
    ended = dict(zip(rows, run_together([ready[i][:3] for i in rows], [logs[i] for i in rows]) if rows else ()))
    codes = []
    for i, log in enumerate(logs):
        run, code = ended.get(i, ready[i]), 0
        with contextlib.redirect_stdout(log):
            try:
                if isinstance(run, BaseException):
                    raise run
                ready[i][3](run)
            except SystemExit as exc:
                code = exc.code if isinstance(exc.code, int) else 1
            except Exception as exc:
                print(f"{type(exc).__name__}: {exc}")
                code = POLICY_FAILED if isinstance(exc, PolicyError) else 1
            print("EXIT", code)
        codes.append(code)
    return int(any(codes))


if __name__ == "__main__":
    sys.exit(main())

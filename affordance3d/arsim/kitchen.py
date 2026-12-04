"""A stage-1a kitchen rebuilt on the Mac from its meta.json, and each visit's state (issue AFFO-38).

Same RoboCasa and robosuite commits as the server run, the same object registries (objaverse and lightwheel, in
full: RoboCasa's object draws move its random stream, and on the reset that stream places some appliances), the same
layout, style, seed and object slots, and the generator's own build (affordance3d/revisits/robocasa_scene.py). Each
visit's state then sets every joint and every object pose from meta.json. The rebuild is checked against the truth:
part and object names, order and object models (`build` stops on a difference), and every part's box in both visits
(`box_gap`); the PSNR against the server's frames is in record.py. Runs only in the Mac env "affordance3d-arsim".
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from affordance3d.revisits import robocasa_scene as S


@dataclass
class Kitchen:
    env: object  # the RoboCasa environment
    inv: S.Inventory
    meta: dict
    model: object  # mujoco.MjModel
    data: object  # mujoco.MjData

    def set_visit(self, visit: int) -> None:
        """Every joint and object as recorded for visit 0 ("last visit") or 1 ("now"); absent objects parked away."""
        thetas = {p["name"]: p["visits"][visit]["theta"] for p in self.meta["parts"]}
        poses = {}
        for obj in self.meta["objects"]:
            v = obj["visits"][visit]
            poses[obj["name"]] = (np.asarray(v["pos"]), np.asarray(v["quat_wxyz"])) if v["present"] else None
        S.apply_state(self.env, self.inv, thetas, poses)

    def box_gap(self) -> list[float]:
        """Per visit, the largest gap (m) between a part's box here and in meta.json (0 when rebuilt exactly)."""
        gaps = []
        for visit in (0, 1):
            self.set_visit(visit)
            worst = 0.0
            for mine, truth in zip(self.inv.parts, self.meta["parts"]):
                box = S.union_box(S.geom_boxes(self.env, mine["geoms"]))
                if box is not None and truth["visits"][visit]["aabb_world"] is not None:
                    worst = max(worst, float(np.abs(np.array(box) - np.array(truth["visits"][visit]["aabb_world"])).max()))
            gaps.append(round(worst, 6))
        return gaps


def prepare_runtime(scratch: Path) -> None:
    """Import RoboCasa with its temporary object XML kept in `scratch` (the generator's guard)."""
    import robocasa  # noqa: F401  (registers the environments)

    scratch.mkdir(parents=True, exist_ok=True)
    S.guard_asset_writes(scratch)


def build(meta: dict, gen: dict) -> Kitchen:
    """The kitchen of `meta` (a stage-1a pair) as the generator built it; `gen` is the generator config."""
    scene = meta["scene"]
    env = S.build(scene["layout"], scene["style"], scene["env_seed"], [tuple(s) for s in scene["object_slots"]],
                  gen["scenes"])
    inv = S.inventory(env, gen)
    mine = [p["name"] for p in inv.parts] + [f"{o['name']}={o['asset']}" for o in inv.objects]
    truth = [p["name"] for p in meta["parts"]] + [f"{o['name']}={o['asset']}" for o in meta["objects"]]
    if mine != truth:
        diff = next(((a, b) for a, b in zip(mine, truth) if a != b), (len(mine), len(truth)))
        raise SystemExit(f"rebuilt kitchen differs from meta.json (first difference: {diff}); are the object registries "
                         "complete (envs/local/setup_ar_sim_env.sh assets)?")
    model, data = env.sim.model._model, env.sim.data._data
    model.geom_group[inv.robot_geoms] = S.HIDDEN_GROUP
    model.vis.global_.ipd = 0.0  # one eye, as the stage-1a camera
    kitchen = Kitchen(env, inv, meta, model, data)
    kitchen.set_visit(1)
    return kitchen

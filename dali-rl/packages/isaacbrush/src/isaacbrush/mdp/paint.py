"""Paint command of ``Leo-Paint-SO101``: the window, target and canvas of each environment, and the terms reading it.

The command of an episode is a window of the sheet and the coverage to reach in it; both stay fixed. The command
keeps the paint state of every environment (canvas, load, error) and advances it once per control step, right after
the physics, from the mechanical state read in the simulator. Observations, rewards and the lost-brush termination
are those of the paint model, which the agent receives as ``model`` and calls on its own imagined states.

An episode starts from a recorded instant of a reference execution, restored by the library reset term; without
that term (recording, tests) it starts with a blank target on a window centered on the sheet.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch
from tensordict import TensorDict

from isaaclab.managers import CommandTerm
from isaaclab.markers import VisualizationMarkers

from leo.brush.canvas import pixel_centers

from ..dr.config import merged
from ..dr.layout import Layout
from ..dr.randomizer import randomizer
from .brush import BrushReader
from .events import body_shape_friction
from .paint_model import ARM_TARGET, CONTEXT_DIM, JOINT_POS, JOINT_VEL, RECORDED, REWARD_TERMS, RIGID_DIM, PaintModel

if TYPE_CHECKING:
    from isaaclab.assets import Articulation, RigidObject
    from isaaclab.envs import ManagerBasedRLEnv

    from .actions import IncrementalJointPositionAction
    from .paint_cfg import PaintCommandCfg
    from .paint_library import LibraryReset


class PaintCommand(BrushReader, CommandTerm):
    """Window center of each environment in the base frame, with its target, its canvas and the paint model.

    The metrics are those of the painting at the end of the episode: ``fidelity``, ``lack``, ``excess``, ``overlap``,
    ``success``, the brush ``load`` left and the ``duration``, the last control step at which paint was laid.
    """

    cfg: PaintCommandCfg

    def __init__(self, cfg: PaintCommandCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self.robot: Articulation = env.scene[cfg.robot_name]
        self.brush: RigidObject = env.scene[cfg.brush_name]
        self.sheet: RigidObject = env.scene[cfg.sheet_name]
        self.jar: RigidObject = env.scene[cfg.jar_name]
        self.palette: RigidObject = env.scene[cfg.palette_name]
        self.hand_id = self.robot.find_bodies(cfg.hand_body)[0][0]
        self.arm_ids = self.robot.find_joints(cfg.arm_joints, preserve_order=True)[0]
        # arm joints then moving jaw
        self.joint_ids = self.arm_ids + self.robot.find_joints(cfg.gripper_joint)[0]

        limits = self.robot.data.soft_joint_pos_limits.torch[0, self.arm_ids].clone()
        self.model = PaintModel(cfg.model, limits, lambda: self.state, self._recorded)
        # width of the privileged vector the context ends with
        self.params_dim = Layout.of(merged(env.cfg.dr)).dim if cfg.model.domain_params else 0
        size = cfg.model.canvas.size
        blank = torch.zeros(self.num_envs, size, size, device=self.device)
        zeros = torch.zeros(self.num_envs, device=self.device)
        # paint state of every environment, as of the last control step
        self.state: TensorDict = self.model.begin(
            torch.zeros(self.num_envs, RIGID_DIM, device=self.device),
            torch.zeros(self.num_envs, CONTEXT_DIM + self.params_dim, device=self.device),
            torch.zeros(self.num_envs, 3, device=self.device),
            blank,
            blank.clone(),
            zeros + 1.0,
            zeros,
            torch.tensor((cfg.radius_max, cfg.load_area), device=self.device).expand(self.num_envs, 2),
        )
        # reward terms of the last control step and whether the brush was lost at it
        self.terms: dict[str, torch.Tensor] = {name: zeros.clone() for name in REWARD_TERMS}
        self.terms["lost"] = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        # control step the paint state was last advanced at
        self._stamp = -1
        # observation groups of the current state, worked out on demand
        self._groups: dict[str, torch.Tensor] | None = None

        for name in ("fidelity", "lack", "excess", "overlap", "success", "load", "duration"):
            self.metrics[name] = torch.zeros(self.num_envs, device=self.device)

    def __str__(self) -> str:
        return "PaintCommand"

    """
    Properties.
    """

    @property
    def command(self) -> torch.Tensor:
        """Window center on the sheet surface in the base frame, shape (num_envs, 3)."""
        return self.state["window"]

    """
    Reading of the simulation.
    """

    def rigid(self) -> torch.Tensor:
        """Mechanical state of every environment in the base frame, shape (N, 29)."""
        robot, brush = self.robot.data, self.brush.data
        points = self.brush_points_w()
        lever = points - brush.root_link_pos_w.torch[:, None, :]
        spin = brush.root_link_ang_vel_w.torch[:, None, :].expand_as(lever)
        velocity = brush.root_link_lin_vel_w.torch[:, None, :] + torch.cross(spin, lever, dim=-1)
        dr = randomizer(self._env)
        return torch.cat(
            (
                dr.joint_pos(self.joint_ids),
                dr.joint_vel(self.joint_ids),
                self._arm_term().target,
                self.to_base(points).flatten(1),
                velocity.flatten(1),
            ),
            dim=-1,
        )

    def context(self, window: torch.Tensor) -> torch.Tensor:
        """Per-episode quantities the dynamics depends on, shape (N, 8 + P): brush mass, friction of the jaws, of the
        tuft, ferrule and handle (their collision shape order), sheet center and height of its surface in the base frame,
        then the privileged vector of the domain randomization when the model has it."""
        mass = self.brush.data.body_mass.torch.view(self.num_envs, -1)[:, :1]
        jaws = self._friction(self.robot, self.cfg.jaw_bodies).mean(dim=1, keepdim=True)
        sheet = self.to_base(self.sheet.data.root_link_pos_w.torch)[:, :2]
        parts = [mass, jaws, self._friction(self.brush), sheet, window[:, 2:]]
        if self.params_dim:
            parts.append(randomizer(self._env).params())
        return torch.cat(parts, dim=-1)

    def sheet_window(self) -> torch.Tensor:
        """Window centered on the sheet of every environment, shape (N, 3)."""
        center = self.to_base(self.sheet.data.root_link_pos_w.torch).clone()
        center[:, 2] += self.cfg.sheet_size[2] / 2
        return center

    """
    Paint state.
    """

    def set_episode(
        self,
        env_ids: torch.Tensor,
        window: torch.Tensor,
        target: torch.Tensor,
        canvas: torch.Tensor,
        load: torch.Tensor,
        outside: torch.Tensor,
        rigid: torch.Tensor | None = None,
    ):
        """Start an episode in some environments: window, target, paint already laid and brush load.

        Args:
            env_ids: Environments, shape (M,).
            window: Window center on the sheet surface in the base frame, shape (M, 3) [m].
            target: Coverage to reach, shape (M, size, size).
            canvas: Coverage already laid, shape (M, size, size).
            load: Brush load, shape (M,).
            outside: Paint already laid outside the window, shape (M,) [pixel].
            rigid: Mechanical state, shape (M, 29); read from the simulation when ``None``.
        """
        cfg = self.cfg
        if rigid is None:
            rigid = self.rigid()[env_ids]
        full_window = self.state["window"].clone()
        full_window[env_ids] = window
        # laid radius and load area of the episode
        scale = torch.empty(len(env_ids), 2, device=self.device).uniform_(*cfg.brush_scale)
        brush = scale * torch.tensor((cfg.radius_max, cfg.load_area), device=self.device)
        self.state[env_ids] = self.model.begin(
            rigid, self.context(full_window)[env_ids], window, target, canvas, load, outside, brush
        )
        self.metrics["duration"][env_ids] = 0.0
        self._groups = None

    def transition(self) -> dict[str, torch.Tensor]:
        """Reward terms of the current control step, the paint state being advanced on its first call of the step."""
        if self._stamp != self._env.common_step_counter:
            self._stamp = self._env.common_step_counter
            load = self.state["load"]
            self.state, _, _, self.terms = self.model.advance(self.state, self._env.action_manager.action, self.rigid())
            self._groups = None
            for name, value in self.model.metrics(self.state).items():
                if name in self.metrics:
                    self.metrics[name][:] = value
            self.metrics["load"][:] = self.state["load"]
            painting = self.state["load"] < load
            self.metrics["duration"][:] = torch.where(
                painting, self._env.episode_length_buf.float(), self.metrics["duration"]
            )
        return self.terms

    def observation(self) -> dict[str, torch.Tensor]:
        """Observation groups of the current paint state."""
        if self._groups is None:
            self._groups = self.model.observe(self.state)
        return self._groups

    """
    Implementation specific functions.
    """

    def _update_metrics(self):
        pass

    def _resample_command(self, env_ids: Sequence[int] | torch.Tensor):
        env_ids = self._env.scene._ALL_INDICES[env_ids]
        library = self._library()
        if library is None:
            size = self.cfg.model.canvas.size
            blank = torch.zeros(len(env_ids), size, size, device=self.device)
            zeros = torch.zeros(len(env_ids), device=self.device)
            self.set_episode(env_ids, self.sheet_window()[env_ids], blank, blank, zeros + 1.0, zeros)
            return
        start = library.start(env_ids)
        rigid = self._sensed_start(env_ids, start["rigid"])
        # the arm keeps the position target it had at the recorded instant, relative to its joints
        self._arm_term().restore(env_ids, rigid[:, ARM_TARGET])
        self.set_episode(env_ids, start["window"], start["target"], start["canvas"], start["load"], start["outside"], rigid)

    def _sensed_start(self, env_ids: torch.Tensor, rigid: torch.Tensor) -> torch.Tensor:
        """Recorded mechanical state of a restored start with its joints as the sensors of the new episode read them, and
        the arm target at its recorded gap to them."""
        dr = randomizer(self._env)
        sensed = rigid.clone()
        sensed[:, JOINT_POS] = dr.joint_pos(self.joint_ids)[env_ids]
        sensed[:, JOINT_VEL] = dr.joint_vel(self.joint_ids)[env_ids]
        arm = slice(JOINT_POS.start, JOINT_POS.start + ARM_TARGET.stop - ARM_TARGET.start)
        sensed[:, ARM_TARGET] = sensed[:, arm] + rigid[:, ARM_TARGET] - rigid[:, arm]
        return sensed

    def _update_command(self):
        # advances the paint state when no reward or termination term asked for it during the step
        if self._env.common_step_counter > 0:
            self.transition()

    def _set_debug_vis_impl(self, debug_vis: bool):
        if debug_vis:
            if not hasattr(self, "paint_visualizer"):
                self.paint_visualizer = VisualizationMarkers(self.cfg.visualizer_cfg)
                canvas = self.cfg.model.canvas
                centers = pixel_centers(canvas, self.device)
                grid = torch.stack(torch.meshgrid(centers, centers, indexing="ij"), dim=-1).reshape(-1, 2)
                # pixel centers of the window on the sheet surface, window frame
                self._pixels = torch.cat((grid, torch.zeros(len(grid), 1, device=self.device)), dim=-1)
                # pixels of the window border
                self._border = (grid.abs() > canvas.extent / 2 - canvas.pixel).any(dim=-1)
            self.paint_visualizer.set_visibility(True)
        elif hasattr(self, "paint_visualizer"):
            self.paint_visualizer.set_visibility(False)

    def _debug_vis_callback(self, event):
        if not self.robot.is_initialized:
            return
        level = self.cfg.visualizer_threshold
        painted = self.state["canvas"].flatten(1) > level
        wanted = self.state["target"].flatten(1) > level
        # marker of each pixel: 0 target, 1 paint, 2 border
        index = torch.where(painted, 1, torch.where(wanted, 0, 2))
        shown = painted | wanted | self._border[None]
        local = self._pixels[None] + self.state["window"][:, None]
        # paint drawn above the target, the target above the sheet
        local[..., 2] += torch.where(painted, 0.0006, 0.0003)
        positions = self.from_base(local).reshape(-1, 3)
        scales = shown.float()[..., None].expand(-1, -1, 3).reshape(-1, 3)
        self.paint_visualizer.visualize(translations=positions, scales=scales, marker_indices=index.reshape(-1))

    def _recorded(self) -> dict[str, torch.Tensor] | None:
        """Executions of the training paintings of the library, ``None`` when the task has none."""
        library = self._library()
        if library is None:
            return None
        data = library.data
        width = CONTEXT_DIM + self.params_dim
        if data["context"].shape[1] != width:
            raise ValueError(
                f"Paint library context of width {data['context'].shape[1]}, the task's is {width}: record the library "
                "with this task (scripts/record_paint_library.py --task)."
            )
        keep = ~data["holdout"]
        return {name: data[name][keep] for name in RECORDED}

    def _arm_term(self) -> IncrementalJointPositionAction:
        """Action term holding the position target of the arm joints."""
        return self._env.action_manager.get_term(self.cfg.arm_action)

    def _library(self) -> LibraryReset | None:
        """Reset term restoring the starts of the library, ``None`` when the task has none."""
        if self.cfg.library_term not in self._env.event_manager.active_terms.get("reset", []):
            return None
        return self._env.event_manager.get_term_cfg(self.cfg.library_term).func

    def _friction(self, asset: Articulation | RigidObject, bodies: list[str] | None = None) -> torch.Tensor:
        """Friction coefficient of the collision shapes of an asset, or of some of its bodies, shape (N, shapes)."""
        return body_shape_friction(self._env, asset, bodies)[0]


def observation(env: ManagerBasedRLEnv, group: str, command_name: str = "paint") -> torch.Tensor:
    """Observation group of the paint model: ``fovea``, ``periphery``, ``policy``, ``state`` or ``context``."""
    command: PaintCommand = env.command_manager.get_term(command_name)
    return command.observation()[group]


def reward(env: ManagerBasedRLEnv, term: str, command_name: str = "paint") -> torch.Tensor:
    """Reward term of the paint model at the current control step, before its weight, shape (N,)."""
    command: PaintCommand = env.command_manager.get_term(command_name)
    return command.transition()[term]


def brush_lost(env: ManagerBasedRLEnv, command_name: str = "paint") -> torch.Tensor:
    """Gripper commanded open, or brush farther from the standard grasp than the model allows, shape (N,)."""
    command: PaintCommand = env.command_manager.get_term(command_name)
    return command.transition()["lost"]

"""Buffers of the imagination runner: recorded transitions for the dynamics, recorded states to start imagining from.

The dynamics buffer keeps, for each environment, the last ``capacity`` control steps: mechanical state, action,
context, and what an imagined canvas needs (window, brush, load), with an episode number that tells windows of
consecutive steps of one episode apart. The executions the task recorded (its library) are drawn from the same way.
The start buffer keeps the last full task states of each environment, with the target and canvas stored on 8 bits.
"""

from __future__ import annotations

import torch
from tensordict import TensorDict

QUANTIZED = ("target", "canvas")
"""Entries of a task state stored on 8 bits."""


class DynamicsBuffer:
    """Ring of the last ``capacity`` control steps of every environment."""

    FIELDS = {"rigid": None, "action": None, "context": None, "window": 3, "brush": 2, "load": 1}

    def __init__(self, num_envs: int, capacity: int, dims: dict[str, int], device: torch.device | str):
        """
        Args:
            num_envs: Environments.
            capacity: Steps kept per environment.
            dims: Width of ``rigid``, ``action`` and ``context``.
            device: Device of the storage.
        """
        self.num_envs, self.capacity, self.device = num_envs, capacity, device
        widths = {name: dims.get(name, width) for name, width in self.FIELDS.items()}
        self.data = {name: torch.zeros(num_envs, capacity, width, device=device) for name, width in widths.items()}
        self.episode = torch.full((num_envs, capacity), -1, dtype=torch.long, device=device)
        # episode number of each environment, raised at each reset
        self.current = torch.zeros(num_envs, dtype=torch.long, device=device)
        self.written = 0

    def add(self, values: dict[str, torch.Tensor]):
        """Append one control step of every environment, each value of shape (num_envs, width)."""
        slot = self.written % self.capacity
        for name, value in values.items():
            self.data[name][:, slot] = value.reshape(self.num_envs, -1)
        self.episode[:, slot] = self.current
        self.written += 1

    def end_episodes(self, done: torch.Tensor):
        """Mark the environments whose episode just ended; their next step starts a new episode."""
        self.current += done.long()

    @property
    def size(self) -> int:
        return min(self.written, self.capacity)

    def sample(self, count: int, length: int) -> dict[str, torch.Tensor] | None:
        """Up to ``count`` windows of ``length + 1`` consecutive steps of one episode, each value of shape
        (M, length + 1, width), or ``None`` when the buffer holds none yet."""
        if self.size < length + 1:
            return None
        oldest = self.written - self.size
        draws = 2 * count
        envs = torch.randint(0, self.num_envs, (draws,), device=self.device)
        first = oldest + torch.randint(0, self.size - length, (draws,), device=self.device)
        steps = (first[:, None] + torch.arange(length + 1, device=self.device)) % self.capacity
        episode = self.episode[envs[:, None], steps]
        valid = (episode == episode[:, :1]).all(dim=1) & (episode[:, 0] >= 0)
        envs, steps = envs[valid][:count], steps[valid][:count]
        if envs.numel() == 0:
            return None
        return {name: value[envs[:, None], steps] for name, value in self.data.items()}


class RecordedWindows:
    """Executions recorded by the task, each one episode without reset, drawn from as windows of consecutive steps."""

    def __init__(self, recorded: dict[str, torch.Tensor], device: torch.device | str):
        """
        Args:
            recorded: ``rigid`` (N, T + 1, ·), ``action`` (N, T, ·), ``context`` (N, ·), ``window`` (N, 3),
                ``brush`` (N, 2), ``load`` (N, T + 1).
            device: Device of the storage.
        """
        self.data = {name: value.to(device).float() for name, value in recorded.items()}
        self.device = device
        self.count, self.steps = self.data["action"].shape[:2]

    def sample(self, count: int, length: int) -> dict[str, torch.Tensor]:
        """``count`` windows of ``length + 1`` steps, each value of shape (count, length + 1, width), the action of
        the last step repeated."""
        rows = torch.randint(0, self.count, (count,), device=self.device)
        first = torch.randint(0, self.steps - length + 1, (count,), device=self.device)
        steps = first[:, None] + torch.arange(length + 1, device=self.device)
        data = self.data
        action = data["action"][rows[:, None], steps.clamp(max=self.steps - 1)]
        return {
            "rigid": data["rigid"][rows[:, None], steps],
            "action": action,
            "context": data["context"][rows, None].expand(-1, length + 1, -1),
            "window": data["window"][rows, None].expand(-1, length + 1, -1),
            "brush": data["brush"][rows, None].expand(-1, length + 1, -1),
            "load": data["load"][rows[:, None], steps][..., None],
        }


class StartBuffer:
    """Ring of the last ``capacity`` task states of every environment."""

    def __init__(self, num_envs: int, capacity: int):
        self.num_envs, self.capacity = num_envs, capacity
        self.data: TensorDict | None = None
        self.written = 0

    def add(self, state: TensorDict):
        """Append the current state of every environment."""
        stored = state.clone()
        for name in QUANTIZED:
            stored[name] = (state[name].clamp(0.0, 1.0) * 255.0).round().to(torch.uint8)
        if self.data is None:
            self.data = stored.unsqueeze(1).expand(self.num_envs, self.capacity).clone()
        self.data[:, self.written % self.capacity] = stored
        self.written += 1

    @property
    def size(self) -> int:
        return min(self.written, self.capacity)

    def sample(self, count: int) -> TensorDict:
        """``count`` stored states drawn uniformly, the 8-bit entries brought back to [0, 1]."""
        device = self.data.device
        envs = torch.randint(0, self.num_envs, (count,), device=device)
        slots = torch.randint(0, self.size, (count,), device=device)
        state = self.data[envs, slots].clone()
        for name in QUANTIZED:
            state[name] = state[name].float() / 255.0
        return state

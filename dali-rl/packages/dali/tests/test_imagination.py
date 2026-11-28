"""Checks, without the simulator, the imagination runner on a toy task: dynamics fit, imagined objective and critic
targets, buffers, and a few training iterations with checkpoint and inference policy."""

import math
from types import SimpleNamespace

import torch
from tensordict import TensorDict

from dali.imagination import imagine, lambda_returns
from dali.imagination_runner import ImaginationRunner
from dali.networks import ObservationNet
from dali.paint_cfg import PaintRunnerCfg
from dali.replay import DynamicsBuffer, RecordedWindows, StartBuffer
from dali.world_model import WorldModel
from isaaclab.utils import to_dict

RIGID, CONTEXT, ACTION, SIZE = 29, 8, 6, 8
TIP = slice(20, 23)


class ToyModel:
    """Task model of a tip moved by the first three actions; reward for nearing the window center."""

    def __init__(self, num: int):
        self.cfg = SimpleNamespace(canvas=SimpleNamespace(size=SIZE))
        self.num = num
        self.current = None

    def begin(self, rigid, context, window, target, canvas, load, outside, brush):
        num = rigid.shape[0]
        return TensorDict(
            {
                "rigid": rigid, "context": context, "window": window, "target": target, "canvas": canvas,
                "load": load, "outside": outside, "brush": brush,
                "history": rigid[:, None, :6].repeat(1, 3, 1), "action": torch.zeros(num, ACTION),
            },
            batch_size=[num],
        )

    def read(self):
        return self.current.clone()

    def recorded(self, count: int = 12, steps: int = 20):
        state = toy_state(self, count)
        rigid, actions = [state["rigid"]], 2 * torch.rand(count, steps, ACTION) - 1
        for step in range(steps):
            rigid.append(self.dynamics(rigid[-1], actions[:, step]))
        return {
            "rigid": torch.stack(rigid, dim=1), "action": actions, "context": state["context"],
            "window": state["window"], "brush": state["brush"], "load": torch.ones(count, steps + 1),
        }

    def observe(self, state):
        images = torch.stack((state["target"], state["canvas"]), dim=1)
        return {
            "fovea": images,
            "periphery": torch.nn.functional.avg_pool2d(images, 2),
            "policy": torch.cat((state["rigid"][:, TIP] - state["window"], state["history"].flatten(1)), dim=1),
            "state": state["rigid"],
            "context": state["context"],
        }

    def project(self, rigid, action, rigid_next):
        return rigid_next

    def dynamics(self, rigid, action):
        moved = rigid.clone()
        moved[:, TIP] = rigid[:, TIP] + 0.02 * action[:, :3]
        return moved

    def advance(self, state, action, rigid_next):
        before = (state["rigid"][:, TIP] - state["window"]).square().sum(dim=1)
        after = (rigid_next[:, TIP] - state["window"]).square().sum(dim=1)
        reward = 10.0 * (before - after)
        end = torch.sigmoid(action[:, 5] / 0.1) * 0.0
        nxt = state.clone()
        nxt["rigid"], nxt["action"] = rigid_next, action
        nxt["history"] = torch.cat((state["history"][:, 1:], rigid_next[:, None, :6]), dim=1)
        return nxt, reward, end, {"lost": end > 0.5}


def toy_state(model, num):
    rigid = torch.zeros(num, RIGID)
    rigid[:, TIP] = 0.1 * torch.randn(num, 3)
    blank = torch.zeros(num, SIZE, SIZE)
    return model.begin(
        rigid, torch.rand(num, CONTEXT), torch.zeros(num, 3), torch.rand(num, SIZE, SIZE), blank,
        torch.ones(num), torch.zeros(num), torch.ones(num, 2),
    )


class ToyEnv:
    """Vectorized environment around the toy model, with the interface the runner reads."""

    def __init__(self, num: int, length: int = 20):
        self.num_envs, self.num_actions, self.max_episode_length = num, ACTION, length
        self.episode_length_buf = torch.zeros(num, dtype=torch.long)
        self.model = ToyModel(num)
        self.model.current = toy_state(self.model, num)
        term = SimpleNamespace(model=self.model)
        self.unwrapped = SimpleNamespace(command_manager=SimpleNamespace(get_term=lambda name: term))

    def step(self, action):
        state = self.model.current
        state, reward, _, _ = self.model.advance(state, action, self.model.dynamics(state["rigid"], action))
        self.episode_length_buf += 1
        done = self.episode_length_buf >= self.max_episode_length
        if done.any():
            state[done] = toy_state(self.model, int(done.sum()))
            self.episode_length_buf[done] = 0
        self.model.current = state
        return None, reward, done.long(), {"log": {"Metrics/paint/fidelity": torch.tensor(0.5)}}


def test_lambda_returns_limits():
    values = torch.tensor([[1.0], [2.0], [3.0]])
    rewards = torch.tensor([[0.5], [0.25]])
    ends = torch.tensor([[0.0], [0.0]])
    gamma = 0.9
    td = lambda_returns(values, rewards, ends, gamma, lam=0.0)
    assert torch.allclose(td[:, 0], torch.tensor([0.5 + gamma * 2.0, 0.25 + gamma * 3.0]))
    mc = lambda_returns(values, rewards, ends, gamma, lam=1.0)
    assert torch.allclose(mc[0, 0], torch.tensor(0.5 + gamma * 0.25 + gamma**2 * 3.0))
    ended = lambda_returns(values, rewards, torch.tensor([[1.0], [0.0]]), gamma, lam=0.5)
    assert torch.allclose(ended[0, 0], torch.tensor(0.5))


def test_world_model_learns_toy_dynamics():
    torch.manual_seed(0)
    model = ToyModel(256)
    world = WorldModel(RIGID, ACTION, CONTEXT, [64, 64])
    optimizer = torch.optim.Adam(world.parameters(), lr=3e-3)
    losses = []
    for _ in range(300):
        rigid = [toy_state(model, 256)["rigid"]]
        actions = 2 * torch.rand(256, 4, ACTION) - 1
        for step in range(4):
            rigid.append(model.dynamics(rigid[-1], actions[:, step]))
        rigid = torch.stack(rigid, dim=1)
        context = torch.rand(256, CONTEXT)
        world.update_normalization(rigid[:, :-1].flatten(0, 1), context, rigid[:, 1:].flatten(0, 1))
        loss, _ = world.loss(rigid, actions, context, model.project)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    assert sum(losses[-20:]) / 20 < 0.1 * sum(losses[5:25]) / 20


def test_imagined_objective_trains_the_actor():
    torch.manual_seed(1)
    model = ToyModel(128)

    class Exact(WorldModel):
        def forward(self, rigid, action, context):
            return model.dynamics(rigid, action)

    world = Exact(RIGID, ACTION, CONTEXT, [8])
    shapes = {name: tuple(value.shape[1:]) for name, value in model.observe(toy_state(model, 2)).items()}
    encoders = {"fovea": {"channels": [4], "kernels": [3], "strides": [2]},
                "periphery": {"channels": [4], "kernels": [3], "strides": [2]}}
    actor = ObservationNet({k: shapes[k] for k in ("fovea", "periphery", "policy")}, encoders, [64], ACTION, squash=True)
    critic = ObservationNet(shapes, encoders, [64], 1)
    critic.requires_grad_(False)
    optimizer = torch.optim.Adam(actor.parameters(), lr=1e-3)

    def act(obs):
        return actor({k: obs[k] for k in ("fovea", "periphery", "policy")})

    scores = []
    for _ in range(150):
        objective, rollout = imagine(model, world, act, critic, toy_state(model, 128), 8, 0.99)
        optimizer.zero_grad()
        (-objective).backward()
        optimizer.step()
        scores.append(objective.item())
    assert rollout.rewards.shape == (8, 128) and rollout.survival.shape == (9, 128)
    assert len(rollout.observations) == 9
    assert sum(scores[-10:]) / 10 > sum(scores[:10]) / 10 + 0.05


def test_dynamics_windows_stay_in_one_episode():
    buffer = DynamicsBuffer(2, 10, {"rigid": 1, "action": 1, "context": 1}, "cpu")
    for step in range(15):
        rigid = torch.tensor([[float(step)], [100.0 + step]])
        buffer.add({"rigid": rigid, "action": torch.zeros(2, 1), "context": torch.zeros(2, 1),
                    "window": torch.zeros(2, 3), "brush": torch.zeros(2, 2), "load": torch.zeros(2, 1)})
        buffer.end_episodes(torch.tensor([step == 8, False]))
    windows = buffer.sample(400, 3)
    rigid = windows["rigid"][..., 0]
    # consecutive steps of the last ten, the episode end of the first environment never crossed
    assert (rigid[:, 1:] - rigid[:, :-1] == 1).all()
    assert ((rigid % 100) >= 5).all() and ((rigid % 100) <= 14).all()
    assert not ((rigid[:, :-1] == 8) & (rigid[:, 1:] == 9)).any()
    assert (rigid[:, 0] >= 100).any() and (rigid[:, 0] < 100).any()
    assert buffer.sample(10, 10) is None


def test_recorded_windows_follow_their_execution():
    model = ToyModel(4)
    recorded = model.recorded()
    windows = RecordedWindows(recorded, "cpu").sample(64, 5)
    assert windows["rigid"].shape == (64, 6, RIGID) and windows["action"].shape == (64, 6, ACTION)
    assert windows["context"].shape == (64, 6, CONTEXT) and windows["load"].shape == (64, 6, 1)
    # each step of a window follows from the previous one under the recorded action
    predicted = model.dynamics(windows["rigid"][:, 0], windows["action"][:, 0])
    assert torch.allclose(predicted, windows["rigid"][:, 1])


def test_start_buffer_round_trip():
    model = ToyModel(4)
    buffer = StartBuffer(4, 3)
    for _ in range(5):
        buffer.add(toy_state(model, 4))
    state = buffer.sample(16)
    assert state.batch_size[0] == 16 and state["canvas"].dtype == torch.float32
    assert state["target"].min() >= 0.0 and state["target"].max() <= 1.0


def test_runner_iterations_checkpoint_and_policy(tmp_path):
    torch.manual_seed(2)
    cfg = PaintRunnerCfg()
    cfg.device = "cpu"
    cfg.log_interval = 2
    cfg.model_eval_interval = 2
    cfg.save_interval = 1000
    for network in (cfg.actor_network, cfg.critic_network):
        network.encoders = {"fovea": {"channels": [4], "kernels": [3], "strides": [2]},
                            "periphery": {"channels": [4], "kernels": [3], "strides": [2]}}
        network.hidden_dims = [32]
    cfg.world_model.hidden_dims = [32]
    cfg.world_model.batch_size = 64
    cfg.world_model.warmup_updates = 5
    alg = cfg.algorithm
    alg.num_rollouts, alg.horizon, alg.warmup_steps = 16, 4, 20
    alg.dynamics_capacity, alg.start_capacity = 50, 4
    env = ToyEnv(8)
    runner = ImaginationRunner(env, to_dict(cfg), log_dir=str(tmp_path), device="cpu")
    assert runner.recorded is not None and runner.recorded.count == 12
    mixed = runner._sample_windows(40, 4)
    assert mixed["rigid"].shape == (40, 5, RIGID)
    runner.learn(6, init_at_random_ep_len=True)
    assert runner.current_learning_iteration == 6
    assert (tmp_path / "model_6.pt").is_file()
    policy = runner.get_inference_policy()
    obs = env.model.observe(env.model.read())
    action = policy(obs)
    assert action.shape == (8, ACTION) and (action[:, 5] < -0.9).all()
    other = ImaginationRunner(env, to_dict(cfg), device="cpu")
    other.load(str(tmp_path / "model_6.pt"))
    assert other.current_learning_iteration == 6
    assert torch.allclose(other.get_inference_policy()(obs), action)
    assert math.isfinite(runner.world.net[0].weight.sum().item())

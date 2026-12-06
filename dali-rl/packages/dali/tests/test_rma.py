"""Checks, without the simulator, RMA: the source of z and its checkpoint, the neutral start of the actors that read
z, the export of policy A's actor, and phase 2 on a toy environment whose history reveals the privileged vector."""

import pytest
import torch
from tensordict import TensorDict

from dali.networks import ObservationNet
from dali.rma import AdaptationModule, AdaptationRunner, Extrinsics, RmaMLPModel, extrinsics_of
from dali.rma_cfg import ADAPT, RMA

PARAMS, FRAME, POLICY, ACTIONS = 5, 4, 3, 2
STEPS = RMA["steps"]


def toy_obs(num: int, params: torch.Tensor | None = None) -> TensorDict:
    """Observation groups whose history is a fixed linear image of the privileged vector, plus noise."""
    params = torch.rand(num, PARAMS) * 2 - 1 if params is None else params
    mixing = torch.linspace(-1.0, 1.0, PARAMS * FRAME).reshape(PARAMS, FRAME)
    frames = (params @ mixing)[:, None, :] + 0.01 * torch.randn(num, STEPS, FRAME)
    return TensorDict(
        {"policy": torch.randn(num, POLICY), "rma_params": params, "rma_history": frames.flatten(1)}, batch_size=[num]
    )


def extrinsics() -> Extrinsics:
    return Extrinsics.from_shapes({"rma_params": (PARAMS,), "rma_history": (STEPS * FRAME,)}, **RMA)


def test_source_switches_and_travels_with_the_checkpoint():
    ext = extrinsics()
    obs = toy_obs(4)
    assert ext.source == "params" and torch.allclose(ext(obs), ext.mu(obs["rma_params"]))
    ext.set_source("history")
    assert torch.allclose(ext(obs), ext.phi(obs["rma_history"]))
    other = extrinsics()
    other.load_state_dict(ext.state_dict())
    assert other.source == "history"
    with pytest.raises(ValueError):
        ext.set_source("nominal")


def test_history_must_fill_the_convolutions():
    with pytest.raises(ValueError):
        AdaptationModule(8, FRAME, 4, 8, [[6, 2], [4, 1], [4, 1]])
    with pytest.raises(ValueError):
        Extrinsics.from_shapes({"rma_params": (PARAMS,), "rma_history": (STEPS * FRAME + 1,)}, **RMA)


def rma_model(num: int = 4) -> tuple[RmaMLPModel, TensorDict]:
    obs = toy_obs(num)
    model = RmaMLPModel(
        obs,
        {"actor": ["policy"]},
        "actor",
        ACTIONS,
        hidden_dims=[16],
        obs_normalization=True,
        distribution_cfg={"class_name": "GaussianDistribution", "init_std": 1.0},
        rma=RMA,
    )
    return model, obs


def test_rma_actor_starts_as_if_it_read_no_z():
    model, obs = rma_model()
    moved = obs.clone()
    moved["rma_params"] = -moved["rma_params"]
    assert torch.allclose(model(obs), model(moved))
    with torch.no_grad():
        model.mlp[0].weight.add_(0.1)
    assert not torch.allclose(model(obs), model(moved))


def test_rma_actor_exports_on_the_source_of_its_checkpoint():
    model, obs = rma_model()
    with torch.no_grad():
        model.mlp[0].weight.add_(0.1)
    model.eval()
    for source, group, width in (("params", "rma_params", PARAMS), ("history", "rma_history", STEPS * FRAME)):
        model.extrinsics.set_source(source)
        scripted = torch.jit.script(model.as_jit())
        assert torch.allclose(scripted(obs["policy"], obs[group]), model(obs), atol=1e-6)
        onnx = model.as_onnx(verbose=False)
        assert onnx.input_names == ["obs", source]
        assert [x.shape for x in onnx.get_dummy_inputs()] == [(1, POLICY), (1, width)]


def test_observation_net_routes_the_rma_groups_to_the_encoder():
    obs = {**toy_obs(4), "fovea": torch.rand(4, 2, 8, 8)}
    shapes = {name: tuple(value.shape[1:]) for name, value in obs.items()}
    encoders = {"fovea": {"channels": [4], "kernels": [3], "strides": [2]}}
    net = ObservationNet(shapes, encoders, [16], ACTIONS, squash=True, rma=RMA)
    assert set(net.groups) == set(shapes) and net.vector_groups == ["policy"]
    moved = dict(obs, rma_params=-obs["rma_params"])
    assert torch.allclose(net(obs), net(moved))
    # the task model's states hold no history: phase 1 reads the privileged vector alone
    assert net({name: value for name, value in obs.items() if name != "rma_history"}).shape == (4, ACTIONS)
    assert extrinsics_of(net) is net.extrinsics


class ToyEnv:
    """Vectorized environment of :func:`toy_obs`, its privileged vector drawn again at every episode end."""

    def __init__(self, num: int, length: int = 10):
        self.num_envs, self.num_actions, self.device, self.length = num, ACTIONS, "cpu", length
        self.steps = torch.zeros(num, dtype=torch.long)
        self.obs = toy_obs(num)

    def get_observations(self) -> TensorDict:
        return self.obs

    def step(self, actions):
        assert actions.shape == (self.num_envs, ACTIONS)
        self.steps += 1
        done = self.steps >= self.length
        params = self.obs["rma_params"].clone()
        params[done] = torch.rand(int(done.sum()), PARAMS) * 2 - 1
        self.steps[done] = 0
        self.obs = toy_obs(self.num_envs, params)
        return self.obs, torch.ones(self.num_envs), done.long(), {"log": {"Metrics/toy/success": torch.tensor(1.0)}}


class ToyRunner:
    """Policy runner with an actor that reads z, the interface the adaptation runner calls."""

    def __init__(self, env, train_cfg, log_dir=None, device="cpu"):
        self.actor = torch.nn.Sequential()
        self.actor.add_module("extrinsics", extrinsics())
        self.current_learning_iteration = 0

    @property
    def extrinsics(self):
        return extrinsics_of(self.actor)

    def get_inference_policy(self, device=None):
        return lambda obs: self.actor.extrinsics(obs)[:, :ACTIONS]

    def save(self, path, infos=None):
        torch.save({"actor_state_dict": self.actor.state_dict(), "iter": self.current_learning_iteration}, path)

    def load(self, path, load_cfg=None, strict=True, map_location=None):
        loaded = torch.load(path, map_location=map_location)
        self.actor.load_state_dict(loaded["actor_state_dict"], strict=strict)
        self.current_learning_iteration = loaded["iter"]


def test_phase_two_regresses_phi_onto_mu(tmp_path):
    torch.manual_seed(0)
    env = ToyEnv(64)
    cfg = {
        "class_name": "dali.rma:AdaptationRunner",
        "policy_class_name": "test_rma:ToyRunner",
        "adapt": {**ADAPT, "train_every": 8, "learning_rate": 3e-3, "lr_step": 1000},
        "save_interval": 1000,
    }
    first = ToyRunner(env, cfg)
    first.save(str(tmp_path / "phase1.pt"))
    runner = AdaptationRunner(env, cfg, log_dir=str(tmp_path), device="cpu")
    with pytest.raises(RuntimeError):
        runner.learn(1)
    runner.load(str(tmp_path / "phase1.pt"))
    mu = runner.extrinsics.mu.state_dict()
    obs = toy_obs(256)
    target = runner.extrinsics.target(obs["rma_params"])
    before = (runner.extrinsics.phi(obs["rma_history"]) - target).square().mean().item()
    runner.learn(60)
    after = (runner.extrinsics.phi(obs["rma_history"]) - target).square().mean().item()
    assert after < 0.2 * before
    # mu is untouched, the actor acts on phi, the checkpoint keeps that source
    assert all(torch.equal(mu[key], value) for key, value in runner.extrinsics.mu.state_dict().items())
    assert runner.extrinsics.source == "history"
    reloaded = ToyRunner(env, cfg)
    reloaded.load(str(tmp_path / "model_60.pt"))
    assert reloaded.extrinsics.source == "history" and reloaded.current_learning_iteration == 60

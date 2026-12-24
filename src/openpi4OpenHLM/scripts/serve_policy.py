import dataclasses
import enum
import logging
import socket

import tyro

from openpi.policies import policy as _policy
from openpi.policies import policy_config as _policy_config
from openpi.serving import websocket_policy_server
from openpi.training import config as _config


class EnvMode(enum.Enum):
    """Supported environments."""

    ALOHA = "aloha"
    ALOHA_SIM = "aloha_sim"
    DROID = "droid"
    LIBERO = "libero"
    TWIST2G1 = "twist2_g1"
    SONICG1 = "sonic_g1"


@dataclasses.dataclass
class Checkpoint:
    """Load a policy from a trained checkpoint."""

    # Training config name (e.g., "pi0_aloha_sim").
    config: str
    # Checkpoint directory (e.g., "checkpoints/pi0_aloha_sim/exp/10000").
    dir: str


@dataclasses.dataclass
class Default:
    """Use the default policy for the given environment."""


@dataclasses.dataclass
class Args:
    """Arguments for the serve_policy script."""

    # Environment to serve the policy for. This is only used when serving default policies.
    env: EnvMode = EnvMode.ALOHA_SIM

    # If provided, will be used in case the "prompt" key is not present in the data, or if the model doesn't have a default
    # prompt.
    default_prompt: str | None = None

    # Port to serve the policy on.
    port: int = 8000
    # Record the policy's behavior for debugging.
    record: bool = False

    # Specifies how to load the policy. If not provided, the default policy for the environment will be used.
    policy: Checkpoint | Default = dataclasses.field(default_factory=Default)

    # Number of sampling steps for action generation.
    num_steps: int = 10

    # debug mode
    debug: bool = False


# Default checkpoints that should be used for each environment.
DEFAULT_CHECKPOINT: dict[EnvMode, Checkpoint] = {
    EnvMode.ALOHA: Checkpoint(
        config="pi05_aloha",
        dir="gs://openpi-assets/checkpoints/pi05_base",
    ),
    EnvMode.ALOHA_SIM: Checkpoint(
        config="pi0_aloha_sim",
        dir="gs://openpi-assets/checkpoints/pi0_aloha_sim",
    ),
    EnvMode.DROID: Checkpoint(
        config="pi05_droid",
        dir="gs://openpi-assets/checkpoints/pi05_droid",
    ),
    EnvMode.LIBERO: Checkpoint(
        config="pi05_libero",
        dir="gs://openpi-assets/checkpoints/pi05_libero",
    ),
    EnvMode.TWIST2G1: Checkpoint(
        config="pi05_g1",
        dir="checkpoints/pi05_g1",
    ),
    EnvMode.SONICG1: Checkpoint(
        config="pi05_g1_pick_sprite_turnback",
        dir="checkpoints/pi05_g1_pick_sprite/g1_pick_sprite_bs64/20000",
    ),
}


def create_default_policy(env: EnvMode, *, default_prompt: str | None = None, num_steps: int = 10) -> _policy.Policy:
    """Create a default policy for the given environment."""
    if checkpoint := DEFAULT_CHECKPOINT.get(env):
        return _policy_config.create_trained_policy(
             _config.get_config(checkpoint.config), checkpoint.dir, default_prompt=default_prompt, sample_kwargs={"num_steps": num_steps}
        )
    raise ValueError(f"Unsupported environment mode: {env}")


def create_policy(args: Args) -> _policy.Policy:
    """Create a policy from the given arguments."""
    match args.policy:
        case Checkpoint():
            return _policy_config.create_trained_policy(
                _config.get_config(args.policy.config), args.policy.dir, default_prompt=args.default_prompt, sample_kwargs={"num_steps": args.num_steps}
            )
        case Default():
            return create_default_policy(args.env, default_prompt=args.default_prompt, num_steps=args.num_steps)



def _warmup_dual_expert_policy(policy: _policy.Policy, num_steps: int = 10) -> None:
    """Pre-warm torch.compile kernels for BOTH standard no-RTC and Inference-Time RTC before listening."""
    import time as _time
    import numpy as _np
    from openpi.models_pytorch import pi0_dual_expert_pytorch as _dual

    model = getattr(policy, "_model", None)
    if not isinstance(model, _dual.PI0DualExpertPytorch):
        return
    try:
        dummy_obs = {
            "observation/head_image_left": _np.zeros((224, 224, 3), dtype=_np.uint8),
            "observation/left_wrist_image": _np.zeros((224, 224, 3), dtype=_np.uint8),
            "observation/right_wrist_image": _np.zeros((224, 224, 3), dtype=_np.uint8),
            "observation/state": _np.zeros((model.body_dim + model.hand_dim,), dtype=_np.float32),
            "prompt": "Pick up the bottle on the table and place it on the plate.",
        }
        t0 = _time.monotonic()
        logging.info("Warming up torch.compile (1/2: standard no-RTC path, num_steps=%d)...", num_steps)
        policy.infer(dummy_obs, num_steps=num_steps)
        policy.infer(dummy_obs, num_steps=num_steps)
        t1 = _time.monotonic()
        logging.info("Warmup 1/2 done in %.1fs. Warming up (2/2: Inference-Time RTC autograd path)...", t1 - t0)
        dummy_prefix = _np.zeros((20, model.body_dim + model.hand_dim), dtype=_np.float32)
        for _ in range(2):
            policy.infer(
                dummy_obs,
                num_steps=num_steps,
                action_prefix=dummy_prefix,
                inference_delay=5,
                execution_horizon=15,
                max_guidance_weight=5.0,
            )
        t2 = _time.monotonic()
        logging.info("Warmup 2/2 (RTC) done in %.1fs (total warmup %.1fs). Server ready!", t2 - t1, t2 - t0)
    except Exception as exc:
        logging.warning("Policy warmup skipped/failed (server will still start): %s", exc)


def main(args: Args) -> None:
    if args.debug:
        import debugpy
        debugpy.listen(("127.0.0.1", 5678))
        print("\033[91mDebug server started on 127.0.0.1:5678\033[0m")
        print("\033[91mWaiting for debugger to attach...\033[0m")
        debugpy.wait_for_client()
        print("Debugger attached, continuing execution...")

    logging.info(f"Using num_steps: {args.num_steps} for action generation")
    policy = create_policy(args)
    _warmup_dual_expert_policy(policy, num_steps=args.num_steps)
    policy_metadata = policy.metadata

    # Record the policy's behavior.
    if args.record:
        policy = _policy.PolicyRecorder(policy, "policy_records")

    hostname = socket.gethostname()
    local_ip = socket.gethostbyname(hostname)
    logging.info("Creating server (host: %s, ip: %s)", hostname, local_ip)

    server = websocket_policy_server.WebsocketPolicyServer(
        policy=policy,
        host="0.0.0.0",
        port=args.port,
        metadata=policy_metadata,
    )
    server.serve_forever()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, force=True)
    main(tyro.cli(Args))

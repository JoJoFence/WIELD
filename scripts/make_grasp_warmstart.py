#!/usr/bin/env python3
"""Build a grasp-env warm-start checkpoint from a reach-env checkpoint.

The reach policy has 130-D obs / 29-D actions. The grasp policy has 120-D
obs / 30-D actions. Both share the same hidden layer sizes ([512, 256, 128])
and ELU activations, so we can transfer the trunk weights and surgically
remap the input/output projections.

Slot mapping (reach obs idx -> grasp obs idx):
    0:67    proprio + base_lin/ang_vel + projected_g  -> 0:67   (identity)
    67:91   left_target, right_target, left_ee_*       -> drop
    91:101  right_ee_pos/quat/lin_vel                  -> 67:77
    101:130 last_action (29-D body)                    -> 90:119
    new in grasp at 77:90: object_pos/quat/lin_vel + palm_to_object  (13)
    new in grasp at 119:   grip last_action                            (1)

For action output (idx 0:29 body, 29 grip):
    0:29 -> 0:29 (identity, same BFS joint order)
    29   -> zero-init, with std seeded from --grip_init_std (default 0.8)

For empirical normalizers: same slot map applied to (1, 130)->(1, 120) running
stats. New dims get mean=0, var=std=1; counter and non-new dims keep reach's
trained stats so the warm-started policy sees the same normalized values it
was trained against.

The optimizer state is dropped (shapes differ); pass --no_resume_optimizer to
train.py when resuming this checkpoint.
"""

import argparse
import torch
from pathlib import Path


# Slot maps. Each tuple is (reach_start, reach_end, grasp_start, grasp_end).
# Slots not listed get zero-init in the grasp checkpoint.
OBS_SLOT_MAP = [
    (0, 67, 0, 67),       # joint_pos + joint_vel + base_lin_vel + base_ang_vel + projected_g
    (91, 101, 67, 77),    # right_ee_pos + right_ee_quat + right_ee_lin_vel
    (101, 130, 90, 119),  # last_action (29-D body actions)
]
REACH_OBS_DIM = 130
GRASP_OBS_DIM = 120
REACH_ACT_DIM = 29
GRASP_ACT_DIM = 30


def remap_first_layer_weight(reach_W: torch.Tensor, fan_in_grasp: int) -> torch.Tensor:
    """Linear weight is (out, in). Map columns from reach's input layout to grasp's.
    New input slots are zero-init."""
    out_dim = reach_W.shape[0]
    grasp_W = torch.zeros(out_dim, fan_in_grasp, dtype=reach_W.dtype)
    for r0, r1, g0, g1 in OBS_SLOT_MAP:
        assert (r1 - r0) == (g1 - g0)
        grasp_W[:, g0:g1] = reach_W[:, r0:r1]
    return grasp_W


def remap_normalizer_row(reach_row: torch.Tensor, fan_in_grasp: int, fill: float) -> torch.Tensor:
    """Normalizer buffers are (1, in). Map columns; new slots filled with `fill`."""
    grasp_row = torch.full((1, fan_in_grasp), fill, dtype=reach_row.dtype)
    for r0, r1, g0, g1 in OBS_SLOT_MAP:
        grasp_row[:, g0:g1] = reach_row[:, r0:r1]
    return grasp_row


def remap_action_head_weight(reach_W: torch.Tensor, grasp_act_dim: int) -> torch.Tensor:
    """Output Linear weight is (out, in). Copy reach action rows; pad with zeros for new dims."""
    in_dim = reach_W.shape[1]
    grasp_W = torch.zeros(grasp_act_dim, in_dim, dtype=reach_W.dtype)
    grasp_W[:reach_W.shape[0], :] = reach_W
    return grasp_W


def remap_action_head_bias(reach_b: torch.Tensor, grasp_act_dim: int) -> torch.Tensor:
    grasp_b = torch.zeros(grasp_act_dim, dtype=reach_b.dtype)
    grasp_b[:reach_b.shape[0]] = reach_b
    return grasp_b


def remap_std(reach_std: torch.Tensor, grasp_act_dim: int, grip_init_std: float) -> torch.Tensor:
    grasp_std = torch.full((grasp_act_dim,), grip_init_std, dtype=reach_std.dtype)
    grasp_std[:reach_std.shape[0]] = reach_std
    return grasp_std


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reach_ckpt", required=True, type=str)
    parser.add_argument("--out", required=True, type=str)
    parser.add_argument("--grip_init_std", default=0.8, type=float,
                        help="Init std for the grip output (drives initial grip exploration).")
    args = parser.parse_args()

    src = Path(args.reach_ckpt)
    dst = Path(args.out)
    dst.parent.mkdir(parents=True, exist_ok=True)

    print(f"[warmstart] loading reach checkpoint: {src}", flush=True)
    ckpt = torch.load(src, map_location='cpu', weights_only=False)
    msd = ckpt['model_state_dict']

    # --- Sanity checks on the reach architecture ---
    assert msd['actor.0.weight'].shape == (512, REACH_OBS_DIM), msd['actor.0.weight'].shape
    assert msd['actor.6.weight'].shape == (REACH_ACT_DIM, 128), msd['actor.6.weight'].shape
    assert msd['critic.0.weight'].shape == (512, REACH_OBS_DIM), msd['critic.0.weight'].shape
    assert msd['critic.6.weight'].shape == (1, 128), msd['critic.6.weight'].shape
    assert msd['std'].shape == (REACH_ACT_DIM,), msd['std'].shape

    new_msd = {}

    # Actor input layer
    new_msd['actor.0.weight'] = remap_first_layer_weight(msd['actor.0.weight'], GRASP_OBS_DIM)
    new_msd['actor.0.bias'] = msd['actor.0.bias'].clone()
    # Actor trunk (unchanged)
    for k in ['actor.2.weight', 'actor.2.bias', 'actor.4.weight', 'actor.4.bias']:
        new_msd[k] = msd[k].clone()
    # Actor head
    new_msd['actor.6.weight'] = remap_action_head_weight(msd['actor.6.weight'], GRASP_ACT_DIM)
    new_msd['actor.6.bias'] = remap_action_head_bias(msd['actor.6.bias'], GRASP_ACT_DIM)
    # Std
    new_msd['std'] = remap_std(msd['std'], GRASP_ACT_DIM, args.grip_init_std)

    # Critic (same first layer / trunk treatment, unchanged head since 1-D value)
    new_msd['critic.0.weight'] = remap_first_layer_weight(msd['critic.0.weight'], GRASP_OBS_DIM)
    new_msd['critic.0.bias'] = msd['critic.0.bias'].clone()
    for k in ['critic.2.weight', 'critic.2.bias', 'critic.4.weight', 'critic.4.bias',
              'critic.6.weight', 'critic.6.bias']:
        new_msd[k] = msd[k].clone()

    # Empirical normalizers: same slot map; new dims default mean=0, var=std=1.
    for prefix in ['actor_obs_normalizer', 'critic_obs_normalizer']:
        new_msd[f'{prefix}._mean'] = remap_normalizer_row(msd[f'{prefix}._mean'], GRASP_OBS_DIM, fill=0.0)
        new_msd[f'{prefix}._var'] = remap_normalizer_row(msd[f'{prefix}._var'], GRASP_OBS_DIM, fill=1.0)
        new_msd[f'{prefix}._std'] = remap_normalizer_row(msd[f'{prefix}._std'], GRASP_OBS_DIM, fill=1.0)
        new_msd[f'{prefix}.count'] = msd[f'{prefix}.count'].clone()

    # Final shape check against what the grasp runner will expect.
    expected = {
        'actor.0.weight': (512, GRASP_OBS_DIM), 'actor.0.bias': (512,),
        'actor.2.weight': (256, 512), 'actor.2.bias': (256,),
        'actor.4.weight': (128, 256), 'actor.4.bias': (128,),
        'actor.6.weight': (GRASP_ACT_DIM, 128), 'actor.6.bias': (GRASP_ACT_DIM,),
        'std': (GRASP_ACT_DIM,),
        'critic.0.weight': (512, GRASP_OBS_DIM), 'critic.0.bias': (512,),
        'critic.2.weight': (256, 512), 'critic.2.bias': (256,),
        'critic.4.weight': (128, 256), 'critic.4.bias': (128,),
        'critic.6.weight': (1, 128), 'critic.6.bias': (1,),
        'actor_obs_normalizer._mean': (1, GRASP_OBS_DIM),
        'actor_obs_normalizer._var': (1, GRASP_OBS_DIM),
        'actor_obs_normalizer._std': (1, GRASP_OBS_DIM),
        'critic_obs_normalizer._mean': (1, GRASP_OBS_DIM),
        'critic_obs_normalizer._var': (1, GRASP_OBS_DIM),
        'critic_obs_normalizer._std': (1, GRASP_OBS_DIM),
    }
    for k, want_shape in expected.items():
        have_shape = tuple(new_msd[k].shape)
        assert have_shape == want_shape, f"{k}: have {have_shape}, want {want_shape}"

    # Drop optimizer state (parameter shapes differ). User must pass
    # --no_resume_optimizer to the train script.
    new_ckpt = {
        'model_state_dict': new_msd,
        'iter': 0,
        'infos': None,
    }

    print(f"[warmstart] writing -> {dst}", flush=True)
    torch.save(new_ckpt, dst)

    # Quick summary
    print()
    print("--- WARMSTART SUMMARY ---")
    print(f"  Source iter:                     {ckpt['iter']}")
    print(f"  Obs dim:    {REACH_OBS_DIM} -> {GRASP_OBS_DIM}")
    print(f"  Action dim: {REACH_ACT_DIM} -> {GRASP_ACT_DIM}  (grip head zero-init, std={args.grip_init_std})")
    print(f"  Transferred slots (reach->grasp):")
    for r0, r1, g0, g1 in OBS_SLOT_MAP:
        print(f"    obs[{r0:3d}:{r1:3d}] -> obs[{g0:3d}:{g1:3d}]  ({r1-r0} dims)")
    print(f"  New (zero-init at input layer): obs[67:90] (object/palm-to-object), obs[119] (grip last_action)")
    print(f"  Optimizer state DROPPED. Use train.py --no_resume_optimizer.")


if __name__ == "__main__":
    main()

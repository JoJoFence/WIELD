# G1 Whole-Body Loco-Manipulation RL

Phase 1 of a research project extending the existing G1 upper-body reaching
policy (in `../Amber-G1-Manipulation-RL/`) into a single whole-body policy
that can reach 3D targets across an expanded workspace — including targets
that require squatting, torso rotation, weight shifting, or stepping — while
staying balanced.

## Status

Scaffold only. Robot asset and package structure are in place; env / rewards
/ curriculum / training entry point not yet implemented.

## Install

```bash
# From g1_whole_body_rl/
pip install -e .
```

## Asset

The training asset is the Unitree G1 29-DoF-with-hands USD, mirrored from
NVIDIA's Omniverse Nucleus to `/home/jonas/g1_env/assets/g1/`. The top-level
stage (`g1.usd`) references sublayers in `configuration/`.

## Layout

```
g1_whole_body/
├── assets/robot_cfg.py          # G1_WHOLE_BODY_CFG (29 DoF, unfixed root)
└── tasks/reach_whole_body/      # env, rewards, curriculum (not yet implemented)
scripts/                          # train / eval / replay entry points (not yet implemented)
docs/
└── DESIGN_DECISIONS.md          # running log of choices and why
```

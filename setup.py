from setuptools import find_packages, setup

setup(
    name="g1_whole_body",
    version="0.0.1",
    description="Whole-body loco-manipulation RL for the Unitree G1 (Phase 1: reaching).",
    packages=find_packages(exclude=["scripts", "docs"]),
    python_requires=">=3.10",
)

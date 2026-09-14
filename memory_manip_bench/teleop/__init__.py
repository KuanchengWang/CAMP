"""Teleoperation devices and dataset helpers for collecting Memory-Manip-Bench demos.

* ``dualsense_edge.DualSenseEdge`` — Sony DualSense Edge controller (hidapi)
* ``phantom.PhantomOmni`` / ``phantom_orientation`` — 3D Systems Phantom Omni via ROS 2
  (``teleop_node_utils`` needs ``rclpy``; imported lazily)
* ``teleop_session`` — resumable per-task sessions (``custom_dataset/<env>/raw``, ``session.json``)
* ``dataset_utils`` — compile raw episodes into a robomimic-style ``demo.hdf5``
"""
from memory_manip_bench.teleop.dataset_utils import gather_demonstrations_as_hdf5  # noqa: F401
from memory_manip_bench.teleop.teleop_session import (  # noqa: F401
    compile_session, discard_episode, episode_seed, init_teleop_session, mark_saved, seed_episode,
)

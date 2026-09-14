"""Memory-Manip-Bench environments (robosuite ``ManipulationEnv`` subclasses).

Importing a module registers its env class with ``robosuite.make``.
"""
from memory_manip_bench.envs.uncover_block_vision_hard import UncoverBlockVisionHard
from memory_manip_bench.envs.fruit_swap_vision import FruitSwapVision
from memory_manip_bench.envs.fruit_swap_easy import FruitSwapEasy
from memory_manip_bench.envs.insert_peg_vision import InsertPegVision
from memory_manip_bench.envs.button_lightbulb_vision import ButtonLightbulbVision
from memory_manip_bench.envs.lego_stacking_vision import LegoStackingVision
from memory_manip_bench.envs.find_soda_vision import FindSodaVision
from memory_manip_bench.envs.open_doors_vision import OpenDoorsVision

__all__ = [
    "UncoverBlockVisionHard", "FruitSwapVision", "FruitSwapEasy", "InsertPegVision",
    "ButtonLightbulbVision", "LegoStackingVision", "FindSodaVision", "OpenDoorsVision",
]

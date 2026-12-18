"""Configure human Canapé motion and install the task-specific skills."""

from __future__ import annotations

import os

import yaml

from scripts.run.canape.human_caper_clearance import install as install_caper
from scripts.run.canape.human_cracker_still import install as install_cracker_still
from scripts.run.canape.human_garnish_arrival import install as install_garnish_arrival
from scripts.run.canape.human_ham_alignment import install as install_ham_alignment
from scripts.run.canape.human_ham_release import install as install_ham
from scripts.run.canape.human_olive_alignment import install as install_olive_alignment
from scripts.run.canape.human_shrimp_alignment import install as install_shrimp_alignment
from scripts.run.canape.bowl_placement import (
    install as install_bowl,
)
from scripts.run.canape.cracker_placement import (
    install as install_cracker,
)


def install():
    os.environ["CANAPE_PICKPLACE_PLATE_ANYWHERE_CRACKER"] = "2"
    os.environ["CANAPE_PICKPLACE_RELAX_LOW_ALIGNMENT"] = "5"
    os.environ["CANAPE_CONTINUOUS_SLICE"] = "1"
    os.environ["CANAPE_SLICE_WARM_PATH"] = "1"
    os.environ["CANAPE_HUMAN_GRAVITY_FF"] = "1"
    os.environ["CANAPE_PICKPLACE_LAYER_ANCHOR"] = "8"
    os.environ["CANAPE_PICKPLACE_RELEASE_ASSIST"] = "4"
    from scripts.run.canape import recipe_script

    task_doc = yaml.safe_load((recipe_script.task_dir() / "task.yaml").read_text())
    install_cracker(task_doc)
    install_bowl(task_doc)
    install_caper()
    install_ham()
    install_cracker_still()
    install_ham_alignment()
    install_shrimp_alignment()
    install_olive_alignment()
    install_garnish_arrival()
    from scripts.run.canape.human_tomato_arrival import install as install_tomato_arrival
    install_tomato_arrival()
    from scripts.run.canape.visible_stack.base_pose import install_targets
    install_targets(task_doc)

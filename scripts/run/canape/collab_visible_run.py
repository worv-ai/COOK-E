"""Canape human (Qwen + State Engine) with a YAM model robot, on the V47 human runtime.

The V47 human entry (human_visible_run, one person) is reused unchanged; just before pair_run starts this
switches it to Qwen-all human decisions and the collaboration partner (collab_partner.py). The condition is
given by CANAPE_COLLAB_* variables, set by canape/campaign.py from the experiment YAML and --setting.

CANAPE_COLLAB_PARTNER=person is the Qwen H-H condition (pair-qwen): the V47 two-person entry (the scripted pair
reference's scene) with both persons switched to the collaboration's model person and no robot.
"""

import os
import signal

from scripts.run.canape import human_visible_run

COLLAB_ENV = dict(
    CANAPE_COLLAB="1",
    HUMAN_CHOICE_MODE="all",
    PAIR_IDLE_CAP_S="0",
    PAIR_RECORD_VIDEO="0",
)


def main():
    signal.signal(signal.SIGINT, signal.default_int_handler)
    people = "2" if os.environ.get("CANAPE_COLLAB_PARTNER") == "person" else "1"
    if os.environ.get("CANAPE_PEOPLE", people) != people:
        raise ValueError("Canape collaboration uses one person and the robot, or two persons (pair-qwen)")
    os.environ["CANAPE_PEOPLE"] = people
    os.environ["QWEN_MODEL"] = os.environ.get("CANAPE_COLLAB_HUMAN_MODEL", "qwen/qwen3.5-27b")
    settings = dict(COLLAB_ENV)
    if hold := os.environ.get("CANAPE_COLLAB_SUCCESS_HOLD_S"):
        settings["PAIR_SUCCESS_HOLD_S"] = hold
    human_visible_run.main(settings)


if __name__ == "__main__":
    main()

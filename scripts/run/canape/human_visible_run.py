"""Run the current canape human method through the shared solo/pair executor.

Set CANAPE_PEOPLE=1 or 2. Existing --scene/--out/--seed arguments are passed to
the episode adapter. Parallel episodes must be launched by campaign_run.py.
"""

import os
import runpy

from scripts.run.canape.visible_stack.runtime import human_stack_scope


def main(pair_settings=None):
    os.environ['CANAPE_HUMAN_PROFILE'] = 'visible stack assistance'
    people = int(os.environ.get('CANAPE_PEOPLE', '1'))
    if people not in (1, 2):
        raise ValueError('CANAPE_PEOPLE must be 1 or 2')
    from scripts.run.canape import human_episode

    hold = os.environ.get('CANAPE_SUCCESS_HOLD_S')

    def run_episode(anchor_factory):
        if hold:
            os.environ['PAIR_SUCCESS_HOLD_S'] = hold
        if pair_settings:
            os.environ.update(pair_settings)
        runpy.run_module('scripts.run.two_human.pair_run', run_name='__main__',
                         init_globals={'canape_anchor_factory': anchor_factory})

    with human_stack_scope():
        human_episode.main(people, run_episode)


if __name__ == '__main__':
    main()

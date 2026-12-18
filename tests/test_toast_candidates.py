"""Recipe compatibility precedes the shared toaster's side preference."""
import unittest
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import patch
from cooke.human import human_skills as sk, skill_geometry, skill_phases
from cooke.tasks.sandwich import skills as sandwich_skills


class ToastCandidates(unittest.TestCase):
    def select(self, levels, shared=True, reserved=(), heating=()):
        scene = SimpleNamespace(data=None,
            breads=lambda: list(levels), schedule_profile={'toast': 'light'},
            schedule_peers=[object()] if shared else [], reserved_items=set(reserved),
            engine=SimpleNamespace(state={'toast_levels': levels}),
            centre=lambda n: 'a' if n.startswith('local') else 'b',
            toaster='toaster', plate='plate', top=lambda n: 1.0,
        )
        with ExitStack() as stack:
            for name, kwargs in {
                'person_half': {'return_value': 'a'},
                'in_toaster': {'side_effect': lambda s,n,h: h is None or s.centre(n)==h},
                'half_of': {'side_effect': lambda s,c:c},
                'toasting': {'side_effect': lambda s,h:h in heating},
                'toaster_popping': {'return_value': False},
                'bottom_bread': {'return_value': None},
                'pick_steps': {'return_value': []},
                '_lay_slice': {'return_value': []},
            }.items():
                owner = {"pick_steps": skill_phases, "_lay_slice": sandwich_skills}.get(name, skill_geometry)
                stack.enter_context(patch.object(owner,name,**kwargs))
            return sk.plan('TakeToastOut',scene,SimpleNamespace(grab_points={}))[1]['item']

    def test_correct_other_half_beats_raw_local(self):
        self.assertEqual(self.select({'local_raw':0,'other_light':1}), 'other_light')

    def test_wrong_toast_has_no_candidate(self):
        with self.assertRaisesRegex(sk.SkillError,'requested toast level'):
            self.select({'local_raw':0,'other_dark':3})

    def test_local_preference_among_matching_slices(self):
        self.assertEqual(self.select({'other_light':1,'local_light':1}), 'local_light')

    def test_reserved_or_heating_slice_is_not_selected(self):
        self.assertEqual(self.select({'local_light':1,'other_light':1},reserved=['local_light']), 'other_light')
        self.assertEqual(self.select({'local_light':1,'other_light':1},heating=['a']), 'other_light')

    def test_single_human_keeps_local_boundary(self):
        with self.assertRaisesRegex(sk.SkillError,'requested toast level'):
            self.select({'local_raw':0,'other_light':1},shared=False)


if __name__ == '__main__':
    unittest.main()

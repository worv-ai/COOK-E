"""GR1 inside-grasp pick-and-place on the cooke_sandwich v10 scene (method v10-R8c / v10-T1).

runner_scene.py is the runner (rollback preflight search, no-sleep confirmation, wrist limits with arm fallback),
enclosure.py scores whether the grasped part sits inside the hand, contact.py is the disclosed hand/fixture contact
exception, rev2_optimizer.py refines grasp candidates, prep.py/scene_spec.py/trace.py hold case and run bookkeeping.
Frozen inputs (candidates, patches, manifests) stay in logs/gr1_pnp/v10/inputs (not in git). See docs/gr1_pnp_v10.md.
"""

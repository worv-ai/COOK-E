# Canape 3 menus × 2 pieces (recipe v3)

Serve two salmon, two shrimp and two ham-and-cheese canapes,
18 recipe layers total. Layer order and menu plates are unchanged from recipe v2.
Logical IDs 1/2, 4/5 and 7/8 retain their previous menus; they are not fixed plate locations.

Both actors' sliced-cheese and ham dishes contain two stacks of two separate pieces (four per dish).
Food type, dimensions, friction and normal robot manipulation remain unchanged. Human-only assistance
and recovery remain separate from the robot policy. Other supplies and plate positions stay unchanged.

Build the scene with `python -m scripts.run.canape.recipe_scene SOURCE_XML OUTPUT_DIR`
in a configured simulation environment. The builder removes surplus ham, stacks cheese and ham, repairs the YAM finger collider
bounds, and validates physical settling. It never edits the source scene or historical recordings.
`solo.yaml` and `pair.yaml` in this folder select the recipe and scene.

The [published reference file](../../references/refs-8f1f8d5b9.json) includes the solo and pair results for the six-canapé benchmark. Use the scene-matched calibration for scoring.

## Contact manifold setting

New v3 scene generation replaces only collidable dish cylinders with 96-sided
convex prisms of the same height and radius. Food and rendered meshes, collision
masks, friction, body masses/inertias and robot drives are preserved. Native CCD
and `MULTICCD` remain enabled: globally disabling `MULTICCD` removed the violent
dish impulse but failed the thin-food support regression, so it was rejected.

MuJoCo 3.13.0 returned a spurious 47 mm cylinder/box manifold depth for a native
signed distance of 10 mm in the recorded cracker-dish incident. The isolated
fixture in `tests/test_canape_contact_manifold.py` checks the corrected contact
depth, separating force and unchanged dynamics. See the related upstream
[MuJoCo report](https://github.com/google-deepmind/mujoco/issues/3733).

This is a scene-specific geometry workaround, not an attachment or a robot
assist. It changes dish contact geometry, so new scenes require
physical stacking/grasp regressions and their own score calibration.

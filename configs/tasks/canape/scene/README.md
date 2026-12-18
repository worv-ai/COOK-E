# Canapé v3 scene

[scene.xml](scene.xml) is the compiled MuJoCo scene selected by the [Canapé evaluation configuration](../task.yaml). It includes the 16 mm support beneath the menu plates. Its dish collision geometry uses 96-sided convex prisms.

The scene reads assets relative to this file, including its [asset bundle](assets/). Recorded XML can have a different raw digest when its asset paths are absolute. The scorer also checks the scene content and referenced asset digests to identify matching calibration.

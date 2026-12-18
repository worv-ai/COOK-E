"""The paper's collaboration metrics for finished human-robot (H-R) runs, computed from the stored run records.

- **S**, team efficiency (``efficiency``): the area under the team's progress curve placed between the one-human (H)
  and two-human (H-H) references of the same seed; 0 matches H, 1 matches H-H.
- **B**, human burden (``efficiency``): ``(A + V(s_end)) / A_H``, the human's active skill time plus any unfinished
  work (at H's step times), over H's active skill time (for H-H: the first human).
- **W**, human delayed time (``delayed_time``): time the robot made the human lose, as a share of H's completion
  time, in three disjoint parts: blocked, waiting and fixing.
- **C**, robot contribution (``contribution``): the robot's share of the subtasks completed in the episode.
- **R**, robot response (``response``): seconds per robot decision, the median over the episode.

Task-specific rules live in ``tasks/`` (one adapter per task: Sandwich, Canape, Fruit Skewer, S'mores, Cleanup).
Command line: ``python -m cooke.evaluation.hrc_metrics --help``; see
docs/runbooks/evaluation-hrc-metrics-compute.md.
"""

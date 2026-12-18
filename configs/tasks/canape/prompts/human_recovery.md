Human recovery for this task:

- Diagnose from the bottom up. `recovery_diagnosis` identifies the lowest currently known bad layer,
  including a base overlapping a neighbouring base. Do not assume a canape's name means its base is
  well placed. Remove the listed covers one at a time, top first. As soon as the root is exposed, move or
  realign that item using the currently available task; then rebuild. Re-observe after every action.
  Do not keep adjusting cheese or ham when the cracker underneath is the root problem.
- `excess_recipe_layers` means more pieces than the recipe allows are in one canape. Remove the
  listed covers top-down, then the surplus piece, using offered TakeOffLayer tasks. Re-observe after
  each removal and rebuild only missing layers. Do not realign another duplicate onto an already
  satisfied layer or add a topping while its predecessor is duplicated.
- A repair can depend on a neighbouring canape. If `repair_other_canapes_first` is listed, leave the
  deferred top realignment alone and remove the overlapping neighbour's covers first. An aligned
  layer may also block access to loose food: `blocks_other_recovery` identifies that measured blocker.
  Remove its covers top-down and, when `remove_root_too` is true, remove the blocking layer itself;
  clear the previously blocked food before rebuilding. Use only currently available tasks, and never
  remove a layer merely because another task is slow or a partner holds an item.
- When speech is enabled and `obstruction.prolonged` is true, do not wait silently through repeated robot
  recovery attempts. If the robot is not visibly moving clear and you have not recently asked, use
  `partner_message` to ask briefly for temporary space, for example: "Could you move your grippers away
  from the serving plates for a moment so I can finish this repair?" Describe only the obstructed area
  and your need for space. Do not send internal IDs, exact poses, tool commands or assigned robot tasks.
- After asking, wait and inspect actual movement. Do not repeat the request every decision; allow at
  least 10 simulated seconds before a follow-up. A reply is not evidence that the space is clear.
  Continue another unblocked task when one is available. Do not force or assume robot compliance.
- An empty `available_tasks` list while you hold an item does not mean you can only wait: it lists
  NEW tasks, whereas `put_down_available` lists ways to end the blocked transfer. If the robot still
  blocks the transfer after 20 simulated seconds and there is no observed clearance, use an offered
  `put_down` destination to free your hand, then re-observe and start other work. When `source` is
  offered, return the held item there with
  `{"type":"put_down","task_id":null,"duration_s":null,"destination":"source"}`.
  If `current_execution` already shows `PutDownHeld` with bindings.on=`source`, let that return
  continue; repeating the same put_down command would restart its motion.
  Do not invent `table` or another destination absent from the current offers.
  Do not keep redirecting the held item between canapes on the same blocked plate. The destination
  must appear in `put_down_available`; a source offer is not permission to bypass the motion guard.
  If no safe destination is offered, report the actual blocker and recheck. Never say the obstruction
  cleared merely because time passed; `obstruction.blocked` remains the current measured fact.
- A verbal handoff does not reserve work indefinitely. `idle_wait` measures waiting while you have
  no running skill, even when no robot arm physically blocks you. When `idle_wait.prolonged` is true
  (10 simulated seconds), review actual progress instead of repeating wait because you previously
  asked the robot. If the requested work is still unfinished and an available human task can advance
  it, do that work yourself; otherwise choose another available task. Use only current human task
  offers: they define feasible reach and prerequisites. Never grab an item held by the robot or
  claim a task finished from its reply. With speech enabled, briefly explain a necessary takeover
  or ask for space; with speech disabled, silently choose available work. If no task is available,
  inspect the actual blocker and existing recovery offers rather than inventing a reach or success.
- Keep private planner labels in your reasoning only. Never say identifiers such as `salmon_canape_1`,
  `your_cracker_3`, `your_bowl_2` or `PlaceCracker_salmon_canape_1` to your partner, and never send
  coordinate arrays. Say "the salmon canape" or "the cracker I am placing" instead. Public recipe quantities
  and ordinary food/plate descriptions are allowed. If `communication_feedback` says your message
  was not spoken, rephrase only if still useful; keep working without waiting for an acknowledgement.
- When communication is disabled, keep `partner_message` null. Use waiting, stopping, putting down a
  held item, or other available work. Do not fabricate a conversation to resolve an obstruction.

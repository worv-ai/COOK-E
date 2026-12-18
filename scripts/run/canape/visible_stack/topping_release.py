"""Align toppings against visible and native contact before a verified human release."""

import mujoco
from .recipe_pose_planner import planner as plan_recipe_pose
from .stack_alignment import AlignmentRejected, apply, _address, _body, release_vertical_limit, support
from .flat_interface import check_interface
from .visual_interface_gap import measure


def planner(model, live, **kwargs):
    candidate = plan_recipe_pose(model, live, **kwargs)
    data = mujoco.MjData(model)
    mujoco.mj_copyData(data, model, live)
    apply(model, data, candidate, actor=kwargs["actor"])
    names = [*kwargs["chain"], kwargs["item"]]
    owned = set(kwargs.get("human_placed", ())) | {kwargs["item"]}
    corrections = []
    for index, (lower, upper) in enumerate(zip(names, names[1:]), start=1):
        gap = measure(model, data, lower, upper)
        if gap["gap_mm"] > 0.001:
            shift = (gap["gap_mm"] + 0.05) / 1000
            if shift > 0.0006:
                raise AlignmentRejected(f"visible gap needs a new pose, not a small correction: {gap}")
            moved = names[index:]
            if not set(moved) <= owned:
                raise AlignmentRejected("visible correction would move a foreign/robot layer")
            for name in moved:
                a, _ = _address(model, name)
                data.qpos[a + 2] -= shift
                total = data.qpos[a : a + 3] - candidate.before[name][:3]
                limit = release_vertical_limit(name) if name == kwargs["item"] else 0.025
                if abs(total[2]) > limit:
                    raise AlignmentRejected("visible correction exceeds existing release displacement bound")
                candidate.after[name] = data.qpos[a : a + 7].copy()
                for row in candidate.audit["layers"]:
                    if row["item"] == name:
                        row["repaired"] = True
            corrections.append(
                dict(lower=lower, upper=upper, before_gap_mm=gap["gap_mm"], descent_mm=shift * 1000, moved=moved)
            )
            mujoco.mj_forward(model, data)
    checks = []
    for lower, upper in zip(names, names[1:]):
        gap = measure(model, data, lower, upper)
        hit = support(model, data, upper, lower)
        if gap["gap_mm"] > 0.001 or gap["gap_mm"] < -0.3:
            raise AlignmentRejected(f"visible interface remains separated or intersects too deeply: {gap}")
        if not hit["upward_contacts"] or hit["min_gap_mm"] is None or hit["min_gap_mm"] < -0.8:
            raise AlignmentRejected(f"visible correction violated physical contact bound: {hit}")
        checks.append(dict(visible=gap, native=hit, interface=check_interface(model, data, lower, upper)))
    all_names = [kwargs["plate"], *names]
    adjacent = {
        frozenset((int(model.body_rootid[_body(model, a)]), int(model.body_rootid[_body(model, b)])))
        for a, b in zip(all_names, all_names[1:])
    }
    moved_roots = {int(model.body_rootid[_body(model, n)]) for n in candidate.after}
    for contact in data.contact[: data.ncon]:
        a, b = [int(model.body_rootid[model.geom_bodyid[g]]) for g in (contact.geom1, contact.geom2)]
        if a not in moved_roots and b not in moved_roots:
            continue
        if contact.dist < (-0.0008 if frozenset((a, b)) in adjacent else -0.0002):
            raise AlignmentRejected("visible correction penetrates another body or adjacent layer")
    candidate.audit.update(
        visible_interface_checks=checks,
        visible_corrections=corrections,
        moved=list(candidate.after),
        evidence_scope="human-only surface-contact candidate; sampled geometry plus visual and dynamic review required",
    )
    return candidate


def release_topping(model, data, state, task_doc, task, item, anchor, *, actor="", planner):
    result = dict(task=task, item=item, applied=False, actor=actor,
                  source="human_stack_release_v1")
    if not actor.startswith("person"):
        return dict(result, reason="stack correction requires an actual human actor")
    if task_doc.get("variant") != "pickplace_cheese_and_garnish" or anchor is None:
        return dict(result, reason="unsupported recipe or missing human support controller")
    ingredient = item.split("_h_", 1)[0].split("_r_", 1)[0]
    if not task.startswith("Place" + "".join(p.capitalize() for p in ingredient.split("_")) + "_"):
        return dict(result, reason="item/task mismatch")
    row = (state.get("canape") or {}).get("slots", {}).get(task.partition("_")[2], {})
    recipe = task_doc.get("canapes", {}).get(row.get("kind"), {})
    order = recipe.get("order", [])
    if ingredient not in order or not row.get("base") or not row.get("plate"):
        return dict(result, reason="missing current recipe/base/plate binding")
    if row.get("toppings", {}).get(ingredient) or item in row.get("members", []):
        return dict(result, reason="requested layer already observed")
    chain = [row["base"]]
    for earlier in order[:order.index(ingredient)]:
        names = row.get("toppings", {}).get(earlier, [])
        if len(names) != 1:
            return dict(result, reason="predecessor is not uniquely observed")
        chain.extend(names)
    if set(chain) & set(state.get("holders", {})):
        return dict(result, reason="a predecessor is currently held")
    ownership = getattr(anchor, "human_stack_release_owners_v1", {})
    owned = {name for name, base in ownership.items() if base == chain[0]}
    try:
        candidate = planner(model, data, actor=actor, plate=row["plate"], chain=chain,
                            item=item, human_placed=owned)
    except (AlignmentRejected, ValueError) as exc:
        return dict(result, reason=str(exc))
    moved = set(candidate.after)
    if any(b.lower in moved and b.upper not in {*chain, item} for b in anchor.bonds.values()):
        return dict(result, reason="repair would affect an untracked bonded descendant")
    before_qpos, before_qvel = data.qpos.copy(), data.qvel.copy()
    fields = ("bonds", "friction_only", "bond_since", "contact_since", "verified_release_grace")
    backup = {key: getattr(anchor, key).copy() for key in fields}
    event_count = len(anchor.events)
    try:
        apply(model, data, candidate, actor=actor)
        for depth, upper in enumerate([*chain, item]):
            if upper not in moved:
                continue
            lower = chain[depth - 1]
            for key in fields:
                getattr(anchor, key).pop(upper, None)
            if not anchor.bind_verified(upper, lower, depth):
                raise AlignmentRejected(f"repaired layer failed native contact binding: {upper}")
    except (AlignmentRejected, ValueError, RuntimeError) as exc:
        data.qpos[:], data.qvel[:] = before_qpos, before_qvel
        for key, value in backup.items():
            setattr(anchor, key, value)
        del anchor.events[event_count:]
        mujoco.mj_forward(model, data)
        return dict(result, reason=f"candidate commit rejected: {exc}")
    ownership[item] = chain[0]
    anchor.human_stack_release_owners_v1 = ownership
    anchor.events.append(dict(t=float(data.time), action="human_common_base_alignment",
                              **candidate.audit))
    return dict(result, applied=True, lower=chain[-1], base=chain[0],
                verified_contact_bound=True, temporary_bond=True,
                alignment=candidate.audit)


def assist(model, data, state, task_doc, task, item, anchor, *, actor=""):
    result = release_topping(model, data, state, task_doc, task, item, anchor, actor=actor, planner=planner)
    if result.get("applied") and result.get("base") and hasattr(anchor, "mark_human_release"):
        repaired = [row["item"] for row in result.get("alignment", {}).get("layers", []) if row.get("repaired")]
        checks = {upper: anchor.mark_human_release(upper, result["base"]) for upper in repaired or [item]}
        result["collision_center_retention_checks"] = checks
        result["collision_center_retention_eligible"] = checks.get(item, False)
    return dict(
        result,
        source="human_visible_release_v42",
        shrimp_pose_evidence="candidate 0; actual visual contact filtered; full rollout not run",
    )


assist.requires_actor_context = True

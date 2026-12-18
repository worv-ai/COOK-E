"""Direct native food-layer support audit; hand contacts are deliberately excluded."""


from cooke.evaluation.physical_state import read_contacts
from cooke.evaluation.placement import POLICY


def direct_support(model, data, upper, lower, *, cream=False):
    """Require active collision geoms and upward loaded contact on the intended layer."""
    upper_name = "prop_" + upper
    lower_name = "prop_" + lower
    upper_id = model.body(upper_name).id
    lower_id = model.body(lower_name).id
    upper_root = int(model.body_rootid[upper_id])
    lower_root = int(model.body_rootid[lower_id])
    all_geoms = range(model.ngeom)
    upper_geoms = {g for g in all_geoms if int(model.body_rootid[model.geom_bodyid[g]]) == upper_root
                   and (model.geom_contype[g] or model.geom_conaffinity[g])}
    lower_geoms = {g for g in all_geoms if int(model.body_rootid[model.geom_bodyid[g]]) == lower_root
                   and (model.geom_contype[g] or model.geom_conaffinity[g])
                   and (not cream or "_cream_cell" in model.geom(g).name)}
    matches = []
    if upper_root != lower_root and upper_geoms and lower_geoms:
        for contact in read_contacts(model, data, {upper_root, lower_root}):
            if contact.body_a == upper_root and contact.body_b == lower_root:
                upper_geom, lower_geom = contact.geom_a, contact.geom_b
                up, load = -contact.normal_z, -contact.force_z
            elif contact.body_a == lower_root and contact.body_b == upper_root:
                upper_geom, lower_geom = contact.geom_b, contact.geom_a
                up, load = contact.normal_z, contact.force_z
            else:
                continue
            if upper_geom in upper_geoms and lower_geom in lower_geoms:
                matches.append(dict(upper_geom=model.geom(upper_geom).name,
                                    lower_geom=model.geom(lower_geom).name,
                                    gap_m=contact.gap, upward_normal_z=up,
                                    vertical_load_n=load,
                                    valid=(-POLICY.max_penetration_m <= contact.gap <= POLICY.max_gap_m
                                           and up >= POLICY.min_upward_normal
                                           and load > POLICY.min_load_n)))
    invalid_penetration = any(row["gap_m"] < -POLICY.max_penetration_m for row in matches)
    return dict(upper=upper, lower=lower, cream=cream,
                upper_collision_geoms=len(upper_geoms), lower_collision_geoms=len(lower_geoms),
                invalid_penetration=invalid_penetration,
                supported=any(row["valid"] for row in matches) and not invalid_penetration,
                contacts=matches)


def audit_stack(model, data, plate, names, *, cream=False):
    """Check every adjacent layer; cream must carry the first topping where present."""
    if not names:
        return dict(valid=True, layers=[])
    layers = [direct_support(model, data, names[0], plate)]
    for index in range(1, len(names)):
        layers.append(direct_support(model, data, names[index], names[index - 1],
                                     cream=cream and index == 1))
    return dict(valid=all(row["supported"] for row in layers), layers=layers)



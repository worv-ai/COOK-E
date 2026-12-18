"""Human fingers grasp kinematically without pushing supply food beforehand.

Use the host's public contact policy. Food/world, food/food and evaluated robot
contacts keep their original masks and policy. The normal grasp radius,
ownership checks, attachment event and State Engine result still apply.
"""


def install(executor, doc):
    scene, human, policy = executor.scene, executor.human, executor.shared_contact_policy
    if (not str(getattr(scene, 'actor_label', '')).startswith('person')
            or doc.get('variant') != 'pickplace_cheese_and_garnish'):
        return None
    ingredients = set()
    for recipe in doc.get('canapes', {}).values():
        if isinstance(recipe.get('base'), str):
            ingredients.add(recipe['base'])
        ingredients.update(recipe.get('order', ()))
    hands = {int(g) for geoms in human.hand_geoms.values() for g in geoms}
    if not hands or any(not policy.arms[g] for g in hands):
        return None
    food = {int(g) for item, geoms in human.item_geoms.items()
            if item.split('_h_', 1)[0].split('_r_', 1)[0] in ingredients
            for g in geoms}
    if not food:
        return None
    owner = ('canape_oracle_grasp', str(executor.actor_id))
    policy.set_pairs(owner, {(hand, target) for hand in hands for target in food})
    human._emit('canape_oracle_grasp_contacts', actor=scene.actor_label,
                human_hand_geoms=len(hands), food_geoms=len(food),
                geometry_or_collision_masks_modified=False,
                food_support_and_robot_contacts_unchanged=True)
    return policy, owner

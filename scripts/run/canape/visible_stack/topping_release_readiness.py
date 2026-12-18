"""Read-only bounded landing check for human held toppings, before release.

Existing lower layers remain immutable here, including robot-owned food. The
normal detach handler independently validates and commits the actual placement.
"""
from .topping_release import planner


def ready(scene, human, item, place, doc):
    actor = str(getattr(scene, 'actor_label', ''))
    if not actor.startswith('person') or item not in human.attached:
        return False
    if doc.get('variant') != 'pickplace_cheese_and_garnish':
        return False
    state = scene.engine.state or {}
    row = state.get('canape', {}).get('slots', {}).get(place, {})
    ingredient = item.split('_h_', 1)[0].split('_r_', 1)[0]
    order = doc.get('canapes', {}).get(row.get('kind'), {}).get('order', [])
    if ingredient not in order or not row.get('base') or not row.get('plate'):
        return False
    if row.get('toppings', {}).get(ingredient) or item in row.get('members', []):
        return False
    chain = [row['base']]
    for earlier in order[:order.index(ingredient)]:
        names = row.get('toppings', {}).get(earlier, [])
        if len(names) != 1:
            return False
        chain.extend(names)
    if set(chain) & set(state.get('holders', {})):
        return False
    key, now = (item, place), float(scene.data.time)
    failed = getattr(scene, '_topping_release_failed_probe', {})
    if key in failed and now - failed[key] < .1:
        return False
    try:
        candidate = planner(scene.model, scene.data, actor=actor, plate=row['plate'],
                            chain=chain, item=item, human_placed=())
    except ValueError as error:
        scene._topping_release_failed_probe = {key: now}
        previous = getattr(scene, '_topping_release_rejection_event', None)
        if previous is None or previous[0] != key or now - previous[1] >= .5:
            human._emit('canape_topping_release_not_ready', item=item, place=place,
                        actor=actor, chain=list(chain), reason=str(error),
                        live_pose_modified=False)
            scene._topping_release_rejection_event = (key, now)
        return False
    scene._topping_release_failed_probe = {}
    human._emit('canape_verified_topping_release_ready', item=item, place=place,
                lower=chain[-1], native_visible_support_verified=True, live_pose_modified=False,
                corrections=[r for r in candidate.audit['layers'] if r['item'] == item])
    return True

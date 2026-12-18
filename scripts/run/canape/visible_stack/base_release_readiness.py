"""Let a held human cracker reach its existing verified full-pose release.

The legacy stillness gate can reject a cracker 29 mm above the plate even
though the 45 mm pose planner has a valid shallow landing. Planning
uses copied data only; hand release and the normal release-assist event still
perform the placement. State Engine predicates and recovery are unchanged.
"""
from cooke.tasks.canape import skills as canape_skills
from .base_pose import plan_base
from .stack_alignment import centre
from .flat_plate_targets import loose_plate_food, proposals


def ready(scene, human, item, place):
    actor = str(getattr(scene, 'actor_label', ''))
    if not actor.startswith('person') or not item.startswith('cracker_') or human.holding(item) is None:
        return False
    row = (scene.engine.state or {}).get('canape', {}).get('slots', {}).get(place, {})
    if row.get('base') or not row.get('plate'):
        return False
    now = float(scene.data.time)
    key = (item, place)
    cache = getattr(scene, '_base_release_probe', {})
    previous = cache.get(key)
    if previous is not None and now - previous < .1:
        return False
    scene._base_release_probe = {key: now}
    plate = canape_skills.plate_for(scene, place)
    occupied = sorted({other['base'] for other in scene.engine.state['canape']['slots'].values()
                       if other.get('base') and other.get('plate') == plate})
    try:
        points = proposals(scene.model, scene.data, actor=actor, plate=plate, item=item,
                           occupied=occupied, preferred=centre(scene.model, scene.data, item)[:2],
                           obstacles=loose_plate_food(scene.engine.state or {}, plate, exclude=(item,)),
                           target_count=sum(1 for r in scene.engine.state['canape']['slots'].values()
                                            if r.get('plate') == plate))
        for xy in points:
            try:
                candidate = plan_base(scene.model, scene.data, actor=actor, plate=plate, item=item, xy=xy)
            except ValueError:
                continue
            human._emit('canape_verified_base_release_ready', item=item, place=place,
                        correction_mm=candidate.audit['correction_mm'],
                        native_visible_support_verified=True, live_pose_modified=False)
            return True
    except ValueError:
        pass
    return False

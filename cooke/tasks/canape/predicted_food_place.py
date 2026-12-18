"""Optional canape3x3 release planning through copied native food-stack drops.

Keep every original IK/release/task phase. The actual world changes only through
bounded hand IK commands. Legacy tasks do not import or enable this module.
"""

import os
import time

import numpy as np

from .native_food_drop import DropForecast, visual_cloud, visual_geoms

MARGIN_M = .001
MAX_CORRECTIONS = 4
MAX_CREAM_PENETRATION_M = .00275
SETTLE_WINDOW_S = .3
SETTLE_TOLERANCE_M = .0001
GARNISH_OFFSETS = sorted([(x, y) for x in (-.005, -.0025, 0., .0025, .005)
                          for y in (-.005, -.0025, 0., .0025, .005)
                          if 0 < x*x+y*y <= .005**2+1e-12],
                         key=lambda xy: (np.linalg.norm(xy), xy))
OFFSETS = GARNISH_OFFSETS
PROTEIN_OFFSETS = sorted([(x, y) for x in (-.005, 0., .005) for y in (-.005, 0., .005)
                          if x or y], key=lambda xy: (np.linalg.norm(xy), xy))
PROTEIN_OFFSETS += sorted([(x, y) for x in (-.0025, 0., .0025) for y in (-.0025, 0., .0025)
                          if x or y], key=lambda xy: (np.linalg.norm(xy), xy))


def extend_forecast_phases(phases, scene, item, drop, binding, *, offsets=None, max_corrections=2,
                           support_cream=False, max_support_penetration_m=None,
                           still_until=None, event_prefix='garnish', stack_plate=None,
                           geometry_settle=False):
    from cooke.human import human_skills as sk

    base, lower = binding
    if max_corrections not in (2, 4):
        raise ValueError('forecast correction budget must be explicitly two or four')
    if event_prefix not in ('garnish', 'protein'):
        raise ValueError('forecast event prefix must identify garnish or protein')
    if max_support_penetration_m is not None and not 0 < max_support_penetration_m <= .003:
        raise ValueError('forecast support reserve must preserve the native3mm maximum')
    offsets = OFFSETS if offsets is None else offsets
    opening = next(i for i, p in enumerate(phases) if p.get('name') == 'open then straight up')
    still = next((p for p in phases if p.get('name') == 'confirm low garnish is still'), None)
    if still_until is None:
        if still is None:
            raise ValueError('a native still check or an explicit food still check is required')
        still_until = still['until']
    state = {}

    def good(result):
        gap_key = 'minimum_stack_cream_gap_m' if stack_plate is not None else 'minimum_support_gap_m'
        return (result['stable'] and result['direct_support'] and result['minimum_visual_margin_m'] >= MARGIN_M
                and (stack_plate is None or result.get('stack_supported') is True)
                and (max_support_penetration_m is None
                     or (result.get(gap_key) is not None
                         and result[gap_key] >= -max_support_penetration_m)))

    def predict(h, *, zero_only=False):
        stamp = float(h.data.time)
        if state.get('stamp') == stamp and (not zero_only or state.get('zero') is not None):
            return state['zero']
        planning_started = time.perf_counter()
        options = dict(support_cream=True) if support_cream else {}
        if stack_plate is not None:
            options['stack_plate'] = stack_plate
        forecast = DropForecast(h.model, h.data, item, base, lower, **options)
        zero = forecast.evaluate()
        evaluated, selected = [zero], None
        if not good(zero) and not zero_only:
            for offset in offsets:
                if np.linalg.norm(scene.centre(item)[:2]+offset-drop()[:2]) > .008:
                    continue
                result = forecast.evaluate(offset)
                evaluated.append(result)
                if good(result):
                    selected = result
                    break
        state.update(stamp=stamp, zero=zero, selected=selected)
        state.pop('error', None)
        h._emit(event_prefix+'_drop_forecast', item=item, base=base, lower=lower,
                target_margin_m=MARGIN_M, cream_support_required=support_cream,
                maximum_support_penetration_m=max_support_penetration_m,
                support_reserve_scope='stack_cream' if stack_plate is not None else 'upper_lower',
                stack_plate=stack_plate, planning_wall_s=time.perf_counter()-planning_started,
                results=evaluated)
        return zero

    def arrived(h):
        try:
            return good(predict(h))
        except (ValueError, RuntimeError) as exc:
            state['error'] = (float(h.data.time), str(exc))
            state['selected'] = None
            return False

    def correction(h):
        if state.get('error', (None,))[0] == float(h.data.time):
            raise sk.SkillError('native drop forecast unavailable: '+state['error'][1])
        predict(h)
        selected = state.get('selected')
        if selected is None:
            raise sk.SkillError('no bounded native drop forecast preserves the required support chain and1mm margin')
        side = h.holding(item)
        current = h.frame.world_point(h.body.engaged[side]).copy()
        command = state.setdefault('command', current.copy()).copy()
        anchor = state.setdefault('anchor', current.copy())
        command[:2] += selected['offset_xy_m']
        command[:2] = np.clip(command[:2], anchor[:2]-.015, anchor[:2]+.015)
        command[2] = current[2]
        state['command'] = command
        h._emit(event_prefix+'_forecast_correction', item=item,
                offset_xy_m=selected['offset_xy_m'], command=command.tolist())
        return command

    def guard(h):
        try:
            safe = good(predict(h, zero_only=True))
        except (ValueError, RuntimeError) as exc:
            raise sk.SkillError('native predicted-drop release check failed: '+str(exc)) from exc
        if not safe:
            raise sk.SkillError('achieved pose failed the native predicted-drop release guard')
        h._emit(event_prefix+'_forecast_release_guard', item=item, base=base, lower=lower,
                forecast=state['zero'], target_margin_m=MARGIN_M,
                cream_support_required=support_cream,
                maximum_support_penetration_m=max_support_penetration_m, stack_plate=stack_plate)

    added = [dict(kind='steps', name=f'align predicted {event_prefix} landing', required=True,
                  steps=[sk.to_point(correction, sk.holder(item)) for _ in range(max_corrections)], until=arrived),
             dict(kind='hold', name=f'confirm {event_prefix} still after predicted correction',
                  required=True, timeout=1., until=still_until),
             dict(kind='call', name=f'guard predicted {event_prefix} landing before release', fn=guard)]
    if geometry_settle:
        geoms = visual_geoms(scene.model, item)
        settled = settled_point_cloud(lambda h: visual_cloud(h.model, h.data, geoms))
        native_still = added[1]['until']

        def both(h):
            native_ok, geometry_ok = native_still(h), settled(h)
            return native_ok and geometry_ok

        added[1] = dict(added[1], until=both)
        added.insert(0, dict(kind='hold', name=f'wait for measured {event_prefix} geometry before forecast',
                             required=True, timeout=1.5, until=settled))
    return [*phases[:opening], *added, *phases[opening:]]


def settled_point_cloud(read_points, *, window_s=SETTLE_WINDOW_S, tolerance_m=SETTLE_TOLERANCE_M):
    """Sample rigid food motion at hold-control updates, including rotation.

    This is an additional planning condition, not a measurement of every physics
    tick. Native centring/still/release checks and their timeout remain intact.
    """
    if not (np.isfinite(window_s) and window_s > 0 and np.isfinite(tolerance_m) and tolerance_m > 0):
        raise ValueError('positive finite settling window and tolerance required')
    samples = []

    def settled(h):
        now, points = float(h.data.time), np.asarray(read_points(h), float).copy()
        if points.ndim != 2 or points.shape[1] != 3 or not len(points) or not np.all(np.isfinite(points)):
            return False
        if samples and now < samples[-1][0]:
            samples.clear()
        samples.append((now, points))
        while len(samples) > 1 and now-samples[1][0] >= window_s:
            samples.pop(0)
        return (now-samples[0][0] >= window_s-1e-10
                and all(p.shape == points.shape and np.max(np.linalg.norm(p-points, axis=1)) <= tolerance_m
                        for _, p in samples))

    return settled


def settled_geometry_policy():
    return dict(before_planning=True, after_correction=True,
                window_s=SETTLE_WINDOW_S, maximum_vertex_displacement_m=SETTLE_TOLERANCE_M,
                before_planning_timeout_s=1.5, original_after_correction_timeout_s=1.,
                observation_scope='hold_control_updates', native_checks_preserved=True)


def food_still_check(scene, item, drop):
    samples = []

    def still(h):
        now, centre = float(h.data.time), scene.centre(item).copy()
        samples.append((now, centre))
        while len(samples) > 1 and now-samples[1][0] >= .15:
            samples.pop(0)
        return (np.linalg.norm(centre[:2]-drop()[:2]) <= .008
                and now-samples[0][0] >= .15
                and max(np.linalg.norm(p-centre) for _, p in samples) <= .001)

    return still


def policy_options(*, geometry_settle=None):
    """Serialize the actual bounded policy for same-source rollout/S8 evidence."""
    if geometry_settle is None:
        geometry_settle = os.environ.get('CANAPE_FORECAST_GEOMETRY_SETTLE') == '1'
    policy = dict(version='native_food_drop_v2' if geometry_settle else 'native_food_drop_v1',
                maximum_corrections=MAX_CORRECTIONS,
                minimum_visual_margin_m=MARGIN_M,
                maximum_predicted_cream_penetration_m=MAX_CREAM_PENETRATION_M,
                maximum_centre_error_m=.008, maximum_hand_command_axis_offset_m=.015,
                full_cream_stack_required=True, forecast_min_s=1., forecast_max_s=2.,
                stable_linear_m_s=.005, stable_angular_rad_s=.1, stable_duration_s=.1,
                garnish_offsets_xy_m=[list(xy) for xy in GARNISH_OFFSETS],
                protein_offsets_xy_m=[list(xy) for xy in PROTEIN_OFFSETS],
                physics_frozen_during_planning=True, actual_pose_teleports=False)
    if geometry_settle:
        policy['settled_geometry'] = settled_geometry_policy()
    return policy


def canape_topping_forecast(phases, scene, item, drop, *, base, lower, plate, topping):
    """Use actual bound lower identities; do not infer a logical plate position."""
    if topping not in ('salmon', 'dill'):
        return phases
    options = dict(max_corrections=MAX_CORRECTIONS, stack_plate=plate,
                   max_support_penetration_m=MAX_CREAM_PENETRATION_M,
                   geometry_settle=os.environ.get('CANAPE_FORECAST_GEOMETRY_SETTLE') == '1')
    if topping == 'salmon':
        return extend_forecast_phases(
            phases, scene, item, drop, (base, base), offsets=PROTEIN_OFFSETS,
            support_cream=True, still_until=food_still_check(scene, item, drop),
            event_prefix='protein', **options)
    return extend_forecast_phases(phases, scene, item, drop, (base, lower),
                                  offsets=GARNISH_OFFSETS, **options)

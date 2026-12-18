"""Explicit human-only full-pose base release on an actual flat plate surface.

Copied-state planning; arbitrary carried rotation is accepted only inside the
ingredient-specific near-hand translation window. Plate/neighbor collision and visible-face
checks precede commit. Never installed in a robot policy process.
"""
import mujoco,numpy as np
from .stack_alignment import AlignmentPlan,AlignmentRejected,apply,_address,centre
from .visual_interface_gap import triangles,ray
from .base_plate_visual_gate import inspect
from .topping_release import assist as topping_assist
from .flat_plate_targets import loose_plate_food, proposals

def release_limits(item):
    """Bound human cracker pose snaps; other base limits stay unchanged."""
    return (.100, .100) if item.startswith('cracker_') else (.045, .045)


def plan_base(model,live,*,actor,plate,item,xy):
    if not actor.startswith('person'):raise AlignmentRejected('human actor required')
    if not item.startswith(('cracker_','cucumber_')):raise AlignmentRejected('base food required')
    target=np.asarray(xy,float)
    if target.shape!=(2,) or not np.isfinite(target).all():raise AlignmentRejected('finite XY required')
    oldcenter=centre(model,live,item)
    max_xy,max_z=release_limits(item)
    if np.linalg.norm(oldcenter[:2]-target)>max_xy:raise AlignmentRejected(f'base outside {max_xy*1000:g}mm near-hand XY window')
    data=mujoco.MjData(model);mujoco.mj_copyData(data,model,live)
    a,v=_address(model,item);before=data.qpos[a:a+7].copy()
    pb=model.body('prop_'+plate).id
    mujoco.mju_mat2Quat(data.qpos[a+3:a+7],data.xmat[pb])
    mujoco.mj_forward(model,data)
    data.qpos[a:a+2]+=target-centre(model,data,item)[:2]
    mujoco.mj_forward(model,data)
    up=triangles(model,data,item);lo=triangles(model,data,plate)
    vertices=up.reshape(-1,3);low,high=vertices.min(0),vertices.max(0)
    support_heights=[]
    for x in np.linspace(low[0]+.00025,high[0]-.00025,11):
        for y in np.linspace(low[1]+.00025,high[1]-.00025,11):
            point=np.array([x,y]);u=ray(up,point)
            if not len(u):continue
            l=ray(lo,point)
            if not len(l):raise AlignmentRejected('base footprint extends outside visible plate')
            support_heights.append(float(l.max()-u.min()))
    if not support_heights or np.ptp(support_heights)>.0003:
        raise AlignmentRejected('base would bridge non-flat plate rim')
    data.qpos[a+2]+=max(support_heights)-.00002
    data.qvel[v:v+6]=0;mujoco.mj_forward(model,data)
    correction=centre(model,data,item)-oldcenter
    if abs(correction[2])>max_z:raise AlignmentRejected(f'base outside {max_z*1000:g}mm near-hand Z window')
    report=inspect(model,data,plate,item)
    if not report['passed']:raise AlignmentRejected('base/native-visible contact rejected: '+str(report))
    root=int(model.body_rootid[model.body('prop_'+item).id]);pr=int(model.body_rootid[pb])
    for c in data.contact[:data.ncon]:
        aroot,broot=[int(model.body_rootid[model.geom_bodyid[g]]) for g in [c.geom1,c.geom2]]
        if root not in (aroot,broot):continue
        other=broot if aroot==root else aroot
        name=model.body(other).name or ''
        if other!=pr and name.startswith('prop_') and c.dist<.0001:
            raise AlignmentRejected('base placement touches another object: '+name)
    return AlignmentPlan(before={item:before},after={item:data.qpos[a:a+7].copy()},
        audit=dict(actor=actor,base=item,plate=plate,correction_mm=(correction*1000).tolist(),
                   base_plate=report,method='human full-pose flat base; actual native and visible support; no fixed success location'))

def install_targets(task_doc):
    """Replan from actual neighboring footprints, cached while geometry stays still."""
    from cooke.tasks.canape import skills as sk
    old=sk.base_xy
    def base_xy(scene,place):
        if not str(getattr(scene,'actor_label','')).startswith('person'):return old(scene,place)
        plate=sk.plate_for(scene,place)
        rows=((scene.engine.state or {}).get('canape') or {}).get('slots',{})
        occupied=sorted({r['base'] for slot,r in rows.items() if slot!=place and r.get('base') and r.get('plate')==plate})
        food=task_doc['canapes'][task_doc['slots'][place]]['base']
        exemplar=next(n for n in scene.of(food) if n not in occupied)
        obstacles=loose_plate_food(scene.engine.state or {},plate,exclude=(exemplar,))
        key=(plate,place,food,tuple((name,*np.round(scene.data.xpos[scene.body(name)],4),
              *np.round(scene.data.xmat[scene.body(name)],4)) for name in [plate,*occupied,*obstacles]))
        cache=getattr(scene,'_flat_base_motion_cache_v44',{})
        if key not in cache:
            points=proposals(scene.model,scene.data,actor=str(scene.actor_label),plate=plate,item=exemplar,
                occupied=occupied,obstacles=obstacles,preferred=old(scene,place),target_count=int(task_doc['serving'][plate]['count']))
            cache={k:v for k,v in cache.items() if k[1]!=place};cache[key]=points[0].copy()
            scene._flat_base_motion_cache_v44=cache
        return cache[key].copy()
    sk.base_xy=base_xy

def assist(model,data,state,task_doc,task,item,anchor,*,actor=''):
    if not item.startswith(('cracker_','cucumber_')):
        return topping_assist(model,data,state,task_doc,task,item,anchor,actor=actor)
    result=dict(task=task,item=item,actor=actor,applied=False,source='human_base_pose_v44')
    if not actor.startswith('person') or anchor is None:return dict(result,reason='human actor and anchor required')
    ingredient=item.split('_h_')[0].split('_r_')[0]
    if task_doc.get('variant')!='pickplace_cheese_and_garnish' or not task.startswith('Place'+ingredient.capitalize()+'_'):
        return dict(result,reason='task/base mismatch')
    row=(state.get('canape') or {}).get('slots',{}).get(task.partition('_')[2],{})
    if row.get('base') or not row.get('plate') or task_doc.get('canapes',{}).get(row.get('kind'),{}).get('base')!=ingredient:
        return dict(result,reason='missing unstarted matching recipe/plate')
    if any(b.lower==item for b in anchor.bonds.values()):return dict(result,reason='base already supports another bonded item')
    occupied=sorted({r['base'] for r in (state.get('canape') or {}).get('slots',{}).values()
        if r.get('base') and r['base']!=item and r.get('plate')==row['plate']})
    try:points=proposals(model,data,actor=actor,plate=row['plate'],item=item,occupied=occupied,
                         obstacles=loose_plate_food(state,row['plate'],exclude=(item,)),
                         preferred=centre(model,data,item)[:2],target_count=int(task_doc['serving'][row['plate']]['count']))
    except ValueError as exc:return dict(result,reason=str(exc))
    candidate=None;reasons=[]
    for xy in points:
        try:candidate=plan_base(model,data,actor=actor,plate=row['plate'],item=item,xy=xy);break
        except ValueError as exc:reasons.append(str(exc))
    if candidate is None:return dict(result,reason='no bounded valid base landing',candidates_rejected=reasons)
    qpos,qvel=data.qpos.copy(),data.qvel.copy();fields=('bonds','friction_only','bond_since','contact_since','verified_release_grace','human_collision_centres')
    backup={k:getattr(anchor,k).copy() for k in fields};events=len(anchor.events)
    oldowners=getattr(anchor,'human_stack_release_owners_v1',{}).copy()
    try:
        apply(model,data,candidate,actor=actor)
        if not anchor.bind_verified(item,row['plate'],0):raise AlignmentRejected('base bind rejected native contact')
        owners=oldowners.copy();owners[item]=item;anchor.human_stack_release_owners_v1=owners
        if not anchor.mark_human_release(item,item):raise AlignmentRejected('base provenance/retention rejected')
    except (ValueError,RuntimeError) as exc:
        data.qpos[:],data.qvel[:]=qpos,qvel
        for k,val in backup.items():setattr(anchor,k,val)
        anchor.human_stack_release_owners_v1=oldowners;del anchor.events[events:];mujoco.mj_forward(model,data)
        return dict(result,reason=str(exc))
    anchor.events.append(dict(t=float(data.time),action='human_full_pose_base_release',**candidate.audit))
    return dict(result,applied=True,base=item,lower=row['plate'],verified_contact_bound=True,temporary_bond=True,
                alignment=candidate.audit,collision_center_retention_eligible=True)

assist.requires_actor_context=True

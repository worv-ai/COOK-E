"""Read-only base/plate appearance gate, separate from State Engine success.

Engineering visual tolerances: <=3deg flat-face tilt, <=1mm visible air gap,
<=0.8mm penetration on a 9x9 footprint grid. Not a continuous mesh proof.
"""
import numpy as np
from .visual_interface_gap import triangles,ray
from .stack_alignment import support

def inspect(model,data,plate,base):
    lo,up=triangles(model,data,plate),triangles(model,data,base)
    pts=up.reshape(-1,3);low,high=pts.min(0),pts.max(0)
    gaps=[];missing=0;food_samples=0
    for x in np.linspace(low[0]+.001,high[0]-.001,9):
        for y in np.linspace(low[1]+.001,high[1]-.001,9):
            xy=np.array([x,y]);u=ray(up,xy)
            if not len(u):continue
            food_samples+=1;l=ray(lo,xy)
            if len(l):gaps.append(float((u.min()-l.max())*1000))
            else:missing+=1
    rb=data.xmat[model.body('prop_'+base).id].reshape(3,3)
    rp=data.xmat[model.body('prop_'+plate).id].reshape(3,3)
    angle=float(np.degrees(np.arccos(np.clip(abs(rb[:,2]@rp[:,2]),0,1))))
    contact=support(model,data,base,plate)
    passed=bool(gaps and not missing and angle<=3 and min(gaps)>=-.8 and max(gaps)<=1.
                and contact['upward_contacts'] and contact['min_gap_mm'] is not None
                and -.8<=contact['min_gap_mm']<=.3)
    return dict(base=base,plate=plate,passed=passed,flat_face_tilt_deg=angle,native=contact,
                visual_grid_gap_mm=dict(min=min(gaps) if gaps else None,median=float(np.median(gaps)) if gaps else None,
                    max=max(gaps) if gaps else None,samples=len(gaps),missing_plate_samples=missing,food_samples=food_samples),
                rule='appearance gate: 9x9 visible rays, flat tilt<=3deg, gap[-0.8,1]mm; no fixed plate location')

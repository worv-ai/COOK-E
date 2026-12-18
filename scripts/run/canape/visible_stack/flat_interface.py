"""Geometry gates for planar human placement; no mutation and no robot hook."""
import numpy as np
from scipy.spatial import ConvexHull,QhullError
from scripts.run.canape.collision_geometry import collision_cloud
from .stack_alignment import support,AlignmentRejected
FLAT={'cracker','cucumber','cheese','herb_cheese','feta','salmon','ham'}
def ingredient(name):return name.split('_h_')[0].split('_r_')[0]
def check_interface(model,data,lower,upper):
    """A contact cannot by itself certify a plausible planar interface."""
    lo=model.body('prop_'+lower).id;up=model.body('prop_'+upper).id
    hits=support(model,data,upper,lower)
    if not hits['upward_contacts'] or hits['min_gap_mm'] is None or not -.8<=hits['min_gap_mm']<=.3:
        raise AlignmentRejected(f'no close native interface {upper}/{lower}: {hits}')
    report=dict(lower=lower,upper=upper,contact=hits)
    if ingredient(lower) not in FLAT or ingredient(upper) not in FLAT:
        report['rule']='curved_requires_pose_validation';return report
    lr=data.xmat[lo].reshape(3,3);ur=data.xmat[up].reshape(3,3)
    angle=float(np.degrees(np.arccos(np.clip(np.dot(lr[:,2],ur[:,2]),-1,1))))
    if angle>3:raise AlignmentRejected(f'flat normals disagree {angle:.3f} deg: {upper}/{lower}')
    lp=collision_cloud(model,data,lo)@lr; upp=collision_cloud(model,data,up)@lr
    top=lp[:,2].max();bottom=upp[:,2].min();gap=float(1000*(bottom-top))
    if not -.8<=gap<=.3:raise AlignmentRejected(f'flat visible/collision plane gap {gap:.3f}mm: {upper}/{lower}')
    face=lp[lp[:,2]>=top-.00025,:2];bottom_face=upp[upp[:,2]<=bottom+.00025,:2]
    try:
        hull=ConvexHull(face);upper_hull=ConvexHull(bottom_face)
    except QhullError as exc:raise AlignmentRejected(f'no broad planar face: {upper}/{lower}') from exc
    center=bottom_face[upper_hull.vertices].mean(axis=0)
    signed=hull.equations[:,:2]@center+hull.equations[:,2]
    if np.max(signed)>.0005:raise AlignmentRejected(f'upper load centre outside supporting face: {upper}/{lower}')
    report.update(rule='flat_face',normal_angle_deg=angle,plane_gap_mm=gap,lower_face_area_mm2=float(hull.volume*1e6),upper_face_area_mm2=float(upper_hull.volume*1e6),load_center_inside=True)
    return report

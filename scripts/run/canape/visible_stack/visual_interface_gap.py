"""Read-only visible vertical gap near native contacts; evaluated at human release only."""
import mujoco,numpy as np,trimesh,re
from scripts.run.canape.collision_geometry import descendants

def triangles(model,data,name):
    body=model.body('prop_'+name).id;children=descendants(model,body);parts=[]
    for g in range(model.ngeom):
        if model.geom_bodyid[g] not in children or model.geom_group[g]!=1 or model.geom_rgba[g,3]==0:continue
        if re.search(r'_(herb|crumb)_\d+$',model.geom(g).name):continue
        typ=model.geom_type[g]
        if typ==mujoco.mjtGeom.mjGEOM_MESH:
            mid=model.geom_dataid[g];v=model.mesh_vert[model.mesh_vertadr[mid]:model.mesh_vertadr[mid]+model.mesh_vertnum[mid]];f=model.mesh_face[model.mesh_faceadr[mid]:model.mesh_faceadr[mid]+model.mesh_facenum[mid]]
        else:
            if typ==mujoco.mjtGeom.mjGEOM_BOX:mesh=trimesh.creation.box(extents=2*model.geom_size[g])
            elif typ==mujoco.mjtGeom.mjGEOM_CYLINDER:mesh=trimesh.creation.cylinder(radius=model.geom_size[g,0],height=2*model.geom_size[g,1],sections=64)
            else:continue
            v,f=mesh.vertices,mesh.faces
        world=v@data.geom_xmat[g].reshape(3,3).T+data.geom_xpos[g];parts.append(world[f])
    if not parts:raise ValueError('no primary visible surface: '+name)
    return np.concatenate(parts)

def ray(t,xy):
    a=t[:,0,:2];b=t[:,1,:2]-a;c=t[:,2,:2]-a;v=xy-a;det=b[:,0]*c[:,1]-b[:,1]*c[:,0];ok=abs(det)>1e-14
    u=np.zeros(len(det));w=u.copy();u[ok]=(v[ok,0]*c[ok,1]-v[ok,1]*c[ok,0])/det[ok];w[ok]=(b[ok,0]*v[ok,1]-b[ok,1]*v[ok,0])/det[ok]
    ok&=(u>=-1e-7)&(w>=-1e-7)&(u+w<=1+1e-7)
    return (t[:,0,2]+u*(t[:,1,2]-t[:,0,2])+w*(t[:,2,2]-t[:,0,2]))[ok]

def measure(model,data,lower,upper):
    ids={int(model.body_rootid[model.body('prop_'+name).id]) for name in (lower,upper)}
    contacts=[c.pos.copy() for c in data.contact[:data.ncon] if {int(model.body_rootid[model.geom_bodyid[g]]) for g in (c.geom1,c.geom2)}==ids]
    if not contacts:raise ValueError('no native interface to inspect')
    lo,up=triangles(model,data,lower),triangles(model,data,upper)
    points=[]
    for p in contacts:
        points.extend(p[:2]+np.array([x,y]) for x in [-.00025,0,.00025] for y in [-.00025,0,.00025])
        for t in (lo,up):
            mesh=trimesh.Trimesh(t.reshape(-1,3),np.arange(t.size//3).reshape(-1,3),process=False)
            nearest,_,_=trimesh.proximity.closest_point_naive(mesh,np.asarray([p]));points.append(nearest[0,:2])
    hits=[]
    for xy in points:
        l=ray(lo,xy);u=ray(up,xy)
        if len(l) and len(u):hits.append(dict(xy=xy.tolist(),gap_m=float(u.min()-l.max())))
    if not hits:raise ValueError('no overlapping visible surfaces near native contacts')
    hit=min(hits,key=lambda r:r['gap_m'])
    return dict(lower=lower,upper=upper,gap_mm=hit['gap_m']*1000,at_xy=hit['xy'],samples=len(hits),method='exact primary visual triangle rays sampled near native contacts; not whole-surface certification')

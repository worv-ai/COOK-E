import json
import numpy as np

class ClearanceAudit:
    """Measure torso/leg skin vertices inside the actual table slab, plus physics contacts.

    This is an intrusion diagnostic, not a general mesh-mesh collision proof.
    """
    def __init__(self, model, data, view, stance_path, out):
        self.m,self.d,self.view=model,data,view
        bounds=json.loads(stance_path.read_text())
        self.lo=np.array(bounds['table_lo']);self.hi=np.array(bounds['table_hi'])
        rm=view.model
        self.parts=[]
        for g in range(rm.ngeom):
            name=rm.geom(g).name or '';body=rm.body(int(rm.geom_bodyid[g])).name or ''
            if not name.startswith('avatar_'):continue
            if not (body.removeprefix('other__')=='base' or 'torso_waist' in body or '_leg_' in body or '_foot_' in body):continue
            mesh=int(rm.geom_dataid[g])
            if mesh<0:continue
            adr=int(rm.mesh_vertadr[mesh]);n=int(rm.mesh_vertnum[mesh])
            self.parts.append((g,body,rm.mesh_vert[adr:adr+n].copy()))
        self.table={g for g in range(model.ngeom) if 'preparation_counter' in model.body(int(model.geom_bodyid[g])).name and '_top' in model.geom(g).name}
        self.body={g for g in range(model.ngeom) if (model.body(int(model.geom_bodyid[g])).name or '').removeprefix('other__')=='base' or any(s in (model.body(int(model.geom_bodyid[g])).name or '') for s in ('torso_waist','_leg_','_foot_'))}
        self.f=(out/'clearance.jsonl').open('w',buffering=1);self.samples=0;self.intrusions=0;self.min_contact=0.;self.next=0.
    def check(self,t):
        for c in self.d.contact[:self.d.ncon]:
            g1,g2=int(c.geom1),int(c.geom2)
            if (g1 in self.table and g2 in self.body) or (g2 in self.table and g1 in self.body):self.min_contact=min(self.min_contact,float(c.dist))
        if t<self.next:return False
        self.next=t+.1;rd=self.view.sync(self.d);hits=[]
        for g,body,points in self.parts:
            world=points@rd.geom_xmat[g].reshape(3,3).T+rd.geom_xpos[g]
            inside=np.all((world>self.lo+.002)&(world<self.hi-.002),axis=1)
            count=int(inside.sum())
            if count:hits.append({'body':body,'vertices_inside_slab':count})
        self.samples+=1;self.intrusions+=bool(hits)
        self.f.write(json.dumps({'t':t,'torso_leg_intrusions':hits,'min_body_table_contact_distance_m':self.min_contact})+'\n')
        return bool(hits)
    def summary(self):
        self.f.close()
        return dict(samples=self.samples,frames_with_torso_leg_intrusion=self.intrusions,min_body_table_contact_distance_m=self.min_contact,method='torso/leg avatar vertices inside table AABB with 2mm tolerance, sampled every 0.1 simulation second; physical contacts every control tick',scope='does not prove absence of all limb/actor collisions')

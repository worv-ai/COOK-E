"""Future toppings must reserve space without actor or world side effects."""
from types import SimpleNamespace
import numpy as np
import pytest
from scripts.run.canape.visible_stack import flat_plate_targets as target


def fixture(monkeypatch, angle=0., shift=(0.,0.,0.)):
    names=['prop_feta_h_1','prop_shrimp_h_1','prop_lemon_h_1']
    model=SimpleNamespace(nbody=3,body=lambda key:SimpleNamespace(id=names.index(key) if isinstance(key,str) else key,name=key if isinstance(key,str) else names[key]))
    c,s=np.cos(angle),np.sin(angle);r=np.array([[c,-s,0],[s,c,0],[0,0,1.]])
    data=SimpleNamespace(xpos=np.tile(shift,(3,1)),xmat=np.tile(r.reshape(9),(3,1)))
    sizes=[(.02,.02,.004),(.027,.027,.009),(.023,.009,.012)]
    def cloud(index):
        x,y,z=sizes[index]
        local=np.array([(a,b,h) for a in (-x,x) for b in (-y,y) for h in (-z,z)])
        return local@r.T+data.xpos[index]
    monkeypatch.setattr(target,'triangles',lambda m,d,name:cloud(names.index('prop_'+name)))
    monkeypatch.setattr(target,'collision_cloud',lambda m,d,b:cloud(b))
    return model,data


def test_envelope_uses_local_recipe_pose_not_where_inventory_is_stored(monkeypatch):
    base=np.array([[-.025,-.025],[.025,-.025],[.025,.025],[-.025,.025]])
    m,d=fixture(monkeypatch);a=target.recipe_envelope(m,d,'cucumber_h_1',base)
    m,d=fixture(monkeypatch,.7,(.8,-.4,1.1));before=d.xpos.copy();b=target.recipe_envelope(m,d,'cucumber_h_1',base)
    np.testing.assert_allclose(a,b,atol=1e-8)
    np.testing.assert_array_equal(before,d.xpos)
    assert target.separation(base,base+[0,.051])>0
    assert target.separation(a,a+[0,.051])<0


def test_cracker_and_robot_paths_are_not_given_cucumber_reservations():
    base=np.zeros((4,2))
    assert target.recipe_envelope(None,None,'cracker_h_1',base) is base
    with pytest.raises(ValueError,match='human motion proposals only'):
        target.proposals(None,None,actor='robot',plate='plate_2',item='cucumber_h_1',occupied=[],preferred=[0,0])

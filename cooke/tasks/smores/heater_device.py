"""Photo-derived Grill exterior; the base collision/site/plate/rack contract is unchanged.

All dimensions are metres. Local +y points to the rear neck; the single dial
faces -y. Meshes are deterministic inline MJCF, with no external asset loading.
The unchanged conservative collision envelopes are transparent group 3; render
and optical ray queries must select groups 0,1,2 and exclude group 3.
"""
from __future__ import annotations
import math
import xml.etree.ElementTree as ET
from . import assets as base
from .roast_scene import _numbers

SILVER = (.53, .55, .57, 1)
DARK = (.075, .078, .08, 1)
VIS = dict(contype='0', conaffinity='0', mass='0', group='1')


def _surface(root, b, body, name, rows, color=SILVER, material=None, wrap=True):
    """Triangulated row surface (explicit faces preserve concave visual detail)."""
    n, m = len(rows), len(rows[0])
    faces = []
    for j in range(n - 1):
        for i in range(m if wrap else m - 1):
            k = (i + 1) % m
            a, c, d, e = j*m+i, j*m+k, (j+1)*m+k, (j+1)*m+i
            faces.extend(((a,c,d),(a,d,e)))
    asset = root.find('asset')
    meshname = b.prefix + name + '_mesh'
    ET.SubElement(asset, 'mesh', name=meshname,
                  vertex=_numbers([v for row in rows for p in row for v in p]),
                  face=' '.join(str(i) for f in faces for i in f))
    attrs = dict(name=b.prefix+name, type='mesh', mesh=meshname,
                 rgba=_numbers(color), **VIS)
    if material:
        attrs['material'] = material
    ET.SubElement(body, 'geom', **attrs)


def _lathe(root,b,body,name,profile,flutes=0,amplitude=0,color=SILVER,material=None):
    rows = []
    for radius,z,weight in profile:
        row=[]
        for k in range(240):
            a=2*math.pi*k/240
            r=radius+amplitude*weight*math.cos(flutes*a)
            row.append((r*math.cos(a),r*math.sin(a),z))
        rows.append(row)
    _surface(root,b,body,name,rows,color,material)


def add_grill(root,b,parent,Z,P,R,pos_world):
    """Drop-in base builder: retain physics verbatim, replace only device visuals."""
    body,g=base.add_grill(root,b,parent,Z,P,R,pos_world)
    for geom in list(body.findall('geom')):
        name=geom.get('name','').removeprefix(b.prefix)
        if any(t in name for t in ('_plate_', '_rack_', '_lamp_')):
            continue
        if geom.get('contype') == '0' and geom.get('conaffinity') == '0':
            body.remove(geom)
        else:
            geom.set('rgba','0 0 0 0')
            geom.set('group','3')
    chrome=base._material(root,b.prefix+'grill_device_metal',specular='.75',shininess='.55')
    def geom(name,kind,size,pos=(0,0,0),color=SILVER,**kwargs):
        return b.geom(body,'grill_visual_'+name,kind,size,pos,color,material=chrome,**VIS,**kwargs)
    hr,rim,dome=g['head_radius'],Z['head_rim_z_m'],Z['dome_top_z_m']
    h=dome-rim
    _lathe(root,b,body,'grill_visual_head_shell',[
        (hr-.003,rim,0),(hr,rim+.002,0),(hr,rim+.006,.2),
        (hr-.001,rim+h*.36,1),(hr-.006,rim+h*.61,1),
        (hr-.016,rim+h*.71,.6),(hr-.028,rim+h*.74,0),
        (hr*.68,rim+h*.78,0),(hr*.63,rim+h*.93,0),
        (hr*.57,dome,0),(.001,dome+.001,0),
        (.001,rim+.001,0),
        (hr-.003,rim,0)],24,.0024,material=chrome)
    for k in range(24):
        a=2*math.pi*(k+.5)/24
        r=hr-.003
        geom(f'head_vent_{k}','capsule',[.0011],color=DARK,
             fromto=_numbers([r*math.cos(a),r*math.sin(a),rim+h*.31,
                              (hr-.010)*math.cos(a),(hr-.010)*math.sin(a),rim+h*.63]))
    for k in range(12):
        a=2*math.pi*k/12
        geom(f'head_crown_vent_{k}','capsule',[.001],color=DARK,
             fromto=_numbers([hr*.68*math.cos(a),hr*.68*math.sin(a),rim+h*.79,
                              hr*.59*math.cos(a),hr*.59*math.sin(a),rim+h*.97]))
    kz0,kz1=Z['knob_box_z_m']; ky0,ky1=Z['knob_box_y_m']
    front=-hr-.010; back=-hr+.022
    outline=[(-.032,kz0),(.032,kz0),(.030,kz0+.025)]
    outline += [(.030*math.cos(a),kz0+.025+.032*math.sin(a))
                for a in [math.pi*i/24 for i in range(25)]]
    outline += [(-.032,kz0)]
    rows=[[(x,y,z) for x,z in outline] for y in (back,front)]
    rows=[[(0,back,kz0+.027)]*len(outline)]+rows+[[(0,front,kz0+.027)]*len(outline)]
    _surface(root,b,body,'grill_visual_knob_housing',rows,material=chrome)
    q=_numbers(base._rx(math.pi/2)); cz=kz0+.030
    geom('knob_bezel','cylinder',[.020,.0014],[0,front-.001,cz],quat=q)
    geom('knob_single_dial','cylinder',[.016,.010],[0,front-.011,cz],color=(.29,.30,.31,1),quat=q)
    geom('knob_grip','ellipsoid',[.012,.008,.014],[0,front-.021,cz+.003])
    geom('knob_indicator','box',[.0008,.0004,.004],[0,front-.029,cz+.008],color=(.85,.85,.84,1))
    for k in range(7):
        a=math.pi*.12+math.pi*.76*k/6
        geom(f'knob_scale_{k}','capsule',[.00055],color=(.85,.85,.84,1),
             fromto=_numbers([.023*math.cos(a),front-.0018,cz+.023*math.sin(a),
                              .025*math.cos(a),front-.0018,cz+.025*math.sin(a)]))
    geom('badge','box',[.018,.0005,.003],[0,front-.001,kz0+.006],color=(.67,.68,.69,1))
    pc=Z['foot_pad_centre_m']; dist=pc*math.sqrt(2)
    for sx in (-1,1):
        for sy in (-1,1):
            ux,uy=sx/math.sqrt(2),sy/math.sqrt(2)
            rows=[]
            stations=36
            for i in range(stations+1):
                t=i/stations; d=.065+(dist-.065)*t
                z=.010+(Z['leg_arch_top_z_m']-.010)*math.cos(t*math.pi/2)**.70
                width=.032+.008*t
                rows.append([(ux*d-uy*w,uy*d+ux*w,z+dz)
                             for w,dz in ((-width,0),(width,0),(width,-.004),(-width,-.004))])
            rows=[[(sum(p[0] for p in rows[0])/4,sum(p[1] for p in rows[0])/4,sum(p[2] for p in rows[0])/4)]*4]+rows
            rows += [[(sx*pc,sy*pc,.008)]*4]
            _surface(root,b,body,f'grill_visual_foot_{sx}_{sy}',rows,material=chrome)
            geom(f'foot_pad_{sx}_{sy}','box',[.010,.036,.003],[sx*pc,sy*pc,.004],color=DARK,
                 quat=_numbers(base._yaw(math.degrees(math.atan2(sy,sx)))))
    z0,z1=Z['body_z_m']; br=Z['body_diameter_m']/2
    geom('base','cylinder',[br,(z1-z0)/2],[0,0,(z0+z1)/2],color=DARK)
    _lathe(root,b,body,'grill_visual_pan_support',[(br+.020,z1,0),(br+.022,z1+.004,0),
         (br+.022,Z['seat_z_m']-.002,0),(br+.017,Z['seat_z_m']-.002,0),
         (br+.017,z1,0),(br+.020,z1,0)],material=chrome)
    geom('drawer','box',[.048,.025,.014],[0,-.073,.030],color=DARK)
    geom('drawer_pull','box',[.025,.005,.008],[0,-.102,.024],color=DARK)
    points=[(0,y,z) for y,z in Z['neck_polyline_yz_m']]
    for _ in range(3):
        smooth=[points[0]]
        for a,c in zip(points,points[1:]):
            smooth.extend([tuple(.75*x+.25*y for x,y in zip(a,c)),tuple(.25*x+.75*y for x,y in zip(a,c))])
        points=smooth+[points[-1]]
    for i,(a,c) in enumerate(zip(points,points[1:])):
        geom(f'neck_{i}','capsule',[Z['neck_diameter_m']/2],fromto=_numbers([*a,*c]))
    _,ny,nz=points[-1]
    geom('neck_swivel','ellipsoid',[.018,.024,.014],[0,ny,nz])
    geom('neck_pivot','cylinder',[.008,.002],[0,ny,nz+.016])
    return body,g

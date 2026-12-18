
const W=1536, H=1024, eye=1640, PI=Math.PI;
const clamp=(n,a=0,b=1)=>Math.max(a,Math.min(b,n));
const smooth=(a,b,n)=>{const x=clamp((n-a)/(b-a));return x*x*(3-2*x)};
const mix=(a,b,t)=>a+(b-a)*t;
const project=(u,y,z=0)=>[(u-W/2)*(1-z/eye),(H/2-y)*(1-z/eye),z];
const sub=(a,b)=>[a[0]-b[0],a[1]-b[1],a[2]-b[2]];
const VER='?v=20261203gl';

const I4=()=>{const m=new Float32Array(16);m[0]=m[5]=m[10]=m[15]=1;return m};
function mul(a,b){const o=new Float32Array(16);for(let c=0;c<4;c++)for(let r=0;r<4;r++)o[c*4+r]=a[r]*b[c*4]+a[4+r]*b[c*4+1]+a[8+r]*b[c*4+2]+a[12+r]*b[c*4+3];return o}
function local(p,r){
  const [x,y,z]=r,a=Math.cos(x),b=Math.sin(x),c=Math.cos(y),d=Math.sin(y),e=Math.cos(z),f=Math.sin(z);
  const ae=a*e,af=a*f,be=b*e,bf=b*f;
  return new Float32Array([c*e,af+be*d,bf-ae*d,0, -c*f,ae-bf*d,be+af*d,0, d,-b*c,a*c,0, p[0],p[1],p[2],1]);
}

function batch(){return {p:[],t:[],n:[],i:[]}}
function addTri(B,pts,uvs,nrm,idx){const o=B.p.length/3;for(const q of pts)B.p.push(q[0],q[1],q[2]);if(uvs)for(const u of uvs)B.t.push(u[0],u[1]);if(nrm)for(const n of nrm)B.n.push(n[0],n[1],n[2]);for(const k of idx)B.i.push(o+k)}
const puv=(u,y)=>[u/W,1-y/H];
function photoQuad(B,c,origin){addTri(B,c.map(([u,y,z=0])=>origin?sub(project(u,y,z),origin):project(u,y,z)),c.map(([u,y])=>puv(u,y)),null,[0,1,2,0,2,3])}
const rect=(B,x1,y1,x2,y2,z,o)=>photoQuad(B,[[x1,y1,z],[x1,y2,z],[x2,y2,z],[x2,y1,z]],o);
function photoFan(B,centre,ring,z,origin,closed=false){
  const pts=[centre,...ring],idx=[];for(let k=1;k<ring.length;k++)idx.push(0,k,k+1);if(closed)idx.push(0,ring.length,1);
  addTri(B,pts.map(([u,y])=>sub(project(u,y,z),origin||[0,0,0])),pts.map(([u,y])=>puv(u,y)),null,idx);
}
function arc(cx,cy,r,a0,a1,n=24){const o=[];for(let k=0;k<=n;k++){const a=mix(a0,a1,k/n);o.push([cx+r*Math.cos(a),cy-r*Math.sin(a)])}return o}
function roundTop(l,t,r,b,rad){return [[l,b],...arc(l+rad,t+rad,rad,PI,PI/2),...arc(r-rad,t+rad,rad,PI/2,0),[r,b]]}
function box(B,w,h,d,x,y,z){
  const X=w/2,Y=h/2,Z=d/2,F=[[[1,0,0],[[X,-Y,Z],[X,-Y,-Z],[X,Y,-Z],[X,Y,Z]]],[[-1,0,0],[[-X,-Y,-Z],[-X,-Y,Z],[-X,Y,Z],[-X,Y,-Z]]],[[0,1,0],[[-X,Y,Z],[X,Y,Z],[X,Y,-Z],[-X,Y,-Z]]],[[0,-1,0],[[-X,-Y,-Z],[X,-Y,-Z],[X,-Y,Z],[-X,-Y,Z]]],[[0,0,1],[[-X,-Y,Z],[X,-Y,Z],[X,Y,Z],[-X,Y,Z]]],[[0,0,-1],[[X,-Y,-Z],[-X,-Y,-Z],[-X,Y,-Z],[X,Y,-Z]]]];
  for(const [n,q] of F)addTri(B,q.map(p=>[p[0]+x,p[1]+y,p[2]+z]),null,[n,n,n,n],[0,1,2,0,2,3]);
}
function rod(B,a,b,r,seg=16){
  const d=sub(b,a),L=Math.hypot(...d),ax=d.map(v=>v/L);
  let u=Math.abs(ax[1])<.99?[0,1,0]:[1,0,0];
  const e1=norm(cross(ax,u)),e2=cross(e1,ax);
  const at=(k,s)=>{const t=2*PI*k/seg,c=Math.cos(t)*r,sn=Math.sin(t)*r;return [s[0]+e1[0]*c+e2[0]*sn,s[1]+e1[1]*c+e2[1]*sn,s[2]+e1[2]*c+e2[2]*sn]};
  for(let k=0;k<seg;k++){
    const t0=2*PI*k/seg,t1=2*PI*(k+1)/seg,n0=[e1[0]*Math.cos(t0)+e2[0]*Math.sin(t0),e1[1]*Math.cos(t0)+e2[1]*Math.sin(t0),e1[2]*Math.cos(t0)+e2[2]*Math.sin(t0)],n1=[e1[0]*Math.cos(t1)+e2[0]*Math.sin(t1),e1[1]*Math.cos(t1)+e2[1]*Math.sin(t1),e1[2]*Math.cos(t1)+e2[2]*Math.sin(t1)];
    addTri(B,[at(k,a),at(k+1,a),at(k+1,b),at(k,b)],null,[n0,n1,n1,n0],[0,1,2,0,2,3]);
    const na=ax.map(v=>-v);addTri(B,[a,at(k+1,a),at(k,a)],null,[na,na,na],[0,1,2]);addTri(B,[b,at(k,b),at(k+1,b)],null,[ax,ax,ax],[0,1,2]);
  }
}
function cross(a,b){return [a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]]}
function norm(a){const l=Math.hypot(...a)||1;return a.map(v=>v/l)}
function lathe(B,prof,seg=32,y0=0){
  for(let k=0;k<seg;k++){
    const t0=2*PI*k/seg,t1=2*PI*(k+1)/seg;
    for(let j=0;j<prof.length-1;j++){
      const [r0,h0]=prof[j],[r1,h1]=prof[j+1],dn=norm([h1-h0,-(r1-r0)]);
      const P=(r,h,t)=>[r*Math.sin(t),h+y0,r*Math.cos(t)],N=t=>[dn[0]*Math.sin(t),dn[1],dn[0]*Math.cos(t)];
      addTri(B,[P(r0,h0,t0),P(r0,h0,t1),P(r1,h1,t1),P(r1,h1,t0)],null,[N(t0),N(t1),N(t1),N(t0)],[0,1,2,0,2,3]);
    }
  }
}
function sphere(B,r,c){for(let i=0;i<8;i++)for(let k=0;k<12;k++){const P=(a,b)=>{const n=[Math.sin(a)*Math.sin(b),Math.cos(a),Math.sin(a)*Math.cos(b)];return [n,[c[0]+r*n[0],c[1]+r*n[1],c[2]+r*n[2]]]};const q=[P(PI*i/8,2*PI*k/12),P(PI*i/8,2*PI*(k+1)/12),P(PI*(i+1)/8,2*PI*(k+1)/12),P(PI*(i+1)/8,2*PI*k/12)];addTri(B,q.map(x=>x[1]),null,q.map(x=>x[0]),[0,2,1,0,3,2])}}
function plane(B,w,h,z=0,flip=false){const X=w/2,Y=h/2;const p=flip?[[X,Y,z],[X,-Y,z],[-X,-Y,z],[-X,Y,z]]:[[-X,Y,z],[-X,-Y,z],[X,-Y,z],[X,Y,z]];addTri(B,p,[[0,1],[0,0],[1,0],[1,1]],null,[0,1,2,0,2,3])}
function hit(poly,p,d){let best=Infinity,out=null;for(let k=0;k<poly.length;k++){const a=poly[k],b=poly[(k+1)%poly.length],e=[b[0]-a[0],b[1]-a[1]],den=d[0]*e[1]-d[1]*e[0];if(Math.abs(den)<1e-9)continue;const w=[a[0]-p[0],a[1]-p[1]],t=(w[0]*e[1]-w[1]*e[0])/den,s=(w[0]*d[1]-w[1]*d[0])/den;if(t>1e-6&&s>=-1e-6&&s<=1+1e-6&&t<best){best=t;out=[p[0]+d[0]*t,p[1]+d[1]*t]}}return out}

function canvas2d(w,h,draw){const c=document.createElement('canvas');c.width=w;c.height=h;draw(c.getContext('2d'),w,h);return c}
const SIGN='"CK Sign", "Google Sans Flex", Arial, sans-serif';
const signArt=(word,front)=>canvas2d(540,222,(ctx,w,h)=>{
  const fg=front?'#fcf6f0':'#5b4031',bg=front?'#5b4031':'#eeebe5';
  ctx.fillStyle=bg;ctx.fillRect(0,0,w,h);ctx.strokeStyle=fg;ctx.globalAlpha=.65;ctx.lineWidth=3;ctx.strokeRect(17,16,w-34,h-32);
  ctx.globalAlpha=1;ctx.fillStyle=fg;ctx.textAlign='center';ctx.textBaseline='middle';
  ctx.font='400 32px '+SIGN;ctx.fillText(front?'Sorry, we’re':'Come in, we’re',w/2,69);
  ctx.font='500 88px '+SIGN;ctx.fillText(word,w/2,150);
  for(const x of [24,w-24]){ctx.beginPath();ctx.arc(x,26,4.5,0,2*PI);ctx.fillStyle='#cdbfb3';ctx.fill()}
});
const chalkArt=()=>canvas2d(512,780,(ctx,w)=>{
  ctx.textAlign='center';ctx.fillStyle='#fcf6f0';ctx.font='500 50px '+SIGN;ctx.fillText('Today’s menu',w/2,106);
  ctx.fillRect(116,137,w-232,2);ctx.font='400 42px '+SIGN;
  ['Sandwich','Canapé','Fruit Skewer','S’mores'].forEach((s,i)=>ctx.fillText(s,w/2,218+i*73));
  ctx.fillRect(174,496,w-348,2);ctx.font='500 32px '+SIGN;ctx.fillText('To do',w/2,561);ctx.font='400 40px '+SIGN;ctx.fillText('Cleanup',w/2,621);
});
const glowArt=()=>canvas2d(128,128,(g,w,h)=>{const gr=g.createRadialGradient(w/2,h/2,0,w/2,h/2,w/2);gr.addColorStop(0,'rgba(252,246,240,.98)');gr.addColorStop(.2,'rgba(235,232,226,.63)');gr.addColorStop(1,'rgba(217,215,210,0)');g.fillStyle=gr;g.fillRect(0,0,w,h)});

const VS=`#version 300 es
layout(location=0) in vec3 p;layout(location=1) in vec2 t;layout(location=2) in vec3 n;
uniform mat4 M,VP;out vec2 vt;out vec3 vn,vw;
void main(){vec4 w=M*vec4(p,1.);vw=w.xyz;vt=t;vn=mat3(M)*n;gl_Position=VP*w;}`;
const FS=`#version 300 es
precision highp float;in vec2 vt;in vec3 vn,vw;out vec4 o;
uniform int mode;uniform sampler2D map;uniform vec4 col;uniform vec3 cam;uniform vec2 mr;
uniform vec2 poly[8];
vec3 enc(vec3 c){return mix(c*12.92,1.055*pow(c,vec3(1./2.4))-.055,step(.0031308,c));}
vec3 dec(vec3 c){return mix(c/12.92,pow((c+.055)/1.055,vec3(2.4)),step(.04045,c));}
bool inside(vec2 q){bool s=false;for(int i=0,j=7;i<8;j=i++){vec2 a=poly[i],b=poly[j];if(((a.y>q.y)!=(b.y>q.y))&&(q.x<(b.x-a.x)*(q.y-a.y)/(b.y-a.y)+a.x))s=!s;}return s;}
void main(){
  if(mode==0){o=vec4(enc(texture(map,vt).rgb),1.);}                              // photograph (sRGB texture, decoded on sampling)
  else if(mode==1){vec2 q=vec2(vt.x*${W}.,(1.-vt.y)*${H}.);if(!inside(q))discard;o=vec4(enc(texture(map,vt).rgb),1.);} // sandwich board cut-out
  else if(mode==2){vec4 c=texture(map,vt);o=vec4(enc(c.rgb),c.a*col.a);}        // chalk text, glow: texture alpha times opacity
  else if(mode==3){o=col;}                                                        // tint (glass, glint, door shadow)
  else {                                                                          // lit parts, after three.js MeshStandardMaterial
    vec3 N=normalize(vn);if(!gl_FrontFacing)N=-N;vec3 V=normalize(cam-vw),L=normalize(vec3(-450.,830.,850.));
    vec3 base=dec(col.rgb);float metal=mr.x,rough=mr.y;vec3 diff=base*(1.-metal),spec=mix(vec3(.04),base,metal);
    float nl=max(dot(N,L),0.),nv=max(dot(N,V),1e-3);vec3 hemi=mix(vec3(.258,.188,.141),vec3(.973,.922,.871),.5*N.y+.5);
    // environment: the scene's cube (warm wall above the horizon, dark paving below), blurred by roughness
    vec3 R=reflect(-V,N);
    #define ENV(y,b) mix(mix(vec3(.26,.19,.14),vec3(.024,.017,.013),clamp(-(y),0.,1.)),mix(vec3(.84,.78,.72),vec3(.61,.52,.45),clamp(y,0.,1.)),smoothstep(-(b),(b),y))
    vec3 envS=ENV(R.y,.05+.45*rough),envD=ENV(N.y*.6,.6);
    // the two light "windows" painted on the cube's +x and +z faces (sampled with x flipped, as three.js does)
    vec3 s=vec3(-R.x,R.y,R.z);float e=.06+.25*rough,win=0.;
    if(s.x>abs(s.y)&&s.x>abs(s.z)){vec2 uv=vec2(-s.z,-s.y)/s.x*.5+.5;win=smoothstep(.094-e,.094+e,uv.x)*smoothstep(.49+e,.49-e,uv.x)*smoothstep(.14-e,.14+e,uv.y)*smoothstep(.7+e,.7-e,uv.y);}
    if(s.z>abs(s.y)&&s.z>abs(s.x)){vec2 uv=vec2(s.x,-s.y)/s.z*.5+.5;win=max(win,smoothstep(.094-e,.094+e,uv.x)*smoothstep(.49+e,.49-e,uv.x)*smoothstep(.14-e,.14+e,uv.y)*smoothstep(.7+e,.7-e,uv.y));}
    envS=mix(envS,vec3(.973,.922,.871),win*(1.-.5*rough));
    // split-sum approximation of the environment reflection (three.js DFGApprox)
    vec4 r=rough*vec4(-1.,-.0275,-.572,.022)+vec4(1.,.0425,1.04,-.04);float a=min(r.x*r.x,exp2(-9.28*nv))*r.x+r.y;vec2 ab=vec2(-1.04,1.04)*a+r.zw;
    vec3 Fs=spec*ab.x+ab.y;
    vec3 Hh=normalize(L+V);float sh=pow(max(dot(N,Hh),0.),mix(90.,6.,rough))*(1.-rough);
    vec3 c=diff*(1.-Fs)*((1.25*nl+1.7*hemi)/3.14159+.7*envD)+Fs*envS*.7+spec*1.25*nl*sh;
    o=vec4(enc(c),1.);
  }
}`;

export async function createEntrance(canvas,assets={},signal,opts={}){
  const dprHint=window.devicePixelRatio||1;
  const gl=canvas.getContext('webgl2',{alpha:true,antialias:dprHint<1.5,powerPreference:'low-power',depth:true,stencil:false});
  if(!gl)throw new Error('WebGL 2 unavailable');
  let disposed=false;const res=[];
  const release=()=>{if(disposed)return;disposed=true;for(const [k,o] of res)gl[k](o);gl.getExtension('WEBGL_lose_context')?.loseContext()};
  if(signal?.aborted){release();throw new DOMException('Aborted','AbortError')}
  signal?.addEventListener('abort',release,{once:true});
  const abortIf=()=>{if(disposed)throw new DOMException('Aborted','AbortError')};

  const img=src=>new Promise((ok,no)=>{const i=new Image();i.decoding='async';i.onload=()=>ok(i);i.onerror=no;i.src=src});
  const url=k=>new URL('./assets/'+k+VER,import.meta.url).href;
  const full=assets.facade?img(assets.facade):img(url('facade.avif')).catch(()=>img(url('facade.webp')));
  let fullImg=null;full.then(i=>{fullImg=i},()=>{});
  const first=opts.span?full:Promise.race([full,img(url('facade-sm.webp')).catch(()=>full)]);
  const fonts=document.fonts?Promise.allSettled([400,500].map(w=>document.fonts.load(w+' 32px "CK Sign"'))):Promise.resolve();
  let photoImg;try{[photoImg]=await Promise.all([first,fonts])}catch(e){release();throw e}
  abortIf();

  const aniso=gl.getExtension('EXT_texture_filter_anisotropic');
  const tex=(src,srgb=true)=>{const t=gl.createTexture();res.push(['deleteTexture',t]);gl.bindTexture(gl.TEXTURE_2D,t);gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL,true);
    gl.texImage2D(gl.TEXTURE_2D,0,srgb?gl.SRGB8_ALPHA8:gl.RGBA8,gl.RGBA,gl.UNSIGNED_BYTE,src);gl.generateMipmap(gl.TEXTURE_2D);
    gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_MIN_FILTER,gl.LINEAR_MIPMAP_LINEAR);gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_WRAP_S,gl.CLAMP_TO_EDGE);gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_WRAP_T,gl.CLAMP_TO_EDGE);
    if(aniso)gl.texParameterf(gl.TEXTURE_2D,aniso.TEXTURE_MAX_ANISOTROPY_EXT,Math.min(6,gl.getParameter(aniso.MAX_TEXTURE_MAX_ANISOTROPY_EXT)));return t};
  let photo=tex(photoImg);
  if(photoImg!==fullImg)full.then(i=>{if(disposed)return;const old=photo;photo=tex(i);gl.deleteTexture(old)},()=>{});
  const T={photo:()=>photo,front:tex(signArt('CLOSED',true)),back:tex(signArt('OPEN',false)),chalk:tex(chalkArt()),glow:tex(glowArt())};

  const sh=(type,src)=>{const s=gl.createShader(type);gl.shaderSource(s,src);gl.compileShader(s);if(!gl.getShaderParameter(s,gl.COMPILE_STATUS))throw new Error(gl.getShaderInfoLog(s));return s};
  const prog=gl.createProgram();gl.attachShader(prog,sh(gl.VERTEX_SHADER,VS));gl.attachShader(prog,sh(gl.FRAGMENT_SHADER,FS));gl.linkProgram(prog);
  if(!gl.getProgramParameter(prog,gl.LINK_STATUS))throw new Error(gl.getProgramInfoLog(prog));res.push(['deleteProgram',prog]);
  const U={};for(const k of ['M','VP','mode','map','col','cam','mr','poly'])U[k]=gl.getUniformLocation(prog,k);

  const nodes=[];const node=(parent,p=[0,0,0])=>{const n={parent,p:[...p],r:[0,0,0],m:I4()};nodes.push(n);return n};
  const root=node(null);
  const draws=[];
  const draw=(n,B,mat)=>{const vao=gl.createVertexArray();gl.bindVertexArray(vao);res.push(['deleteVertexArray',vao]);
    const buf=(loc,data,size)=>{if(!data.length){gl.disableVertexAttribArray(loc);return}const b=gl.createBuffer();res.push(['deleteBuffer',b]);gl.bindBuffer(gl.ARRAY_BUFFER,b);gl.bufferData(gl.ARRAY_BUFFER,new Float32Array(data),gl.STATIC_DRAW);gl.enableVertexAttribArray(loc);gl.vertexAttribPointer(loc,size,gl.FLOAT,false,0,0)};
    buf(0,B.p,3);buf(1,B.t,2);buf(2,B.n,3);if(!B.t.length)gl.vertexAttrib2f(1,0,0);if(!B.n.length)gl.vertexAttrib3f(2,0,0,1);
    const e=gl.createBuffer();res.push(['deleteBuffer',e]);gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER,e);gl.bufferData(gl.ELEMENT_ARRAY_BUFFER,new Uint32Array(B.i),gl.STATIC_DRAW);
    gl.bindVertexArray(null);const d={n,vao,count:B.i.length,...mat};draws.push(d);return d};
  const hex=(h,a=1)=>[(h>>16&255)/255,(h>>8&255)/255,(h&255)/255,a];

  const left=585,right=942,top=228,bottom=945,radius=47,floorLine=953;
  const P=batch();
  rect(P,0,0,W,top,0);rect(P,0,top,left,bottom,0);rect(P,right,top,W,bottom,0);rect(P,0,bottom,W,floorLine,0);
  photoFan(P,[left,top],arc(left+radius,top+radius,radius,PI/2,PI),0);
  photoFan(P,[right,top],arc(right-radius,top+radius,radius,0,PI/2),0);
  const floorDepth=y=>eye*(1-(floorLine-H/2)/(y-H/2));
  for(let y=floorLine;y<H;y+=2){const e=Math.min(y+2,H);photoQuad(P,[[0,y,floorDepth(y)],[0,e,floorDepth(e)],[W,e,floorDepth(e)],[W,y,floorDepth(y)]])}
  const strip=72;for(const side of [-1,1]){const edge=side<0?0:W;for(let k=0;k<Math.ceil(W/strip);k++){const x=edge+side*k*strip,nx=x+side*strip,u=(edge-(k%2)*side*strip)/W,ue=(edge-((k+1)%2)*side*strip)/W;
    addTri(P,[project(x,0),project(x,H),project(nx,H),project(nx,0)],[[u,1],[u,0],[ue,0],[ue,1]],null,[0,1,2,0,2,3])}}
  photoQuad(P,[[540,49,3],[504,136,94],[1032,136,94],[999,49,3]]);
  const sc=7,segs=sc*12,hem=t=>167+38*Math.pow(Math.abs(Math.sin(t*sc*PI)),.57);
  for(let k=0;k<segs;k++){const a=k/segs,b=(k+1)/segs;photoQuad(P,[[mix(504,1032,a),136,94],[mix(509,1033,a),hem(a),104],[mix(509,1033,b),hem(b),104],[mix(504,1032,b),136,94]])}
  draw(root,P,{mode:0,map:'photo'});
  const boardZ=y=>60+60.6*(y-678)/310;
  const S=batch();photoQuad(S,[[1100,672,boardZ(672)],[1100,994,boardZ(994)],[1340,994,boardZ(994)],[1340,672,boardZ(672)]]);
  draw(root,S,{mode:1,map:'photo'});
  const standPoly=new Float32Array([[1110,677],[1315,677],[1334,989],[1310,989],[1309,951],[1142,951],[1142,989],[1115,989]].flat());
  const C=batch();addTri(C,[[1128,697],[1136,926],[1311,925],[1298,697]].map(([x,y])=>project(x,y,boardZ(y)+.7)),[[0,1],[0,0],[1,0],[1,1]],null,[0,1,2,0,2,3]);
  const chalkDraw=draw(root,C,{mode:2,map:'chalk',col:[1,1,1,1],blend:'normal'});
  const J=batch();for(const x of [left-W/2-5,right-W/2+5])box(J,10,bottom-top,128,x,H/2-(top+bottom)/2,-69);box(J,right-left+8,12,131,(left+right)/2-W/2,H/2-top+6,-72);
  draw(root,J,{mode:4,col:hex(0x5b4031),mr:[0,.77]});

  const hinge=project(left,bottom,2),door=node(root,hinge);
  const front=3.2,glassZ=3.6,depth=13;
  const outer=roundTop(left,top,right,bottom,radius),win=roundTop(624,266,903,672,32);
  const D=batch(),Wd=batch();
  const ctr=[763,470];const angles=[...outer,...win].map(([u,y])=>Math.atan2(y-ctr[1],u-ctr[0])).sort((a,b)=>a-b);
  const ring=angles.map(a=>{const d=[Math.cos(a),Math.sin(a)];return [hit(outer,ctr,d),hit(win,ctr,d)]});
  for(const z of [front,front-depth]){const pts=[],uvs=[],idx=[];ring.forEach(([o,i])=>{for(const q of [o,i]){const pp=project(q[0],q[1],front);pts.push(sub([pp[0],pp[1],z],hinge));uvs.push(puv(q[0],q[1]))}});
    for(let k=0;k<ring.length;k++){const a=2*k,b=2*((k+1)%ring.length);idx.push(a,b,a+1,a+1,b,b+1)}addTri(D,pts,uvs,null,idx)}
  const walls=(poly,inward)=>{for(let k=0;k<poly.length;k++){const a=poly[k],b=poly[(k+1)%poly.length];if(Math.hypot(b[0]-a[0],b[1]-a[1])<1e-6)continue;
    const pa=project(a[0],a[1],front),pb=project(b[0],b[1],front);let n=norm([pb[1]-pa[1],-(pb[0]-pa[0]),0]);
    const mid=[(pa[0]+pb[0])/2,(pa[1]+pb[1])/2],c=project(ctr[0],ctr[1],front),toC=[c[0]-mid[0],c[1]-mid[1]];if((n[0]*toC[0]+n[1]*toC[1]>0)!==inward)n=n.map(v=>-v);
    addTri(Wd,[[pa[0],pa[1],front],[pb[0],pb[1],front],[pb[0],pb[1],front-depth],[pa[0],pa[1],front-depth]].map(q=>sub(q,hinge)),null,[n,n,n,n],[0,1,2,0,2,3])}};
  walls(outer,false);walls(win,true);
  draw(door,D,{mode:0,map:'photo'});draw(door,Wd,{mode:4,col:hex(0x9a3420),mr:[0,.52]});
  const G=batch();photoFan(G,ctr,win,glassZ,hinge,true);const glass=draw(door,G,{mode:3,col:hex(0x3b3a31,.3),blend:'normal',order:1});
  const G2=batch();photoFan(G2,ctr,win,glassZ+.3,hinge,true);const glint=draw(door,G2,{mode:3,col:[.93,.9,.87,.07],blend:'normal',order:2});
  const handle=node(door,sub(project(922,657,10),hinge)),brass={mode:4,col:hex(0x8b786a),mr:[.52,.42]};
  const Hd=batch();box(Hd,13,42,4,0,0,1);for(const y of [-16,16])rod(Hd,[0,y,2],[0,y,4],1.7);draw(handle,Hd,brass);
  const lever=node(handle,[0,4,0]);const Lv=batch();rod(Lv,[0,0,2],[0,0,18],4,28);rod(Lv,[0,0,16],[-35,0,16],3.8,28);draw(lever,Lv,brass);
  const nail=sub(project(763,321,10),hinge);const Nl=batch();rod(Nl,[nail[0],nail[1],nail[2]-5],[nail[0],nail[1],nail[2]+8],3.1,24);draw(door,Nl,brass);
  const hanger=node(door,[nail[0],nail[1],nail[2]+8]),swivel=node(hanger);
  const Cd=batch();for(const s of [-1,1])rod(Cd,[0,0,0],[s*53,-42,0],.85);draw(swivel,Cd,{mode:4,col:hex(0x8b786a),mr:[0,.95]});
  const plate=node(swivel,[0,-66,0]);const Pe=batch();box(Pe,137,56.6,3.2,0,0,0);draw(plate,Pe,{mode:4,col:hex(0x5b4031),mr:[.3,.5]});
  const F1=batch();plane(F1,136,56,2.3);draw(plate,F1,{mode:0,map:'front',offset:true});
  const F2=batch();plane(F2,136,56,-2.3,true);draw(plate,F2,{mode:0,map:'back',offset:true});
  const bell=node(root,[112,H/2-top-53,-30]);const Bl=batch();rod(Bl,[0,53,0],[0,-6,0],1.1);
  lathe(Bl,[[2,-5],[4,-7],[5,-11],[6,-16],[8,-18],[9,-19],[8,-20],[6,-19],[4,-15],[3,-10],[2,-8]]);sphere(Bl,2.6,[0,-20,0]);draw(bell,Bl,brass);
  const sconceN=node(root,project(1049,332,3));const Sc=batch();plane(Sc,98,110);const sconce=draw(sconceN,Sc,{mode:2,map:'glow',col:[1,1,1,0],blend:'add'});
  const spillN=node(root,[28,H/2-floorLine+3,219]);spillN.r=[-PI/2,0,0];const Sp=batch();plane(Sp,425,710);const spill=draw(spillN,Sp,{mode:2,map:'glow',col:[1,1,1,0],blend:'add'});
  const Sd=batch();rect(Sd,697,361,833,417,6,hinge);const shadow=draw(door,Sd,{mode:3,col:hex(0x2b231f,.23),blend:'normal',order:3});

  const opaque=draws.filter(d=>!d.blend),clear=draws.filter(d=>d.blend).sort((a,b)=>(a.order||0)-(b.order||0));
  gl.useProgram(prog);gl.uniform1i(U.map,0);gl.uniform2fv(U.poly,standPoly);
  gl.enable(gl.DEPTH_TEST);gl.disable(gl.CULL_FACE);gl.clearColor(0,0,0,0);

  let w=0,h=0,dpr=0,aspect=1,fov=1;
  function resize(){
    const width=canvas.clientWidth,height=canvas.clientHeight;if(!width||!height)return;
    const density=opts.dpr||Math.min(dprHint,1.8,Math.sqrt(2800000/(width*height)));
    if(width===w&&height===h&&dpr===density)return;w=width;h=height;dpr=density;
    canvas.width=Math.floor(w*dpr);canvas.height=Math.floor(h*dpr);aspect=w/h;
    fov=2*Math.atan((opts.span||clamp(1536/aspect,900,974))/(2*eye));
  }
  function render(time,pointer={x:0,y:0}){
    if(disposed)return;resize();
    const flip=smooth(1.55,2.8,time),swing=smooth(3.92,6.42,time),walk=smooth(4.65,9.5,time);
    const exteriorZoom=opts.span?1:clamp(1536/aspect,900,974)/1000,zoom=mix(exteriorZoom,1,smooth(3.4,7.5,time));
    const aim=smooth(.3,4.4,time),approach=smooth(.15,5.1,time);
    door.r[1]=1.5*swing;
    lever.r[2]=.43*(smooth(3.46,3.9,time)-smooth(4.18,4.68,time));
    swivel.r=[-.72*Math.sin(PI*flip),PI*flip,0];
    hanger.p[2]=nail[2]+8+55*Math.sin(PI*flip);
    const age=Math.max(0,time-1.48);
    hanger.r[2]=.038*Math.sin(age*9)*Math.exp(-age*1.32)+.045*Math.sin((time-4.22)*6)*Math.exp(-Math.max(0,time-4.22)*1.2)*smooth(4.2,4.45,time);
    bell.r[2]=Math.sin(Math.max(0,time-4.3)*14)*Math.exp(-Math.max(0,time-4.3)*2.1)*.34*smooth(4.3,4.46,time);
    const light=smooth(1.93,3.27,time);sconce.col[3]=.24*light;spill.col[3]=.21*light*swing;
    glass.col[3]=clamp(.3-.06*light-.2*swing,.06,1);glint.col[3]=.035+.105*swing;
    shadow.col[3]=.17*(1-Math.sin(PI*flip))*(1-swing);
    const anchorX=67,anchorY=20,finalZ=-180,sway=(1-walk)*smooth(0,.8,time),pan=pointer.x*sway;
    const zAt=t=>mix(eye-smooth(.15,5.1,t)*275,finalZ,smooth(4.65,9.5,t));
    const gait=clamp(Math.abs(zAt(time-.05)-zAt(time+.05))*10/420),steps=time*.8;
    const pos=[mix(aim*22,anchorX,walk)+pan*13+gait*3.5*Math.sin(PI*steps),mix(aim*9,anchorY,walk)+pointer.y*7*sway+gait*5.5*Math.sin(2*PI*steps),mix(eye-approach*275,finalZ,walk)];
    const look=[mix(aim*7,anchorX,walk)+pan*2,mix(aim*3,anchorY,walk),-1150];
    const base=[mix(aim*22,anchorX,walk)+pan*13,mix(aim*9,anchorY,walk)+pointer.y*7*sway,pos[2]];
    const zA=norm(sub(base,look)),xA=norm(cross([0,1,0],zA)),yA=cross(zA,xA),roll=gait*.009*Math.sin(PI*steps+.6),cr=Math.cos(roll),sr=Math.sin(roll);
    const X=xA.map((v,k)=>v*cr+yA[k]*sr),Y=yA.map((v,k)=>-xA[k]*sr+v*cr);
    const view=new Float32Array([X[0],Y[0],zA[0],0, X[1],Y[1],zA[1],0, X[2],Y[2],zA[2],0, -(X[0]*pos[0]+X[1]*pos[1]+X[2]*pos[2]),-(Y[0]*pos[0]+Y[1]*pos[1]+Y[2]*pos[2]),-(zA[0]*pos[0]+zA[1]*pos[1]+zA[2]*pos[2]),1]);
    const near=18,far=9000,tp=near*Math.tan(fov/2)/zoom,rt=tp*aspect;
    const proj=new Float32Array([near/rt,0,0,0, 0,near/tp,0,0, 0,0,-(far+near)/(far-near),-1, 0,0,-2*far*near/(far-near),0]);
    for(const n of nodes)n.m=n.parent?mul(n.parent.m,local(n.p,n.r)):local(n.p,n.r);
    gl.viewport(0,0,canvas.width,canvas.height);gl.clear(gl.COLOR_BUFFER_BIT|gl.DEPTH_BUFFER_BIT);
    gl.uniformMatrix4fv(U.VP,false,mul(proj,view));gl.uniform3fv(U.cam,pos);
    const run=d=>{gl.uniformMatrix4fv(U.M,false,d.n.m);gl.uniform1i(U.mode,d.mode);if(d.col)gl.uniform4fv(U.col,d.col);if(d.mr)gl.uniform2fv(U.mr,d.mr);
      if(d.map){gl.activeTexture(gl.TEXTURE0);gl.bindTexture(gl.TEXTURE_2D,d.map==='photo'?T.photo():T[d.map])}
      if(d.offset){gl.enable(gl.POLYGON_OFFSET_FILL);gl.polygonOffset(-1,-3)}gl.bindVertexArray(d.vao);gl.drawElements(gl.TRIANGLES,d.count,gl.UNSIGNED_INT,0);if(d.offset)gl.disable(gl.POLYGON_OFFSET_FILL)};
    gl.disable(gl.BLEND);gl.depthMask(true);opaque.forEach(run);
    gl.enable(gl.BLEND);gl.depthMask(false);
    for(const d of clear){if(d===shadow&&d.col[3]<=.005)continue;if(d.blend==='add')gl.blendFunc(gl.SRC_ALPHA,gl.ONE);else gl.blendFuncSeparate(gl.SRC_ALPHA,gl.ONE_MINUS_SRC_ALPHA,gl.ONE,gl.ONE_MINUS_SRC_ALPHA);run(d)}
    gl.depthMask(true);gl.bindVertexArray(null);
  }
  return {render,dispose:release};
}

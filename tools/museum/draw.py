"""Draws a baked scan as a Light body, off screen, at SS times the size with 4 samples each."""
import sys,os,importlib.util,numpy as np,moderngl,cv2
from place import TRACED,ROOT
def lib():
    s=importlib.util.spec_from_file_location('lightbody',str(ROOT/'stage'/'mapping'/'lightbody.py')); m=importlib.util.module_from_spec(s); s.loader.exec_module(m); return m.GLSL
VS='''#version 330
in vec3 p,n; in vec4 q; in float g; uniform mat4 M,MV; out vec3 P,N,E; out vec4 Q; out float G; void main(){ G=g; P=p; N=n; Q=q; E=(MV*vec4(p,1.)).xyz; gl_Position=M*vec4(p,1.); }'''
BODY='''#version 330
//LIB
in vec3 P,N,E; in vec4 Q; in float G; uniform mat3 R; uniform float age,px,rings,light,span,floor_,veil; uniform vec4 heart; layout(location=0) out vec4 o;
void main(){ vec3 v=normalize(-E), n=normalize(R*N); if(dot(n,v)<0.) n=-n; LightBody b=lb_spot(P,n,v); b.thick=Q.x; b.bend=Q.y; b.shade=Q.z; b.inner=Q.w; b.px=px; b.along=G; b.span=span; b.shade=mix(floor_,1.,b.shade); b.heart=exp(-dot(P-heart.xyz,P-heart.xyz)/(heart.w*heart.w))*(.85+.15*sin(6.2831853*age));
 o=vec4((lb_body(b,age)+lb_rings(b,rings,age))*light,1.-.5*veil); }'''
XRAY='''#version 330
//LIB
in vec3 P,N,E; in vec4 Q; in float G; uniform mat3 R; uniform float age,span; layout(location=0) out vec4 o;
void main(){ float f=abs(dot(normalize(R*N),normalize(-E))), e=1.-f; o=vec4(mix(lb_hue(G*span),LB_BLUE,e*e*.5*span)*(pow(e,5.)*.075)*(.3+.7*Q.z),1.); }'''
LV='''#version 330
in vec3 a,b,na,nb; in vec4 ta; in vec4 tb; uniform mat4 M,MV; uniform mat3 R; uniform vec2 size; uniform float width[4]; uniform float lift,grow; uniform float podgap;
out vec2 uv; out float half_; flat out float len; out float G,KK,DF; out float T,S; flat out float rnd; flat out int lv; out float face; out float dim; out float pod;
void main(){ vec2 c=vec2[6](vec2(0,-1),vec2(1,-1),vec2(1,1),vec2(0,-1),vec2(1,1),vec2(0,1))[gl_VertexID]; lv=int(ta.w+.5); rnd=ta.z;
 vec4 A=M*vec4(a+na*lift,1.),B=M*vec4(b+nb*lift,1.); vec2 pa=A.xy/A.w*size*.5,pb=B.xy/B.w*size*.5; vec2 d=pb-pa; float l=length(d); d=l>1e-5?d/l:vec2(1,0); vec2 s=vec2(-d.y,d.x);
 float t=mix(ta.x,tb.x,c.x); float gg=mix(tb.z,tb.w,c.x); float taper=mix(pow(max(sin(3.14159*clamp(t,0.,1.)),0.),.55),(.25+1.55*pow(max(1.-gg,0.),1.4))*smoothstep(0.,.04,min(t,1.-t)),grow); float w=width[lv]*size.y*taper/ (mix(A.w,B.w,c.x)); float S0=mix(ta.y,tb.y,c.x); pod=0.; if(lv==0){ float z=abs(fract(S0/podgap+rnd)-.5)*2.; pod=smoothstep(.55,1.,z)*smoothstep(.08,.25,t)*smoothstep(.92,.75,t); w*=1.+3.2*pod; } dim=min(w/.6,1.); w=max(w,.6);
 float r=w+1.2; vec2 q=mix(pa-d*r,pb+d*r,c.x)+s*c.y*r; uv=vec2(mix(-r,l+r,c.x),c.y*r); half_=w; len=l; T=t; S=mix(ta.y,tb.y,c.x);
 G=mix(tb.z,tb.w,c.x); vec3 tn=normalize(R*(b-a)+vec3(1e-7)),nn=normalize(R*mix(na,nb,c.x)),K=normalize(vec3(-.45,.75,.5)),S2=normalize(vec3(.9,.2,.4)),ev=normalize(-(MV*vec4(mix(a,b,c.x),1.)).xyz);
 float h1=dot(tn,normalize(K+ev)),h2=dot(tn,normalize(S2+ev)); float up=smoothstep(-.1,.6,dot(nn,K)),u2=smoothstep(-.1,.7,dot(nn,S2)); KK=pow(max(1.-h1*h1,0.),14.)*up+.5*pow(max(1.-h2*h2,0.),20.)*u2; DF=up;
 vec4 W=mix(A,B,c.x); face=dot(normalize(R*mix(na,nb,c.x)),normalize(-(MV*vec4(mix(a,b,c.x),1.)).xyz)); gl_Position=vec4(q/(size*.5)*W.w,W.z,W.w); }'''
LF='''#version 330
//LIB
in vec2 uv; in float half_; flat in float len; in float G,KK,DF; in float T,S; flat in float rnd; flat in int lv; in float face; in float dim; in float pod; uniform float age; uniform float back,light,span,rev; uniform float gain[4]; layout(location=0) out vec4 o;
void main(){ vec2 q=vec2(uv.x-clamp(uv.x,0.,len),uv.y); float d=length(q); if(pod>.02){ if(uv.x<-.5||uv.x>len+.5) discard; d=abs(uv.y); } float a=1.-smoothstep(half_-.6,half_+.6,d); if(a<=0.) discard;
 if(lv==0&&pod>.02){ float in_=half_*(1.-.36/ (1.+2.2*pod)*1.6); float ring=smoothstep(in_-1.2,in_+.2,d); float dotc=1.-smoothstep(half_*.22,half_*.22+1.2,d); a*=mix(1.,max(ring,dotc*.9),smoothstep(.02,.3,pod)); }
 if(lv==1&&rnd>.55){ float z=(fract(S/.0052)-.5)*.0052; float r=.0011; a*=mix(1.,.12+.88*(1.-smoothstep(r*.7,r*1.3,abs(z))),.85); }
 float Gd=mix(G,1.-G,rev); float run=lb_surge(age-Gd*1.25-(lv==0?.03:.10)*rnd);
 vec3 hu=lb_hue(G*span); vec3 c=lv==0?LB_GOLD:lv==3?mix(mix(LB_BLUE,hu,.35),vec3(1.,.55,.38),clamp((1.-span)*1.4,0.,1.)):lv==1?mix(hu,LB_BLUE,(.25+.5*rnd)*span):mix(hu,LB_BLUE,.45*span); if(lv==0) c=mix(c,vec3(1.,.94,.8),run*.5);
 float g=gain[lv]*(lv==0?.30+.85*run:lv==3?.22+.5*run+.5*KK:.018+.05*DF+.95*KK+.55*run)*dim; if(back>1.5){ c=mix(LB_ROSE,vec3(.35,.2,1.),.5); g=gain[lv]*(.30+.9*lb_surge(age+.35-Gd*1.25))*dim; } float f=back>1.5?smoothstep(.0,.3,face):back>.5?1.:smoothstep(.02,.35,face); g*=1.+1.1*clamp(1.-span,0.,1.)*exp(-G*5.); o=vec4(c*a*g*f*light,1.); }'''
FULL='''#version 330
out vec2 uv; void main(){ uv=vec2((gl_VertexID<<1)&2,gl_VertexID&2); gl_Position=vec4(uv*2.-1.,0.,1.); }'''
BLUR='''#version 330
in vec2 uv; uniform sampler2D t; uniform vec2 d; out vec4 o; void main(){ vec3 c=vec3(0.); float s=0.; for(int i=-12;i<=12;i++){ float w=exp(-float(i*i)/50.); c+=texture(t,uv+d*float(i)).rgb*w; s+=w; } o=vec4(c/s,1.); }'''
COMP='''#version 330
//LIB
in vec2 uv; uniform sampler2D body,xr,front,rear,g0,g1,g2; uniform vec4 k; uniform float see,halo,asp,age; uniform vec3 axis; uniform float over; uniform vec4 spark[8]; uniform int sparks; out vec4 o;
void main(){ float al=texture(body,uv).a, cov=clamp(al*2.,0.,1.), thru=mix(.22,1.,smoothstep(.5,1.,al)), lay=texture(xr,uv).a; vec3 c=texture(body,uv).rgb*k.x+texture(xr,uv).rgb*k.y*mix(1.,thru,cov)+texture(front,uv).rgb*k.z+texture(rear,uv).rgb*see*mix(1.,thru,cov);

 vec2 sp=(uv*2.-1.)*vec2(asp,1.); if(halo>0.) c+=lb_halo((sp-axis.xy)/axis.z,1.,age)*halo*(1.-cov); c+=vec3(.42,.16,.8)*over*clamp(lay-2.,0.,2.)*cov*thru;
 for(int i=0;i<sparks;i++){ vec2 d=(uv-spark[i].xy)*vec2(asp,1.)*2.; float z=length(d)/spark[i].z; vec3 w=mix(LB_GOLD,vec3(1.,.96,.88),.6); c+=w*spark[i].w*(1.1*exp(-z*z*60.)+.22*exp(-z*7.)+.10*exp(-z*2.6)); }
 c+=(texture(g0,uv).rgb*.30+texture(g1,uv).rgb*.22+texture(g2,uv).rgb*.16)*k.w; { float y0=dot(c,vec3(.25,.6,.15)); c=max(mix(vec3(y0),c,1.45),vec3(0.)); float t0=max(c.r,max(c.g,c.b)); c*=t0>1e-5?1.9*pow(t0,.55):0.; } float m=max(c.r,max(c.g,c.b)); float y=m<=.6?m:.6+.4*(1.-exp(-(m-.6)/.4)); c*=m>1e-6?y/m:0.; o=vec4(c,1.); }'''
SET=dict(leaf=dict(span=1.,floor_=.3,grow=1.,under=.004,rings=0.,veil=.8),rose=dict(span=.34,floor_=.35,grow=1.,under=.004,rings=0.,veil=1.),skull=dict(under=.022,sparks=[]),orchid=dict(grow=1.,under=.004,axis=(0,0,0),sparks=[((.035,-.012,.10),.10,.42)]),fossil_dog=dict(under=.022,axis=(0,.02,0),sparks=[((-.446,-.139,.006),.05,.4),((-.413,-.146,-.16),.04,.25)]))
HEART=dict(leaf=(0,-.5,0,.12),rose=(0,0,.02,.19),skull=(.0,-.02,.15,.12),orchid=(.0,-.02,.02,.17),fossil_dog=(.06,.0,0,.10))
class Draw:
    def __init__(s,W=1920,H=1080,SS=2):
        s.ctx=c=moderngl.create_standalone_context(); s.W,s.H,s.w,s.h=W,H,W*SS,H*SS; L=lib(); P=lambda v,f:c.program(vertex_shader=v,fragment_shader=f.replace('//LIB',L))
        s.body,s.xray,s.line=P(VS,BODY),P(VS,XRAY),P(LV,LF); s.blur,s.comp=P(FULL,BLUR),P(FULL,COMP); s.vb,s.vc=c.vertex_array(s.blur,[]),c.vertex_array(s.comp,[])
        sz=(s.w,s.h); s.zms=c.depth_renderbuffer(sz,samples=4); s.ms=c.framebuffer([c.renderbuffer(sz,4,samples=4,dtype='f2')],s.zms); s.tex={k:s.t(sz) for k in('body','xr','front','rear')}; s.fb={k:c.framebuffer([t]) for k,t in s.tex.items()}
        s.g=[]; z=sz
        for i in range(3): z=(z[0]//(2 if i==0 else 3),z[1]//(2 if i==0 else 3)); a,b=s.t(z),s.t(z); s.g.append((a,b,c.framebuffer([a]),c.framebuffer([b]),z))
        s.anim=None; s.lean=True; s.lib={}; s.things=[]; s.tex['out']=s.t(sz); s.fb['out']=c.framebuffer([s.tex['out']]); s.width=[.00125,.00052,.00026,.00095]; s.gain=[1.15,.85,.55,.9]; s.k=(1.,1.,1.,1.); s.see=.045; s.rings=110.; s.halo=.10; s.over=.006; s.under=.02; s.grow=0.; s.sparks=[]; s.axis=(0,0,0); s.heart=(0,0,0,.2)
    def t(s,sz):
        t=s.ctx.texture(sz,4,dtype='f2'); t.filter=(9729,9729); t.repeat_x=t.repeat_y=False; return t
    def put(s,name,T=None,**k):
        """Stands a thing in the picture. T: 4 x 4 (turn, size, place). k: heart, rings, under, grow, widen, warm..."""
        o=s.lib.get(name) or s.load(name); x=type('Placed',(),{})(); x.o=o; x.T=np.eye(4) if T is None else np.asarray(T,float); d=dict(heart=HEART.get(name,(0,0,0,.2)),rings=110.,under=.02,grow=0.,widen=1.,light=1.,phase=0.,span=1.,floor_=0.,veil=0.,rev=0.,gain=None); d.update({a:b for a,b in SET.get(name,{}).items() if a in d}); d.update(k); x.__dict__.update(d); s.things.append(x); return x
    def load(s,name):
        z=np.load(str(TRACED/f'{name}.npz')); v=z['v']; q=np.stack([z['thick'],z['k1'],z['ao'],np.exp(-(z['near']/.006)**2)],1).astype('f4'); o_z=z; s.z=z
        vb=s.ctx.buffer(np.hstack([v,z['n'],q,z['geo'][:,None]]).astype('f4').tobytes()); ib=s.ctx.buffer(z['f'].tobytes()); o=type('Thing',(),{})(); o.name=name; o.v=v; o.n=z['ns']; o.va=s.ctx.vertex_array(s.body,[(vb,'3f 3f 4f 1f','p','n','q','g')],ib); o.vx=s.ctx.vertex_array(s.xray,[(vb,'3f 3f 4f 1f','p','n','q','g')],ib)
        p,n,b,l=z['lp'],z['ln'],z['ls'],z['ll']; idx=np.repeat(np.arange(len(l)),np.diff(b)); step=np.r_[0,np.linalg.norm(np.diff(p,axis=0),axis=1)]; step[b[:-1]]=0; S=np.cumsum(step); S-=S[b[:-1]][idx]; L=S[b[1:]-1][idx]; t=S/np.maximum(L,1e-9)
        rnd=np.random.default_rng(3).uniform(size=len(l)); i=np.flatnonzero(idx[1:]==idx[:-1]); order=np.argsort(l[idx[i]],kind='stable'); i=i[order]
        inst=np.hstack([p[i],p[i+1],n[i],n[i+1],np.stack([t[i],S[i],rnd[idx[i]],l[idx[i]]],1),np.stack([t[i+1],S[i+1],z['lg'][i],z['lg'][i+1]],1)]).astype('f4'); o.nseg=len(i); o.nnet=int((l[idx[i]]<2).sum()); o.vl=s.ctx.vertex_array(s.line,[(s.ctx.buffer(inst.tobytes()),'3f 3f 3f 3f 4f 4f/i','a','b','na','nb','ta','tb')]); print(name,'segments',o.nseg,'lines',np.bincount(l)); s.lib[name]=o; return o
    def cam(s,yaw=0.,pitch=.12,dist=3.6,fov=20.,at=(0,0,0),roll=0.):
        c_,s_=np.cos(yaw),np.sin(yaw); Y=np.array([[c_,0,s_],[0,1,0],[-s_,0,c_]]); c_,s_=np.cos(pitch),np.sin(pitch); X=np.array([[1,0,0],[0,c_,-s_],[0,s_,c_]]); c_,s_=np.cos(roll),np.sin(roll); Z=np.array([[c_,-s_,0],[s_,c_,0],[0,0,1]]); R=Z@X@Y
        MV=np.eye(4); MV[:3,:3]=R; MV[:3,3]=-R@np.array(at)+[0,0,-dist]; f=1/np.tan(np.radians(fov)/2); n,r=dist-1.2,dist+1.2; P=np.zeros((4,4)); P[0,0]=f*s.H/s.W; P[1,1]=f; P[2,2]=-(r+n)/(r-n); P[2,3]=-2*r*n/(r-n); P[3,2]=-1
        s.R,s.MV,s.M=R,MV,P@MV; s.f=f; s.dist=dist
    def film(s,poses):
        """One picture of a film, 8 bits: the mean of several moments (motion blur), brought down 2:1, dithered. poses: [(cam arguments, age)]."""
        c=s.ctx
        if not hasattr(s,'acc'):
            mk=lambda f:c.program(vertex_shader=FULL,fragment_shader=f); s.acc=s.t((s.W,s.H)); s.facc=c.framebuffer([s.acc]); s.end=c.simple_framebuffer((s.W,s.H),3)
            s.pa=mk('#version 330\nin vec2 uv; uniform sampler2D t; uniform float k; out vec4 o; void main(){ vec2 d=.5/vec2(textureSize(t,0)); o=vec4(texture(t,uv).rgb*k,1.); }'); s.va_=c.vertex_array(s.pa,[])
            s.pe=mk('#version 330\n'+lib()+'in vec2 uv; uniform sampler2D t; uniform float n; out vec4 o; void main(){ vec3 c=max(texture(t,uv).rgb,0.); c=mix(c*12.92,1.055*pow(c,vec3(1./2.4))-.055,step(.0031308,c)); o=vec4(lb_dither(c*step(4e-4,max(c.r,max(c.g,c.b))),gl_FragCoord.xy+n*5.588),1.); }'); s.ve=c.vertex_array(s.pe,[]); s.n=0
        s.facc.use(); s.facc.clear()
        for cam,age in poses:
            s.cam(*cam); s.frame(age,raw=True); s.facc.use(); c.enable(moderngl.BLEND); c.blend_equation=moderngl.FUNC_ADD; c.blend_func=(moderngl.ONE,moderngl.ONE); s.tex['out'].use(0); s.pa['t']=0; s.pa['k']=1./len(poses); s.va_.render(moderngl.TRIANGLES,3); c.disable(moderngl.BLEND)
        s.end.use(); s.acc.use(0); s.pe['t']=0; s.pe['n']=float(s.n%64); s.n+=1; s.ve.render(moderngl.TRIANGLES,3); return np.frombuffer(s.end.read(components=3),np.uint8).reshape(s.H,s.W,3)[::-1]
    def pick(s,x,y,near=14):
        v=s.z['v']; q=np.c_[v,np.ones(len(v))]@s.M.T; p=np.stack([(q[:,0]/q[:,3]*.5+.5)*s.W,(.5-q[:,1]/q[:,3]*.5)*s.H],1); d=np.hypot(*(p-[x,y]).T); i=np.flatnonzero(d<max(near,d.min()+2)); return tuple(np.round(v[i[np.argmin(q[i,3])]],3).tolist())
    def frame(s,age=0.,raw=False):
        if s.anim: s.anim(s,age)
        c=s.ctx; px=2*s.dist/s.f/s.h
        def each(p,call,**more):
            for x in s.things:
                if s.lean and x.veil>.5 and more.get('back',0)>.5: continue        # what a rose would show of its own back it covers itself
                size=np.cbrt(np.linalg.det(x.T[:3,:3])); vals=dict(age=age+x.phase,px=px/size,heart=x.heart,rings=x.rings,grow=x.grow,light=x.light,span=x.span,floor_=x.floor_,veil=x.veil,rev=x.rev,width=[w*s.f*.5*size*x.widen for w in s.width],size=(s.w,s.h),gain=x.gain or s.gain,lift=.0012,podgap=.085,**more)
                if vals.get('back')==2.: vals['lift']=-x.under
                for k,m in dict(M=s.M@x.T,MV=s.MV@x.T).items():
                    if k in p: p[k].write(m.T.astype('f4').tobytes())
                if 'R' in p: p['R'].write((s.R@x.T[:3,:3]/size).T.astype('f4').tobytes())
                for k,v in vals.items():
                    if k in p: p[k]=v
                call(x.o)
        def end(k): c.copy_framebuffer(s.fb[k],s.ms)
        def wipe(): c.disable(moderngl.BLEND); s.flat.render(moderngl.TRIANGLES,3); c.enable(moderngl.BLEND)
        if not hasattr(s,'flat'): s.flat=c.vertex_array(c.program(vertex_shader=FULL,fragment_shader='#version 330\nin vec2 uv; out vec4 o; void main(){o=vec4(0.);}'),[])
        s.ms.use(); c.disable(moderngl.BLEND); c.enable(moderngl.DEPTH_TEST); s.ms.depth_mask=True; s.ms.clear(0,0,0,0); each(s.body,lambda o:o.va.render()); end('body')
        s.ms.depth_mask=False; c.disable(moderngl.DEPTH_TEST); wipe(); c.blend_equation=moderngl.FUNC_ADD; c.blend_func=(moderngl.ONE,moderngl.ONE); each(s.xray,lambda o:o.vx.render()); end('xr')
        wipe(); c.blend_equation=moderngl.MAX; each(s.line,lambda o:o.vl.render(moderngl.TRIANGLES,6,instances=o.nseg),back=1.); each(s.line,lambda o:o.vl.render(moderngl.TRIANGLES,6,instances=o.nnet),back=2.); end('rear')
        wipe(); c.enable(moderngl.DEPTH_TEST); c.depth_func='<='; each(s.line,lambda o:o.vl.render(moderngl.TRIANGLES,6,instances=o.nseg),back=0.); end('front')
        c.blend_equation=moderngl.FUNC_ADD; c.disable(moderngl.BLEND|moderngl.DEPTH_TEST); src=s.tex['front']
        for a,b,fa,fb,z in s.g:
            fa.use(); src.use(0); s.blur['t']=0; s.blur['d']=(1./z[0],0); s.vb.render(moderngl.TRIANGLES,3); fb.use(); a.use(0); s.blur['d']=(0,1./z[1]); s.vb.render(moderngl.TRIANGLES,3); src=b
        s.fb['out'].use()
        for i,(n,t) in enumerate([(k,s.tex[k]) for k in('body','xr','front','rear')]+[(f'g{i}',s.g[i][1]) for i in range(3)]): t.use(i); s.comp[n]=i
        s.comp['asp']=s.W/s.H; s.comp['age']=age; s.comp['halo']=s.halo; s.comp['over']=s.over
        def at(p): q=s.M@np.r_[p,1.]; return q[:2]/q[3]
        ax=at(s.axis); s.comp['axis']=(ax[0]*s.W/s.H,ax[1],s.f/s.dist*.62); look=lambda n:1. if n is None else float(np.interp((s.R@(np.array(n)/np.linalg.norm(n)))[2],[.62,.97],[0,1])); sp=[(*(at(q[0])*.5+.5),q[1]*s.f/s.dist,q[2]*look(q[3] if len(q)>3 else None)) for q in s.sparks][:8]; s.comp['sparks']=len(sp)
        if sp: s.comp['spark'].write(np.array(sp+[(0,0,1,0)]*(8-len(sp)),'f4').tobytes())
        s.comp['k']=s.k; s.comp['see']=s.see; s.vc.render(moderngl.TRIANGLES,3)
        if raw: return
        a=np.frombuffer(s.tex['out'].read(),'f2').reshape(s.h,s.w,4)[::-1,:,:3].astype('f4'); return cv2.resize(a,(s.W,s.H),interpolation=cv2.INTER_AREA) if s.w!=s.W else a
def picture(a,seed=0):
    """Linear light to 8 bits, with a dither, black stays black."""
    g=np.where(a<=.0031308,a*12.92,1.055*np.power(np.maximum(a,1e-9),1/2.4)-.055)*255; r=np.random.default_rng(seed); d=r.random(g.shape[:2]+(1,))-.5
    return np.clip(np.where(a>2e-4,g+d,0)+.5,0,255).astype(np.uint8)[:,:,::-1]
def STATS(a,D):
    """How dark the body is: the share of its spots under 15 per cent light (as the eye sees it), and what the brightest fiftieth has."""
    cov=np.frombuffer(D.tex['body'].read(),'f2').reshape(D.h,D.w,4)[::-1,:,3].astype('f4'); cov=np.minimum(cov*2,1); cov=cv2.resize(cov,(D.W,D.H),interpolation=cv2.INTER_AREA)>.99; y=(a@np.array([.2126,.7152,.0722],'f4'))[cov]; g=np.where(y<=.0031308,y*12.92,1.055*np.power(np.maximum(y,1e-9),1/2.4)-.055); return dict(under15=round(float((g<.15).mean()),3),median=round(float(np.median(g)),3),top2=round(float(np.percentile(g,98)),3))
if __name__=='__main__':
    D=Draw(); n=sys.argv[1]; D.put(n); D.sparks=SET.get(n,{}).get('sparks',[]); D.axis=SET.get(n,{}).get('axis',(0,0,0)); D.cam(*[float(x) for x in sys.argv[3:]]); import time; t=time.time(); a=D.frame(.1); cv2.imwrite(sys.argv[2],picture(a)); print('drawn',round(time.time()-t,2),'max',a.max(),'mean',a.mean(),STATS(a,D))

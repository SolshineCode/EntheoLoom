"""One model -> what the Light body needs: a clean surface with its curvature, shade and thickness, and lines traced along the form.

    pip install numpy scipy numba scikit-image fast-simplification moderngl opencv-python imageio-ffmpeg     (in an environment of its own)
    python tools/museum/fetch.py museum_work/raw                    the scans
    python tools/museum/skull.py .115 museum_work/raw               our own skull; rose.py and leaf.py: python tools/museum/rose.py museum_work/raw
    python tools/museum/trace.py NAME [yaw pitch roll in degrees]   about a minute each; the first time numba needs a minute more
    python tools/museum/draw.py NAME OUT.png [yaw pitch distance]
    python tools/museum/film.py skullroses 16 2 3600                a film; it goes on where it stopped

How the lines are found: the direction in which the form bends least (its curvature, smoothed as a tensor), mixed with the way from the root to the tips where a thing grows (a petal, a leaf).
Lines run along that field from triangle to triangle and keep a distance from each other, in three scales; the sharpest edges get a line of their own first."""
import sys,os,time
from place import RAW,TRACED
import numpy as np, scipy.sparse as sp, moderngl
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from numba import njit

def weld(p,eps=1e-5):
    q=np.round((p-p.min(0))/(np.ptp(p,axis=0).max()*eps)).astype(np.int64)
    _,i,inv=np.unique(q[:,0]*(1<<42)+q[:,1]*(1<<21)+q[:,2],return_index=True,return_inverse=True)
    f=inv.reshape(-1,3); f=f[(f[:,0]!=f[:,1])&(f[:,1]!=f[:,2])&(f[:,0]!=f[:,2])]
    return p[i].astype(np.float64),f.astype(np.int64)
def parts(v,f,least):
    n=len(v); a=sp.coo_matrix((np.ones(len(f)*2),(np.r_[f[:,0],f[:,1]],np.r_[f[:,1],f[:,2]])),(n,n)); k,l=connected_components(a,False)
    c=np.bincount(l[f[:,0]],minlength=k); keep=c>=least*len(f); f=f[keep[l[f[:,0]]]]
    u,inv=np.unique(f,return_inverse=True); return v[u],inv.reshape(-1,3)
def adj(f,n):
    i=np.r_[f[:,0],f[:,1],f[:,2],f[:,1],f[:,2],f[:,0]]; j=np.r_[f[:,1],f[:,2],f[:,0],f[:,0],f[:,1],f[:,2]]
    a=sp.csr_matrix((np.ones(len(i)),(i,j)),(n,n)); a.data[:]=1; d=np.asarray(a.sum(1)).ravel(); return sp.diags(1/np.maximum(d,1))@a
def normals(v,f):
    a,b,c=v[f[:,0]],v[f[:,1]],v[f[:,2]]; fn=np.cross(b-a,c-a); n=np.zeros_like(v)
    e=[b-a,c-b,a-c]; e=[x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-20) for x in e]
    ang=[np.arccos(np.clip((e[0]*-e[2]).sum(1),-1,1)),np.arccos(np.clip((e[1]*-e[0]).sum(1),-1,1)),np.arccos(np.clip((e[2]*-e[1]).sum(1),-1,1))]
    u=fn/np.maximum(np.linalg.norm(fn,axis=1,keepdims=True),1e-20)
    for k in range(3): np.add.at(n,f[:,k],u*ang[k][:,None])
    return n/np.maximum(np.linalg.norm(n,axis=1,keepdims=True),1e-20)
def taubin(v,W,it,l=.5,m=-.53):
    for _ in range(it): v=v+l*(W@v-v); v=v+m*(W@v-v)
    return v
def shape(v,n,f,W,smooth):
    """Curvature tensor per corner from how the normal changes along the edges (3 x 3, symmetric), smoothed over the surface."""
    N=len(v); T=np.zeros((N,6)); w=np.zeros(N)
    for a,b in((0,1),(1,2),(2,0)):
        i,j=f[:,a],f[:,b]; e=v[j]-v[i]; l=np.linalg.norm(e,axis=1); t=e/np.maximum(l,1e-12)[:,None]; k=((n[j]-n[i])*t).sum(1)/np.maximum(l,1e-9)
        k=np.clip(k,-200,200); M=np.stack([t[:,0]**2,t[:,1]**2,t[:,2]**2,t[:,0]*t[:,1],t[:,0]*t[:,2],t[:,1]*t[:,2]],1)*(k*l)[:,None]
        for x in(i,j): np.add.at(T,x,M); np.add.at(w,x,l)
    T/=np.maximum(w,1e-12)[:,None]
    for _ in range(smooth): T=.4*T+.6*(W@T)
    G=np.zeros((N,3,3)); G[:,0,0],G[:,1,1],G[:,2,2]=T[:,0],T[:,1],T[:,2]; G[:,0,1]=G[:,1,0]=T[:,3]; G[:,0,2]=G[:,2,0]=T[:,4]; G[:,1,2]=G[:,2,1]=T[:,5]
    P=np.eye(3)-n[:,:,None]*n[:,None,:]; G=P@G@P; return G
def principal(G,n):
    a=np.where(np.abs(n[:,:1])<.8,[[1.,0,0]],[[0,1.,0]]); u=np.cross(n,a); u/=np.linalg.norm(u,axis=1,keepdims=True); w=np.cross(n,u)
    A=np.einsum('ni,nij,nj->n',u,G,u); B=np.einsum('ni,nij,nj->n',u,G,w); C=np.einsum('ni,nij,nj->n',w,G,w)
    m=(A+C)/2; r=np.sqrt(((A-C)/2)**2+B**2); th=.5*np.arctan2(2*B,A-C)
    d=np.cos(th)[:,None]*u+np.sin(th)[:,None]*w                   # bends most (signed) this way
    k1,k2=m+r,m-r; swap=np.abs(k2)>np.abs(k1); most=np.where(swap[:,None],np.cross(n,d),d); least=np.cross(n,most)
    return np.where(swap,k2,k1),np.where(swap,k1,k2),most,least
def seen(v,n,f,dirs=160,S=700,layers=7):
    """Ambient shade and thickness by depth pictures from many sides (depth peeled)."""
    ctx=moderngl.create_standalone_context(); ctx.disable(moderngl.CULL_FACE)
    pr=ctx.program(vertex_shader='#version 330\nin vec3 p; uniform mat3 R; out float d; void main(){vec3 q=R*p; d=q.z; gl_Position=vec4(q.xy,q.z*.5,1.);}',
      fragment_shader='#version 330\nin float d; uniform sampler2D last; uniform bool on; out float o; void main(){ if(on && d<=texelFetch(last,ivec2(gl_FragCoord.xy),0).r+2e-3) discard; o=d; }')
    c=(v.max(0)+v.min(0))/2; r=np.linalg.norm(v-c,axis=1).max()*1.02; q=((v-c)/r).astype('f4')
    va=ctx.vertex_array(pr,[(ctx.buffer(q.tobytes()),'3f','p')],ctx.buffer(f.astype('i4').tobytes()))
    tx=[ctx.texture((S,S),1,dtype='f4') for _ in range(2)]; [setattr(t,'filter',(9728,9728)) for t in tx]; fb=[ctx.framebuffer([t],ctx.depth_renderbuffer((S,S))) for t in tx]
    k=np.arange(dirs)+.5; ph=np.arccos(1-2*k/dirs); th=np.pi*(1+5**.5)*k; D=np.stack([np.cos(th)*np.sin(ph),np.sin(th)*np.sin(ph),np.cos(ph)],1)
    ao=np.zeros(len(v)); aw=np.zeros(len(v)); tk=np.zeros(len(v)); tw=np.zeros(len(v))
    for d in D:                                                  # we look along d
        a=np.array([1.,0,0]) if abs(d[0])<.8 else np.array([0,1.,0]); x=np.cross(a,d); x/=np.linalg.norm(x); y=np.cross(d,x); R=np.stack([x,y,d])
        pr['R'].write(R.T.astype('f4').tobytes()); L=[]
        for i in range(layers):
            fb[i%2].use(); ctx.enable(moderngl.DEPTH_TEST); fb[i%2].clear(9.); tx[1-i%2].use(0); pr['on']=i>0; va.render(); L.append(np.frombuffer(tx[i%2].read(),'f4').reshape(S,S))
        z=q@R.T; px=np.clip(((z[:,0]*.5+.5)*S).astype(int),0,S-1); py=np.clip(((z[:,1]*.5+.5)*S).astype(int),0,S-1); c_=-(n@d)
        m=c_>.05; ao[m]+=(c_*(z[:,2]<=L[0][py,px]+.012))[m]; aw[m]+=c_[m]
        m=c_>.55; best=np.full(len(v),9.)
        for l in L: h=l[py,px]-z[:,2]; best=np.where((h>.006)&(h<best),h,best)
        best=np.where(best>4,.01,best); tk[m]+=(best*c_)[m]; tw[m]+=c_[m]
    ctx.release(); return ao/np.maximum(aw,1e-9),tk/np.maximum(tw,1e-9)*r

from tracing import neighbours,trace as T_
LEVELS=((.038,.0,50,2000,'least'),(.011,.0,20,900,'least'),(.0036,.0,14,500,'least'))   # distance between lines, -, least and most steps
MIRROR=('skull',)
EDGEMIN=dict(skull=14)
EDGE=dict(leaf=100,rose=100,skull=93,orchid=100,fossil_dog=95,murex=100,mountain_burner=93,gong_ewer=93,winged_guardian=95,trilobite=95)
BARE=dict(murex=(-.24,.13,.05)); KEEP=dict(murex=.02); ROUND=dict(murex=9)                     # loose pieces smaller than this share go; how often the scan's trembling is smoothed
LEVEL=dict(murex=((.021,.0,26,2000,'x'),(.011,.0,20,900,'x'),(.0036,.0,14,500,'x')),leaf=((.2,.0,20,2000,'x'),(.05,.0,14,900,'x'),(.016,.0,10,500,'x')),rose=((.055,.0,16,2000,'x'),(.024,.0,14,900,'x'),(.0085,.0,8,500,'x')))
SOFT=dict(mountain_burner=5,gong_ewer=5,winged_guardian=8,trilobite=5,murex=6)      # how far the curvature is smoothed: little where the ornament is small
TURN=dict(murex=(0,0,-90),trilobite=(0,0,-90))
ROOT=dict(leaf=((0,-.5,0),1.),rose=((0,0,0),1.),skull=((0,.12,-.05),.22),orchid=((0,-.03,.0),1.),fossil_dog=((.3,.05,0),.25),murex=((0,.3,0),.75),mountain_burner=((0,-.5,0),.3),gong_ewer=((0,.1,0),0.),winged_guardian=((0,-.05,.1),.0),trilobite=((.0,.1,.1),0.))                        # where a thing grows from, and how much its lines run from there (0: only along the curvature)
def trace(*a):
    return T_(*[np.ascontiguousarray(x,dtype=np.int64 if x.dtype.kind=="i" else np.float64) if isinstance(x,np.ndarray) else x for x in a])
def calm(c):
    """Where the skull carries no gold: deep in the sockets and on the crowns of the teeth (centimetres of skull.py)."""
    x,y,z=np.abs(c[:,0]),c[:,1],c[:,2]; dep=np.clip((z-.6)/5.8,0,1.25)**.62; ex,ey=x-(3.12-(6.4-z)*.27),y+1.; a=np.radians(-11); ex,ey=np.cos(a)*ex+np.sin(a)*ey,-np.sin(a)*ex+np.cos(a)*ey
    return (((np.abs(ex/1.98)**2.9+np.abs(ey/1.70)**2.9)**(1/2.9)<dep*1.06)&(z>.3)&(z<5.6))|((y<-7.1)&(y>-9.25)&(z>1.6)&(x<3.6))
FIX={}; RIM={}
def source(name):
    p=str(RAW/f'{name}.npz')
    if os.path.exists(p): z=np.load(p); FIX[name]=(z['v'].astype(np.float64),z['along']) if 'along' in z.files else None; RIM[name]=(z['rp'],z['rn'],z['rl']) if 'rp' in z.files else None; return z['v'].astype(np.float64),z['f'].astype(np.int64)
    from stage import meshes as M
    return weld(np.asarray(M._load(str(RAW/f'{name}.glb')).positions))
def bake(name,turn=(0,0,0),keep=.004,levels=LEVELS,smooth=3):
    t0=time.time(); v,f=source(name); v,f=parts(v,f,0. if FIX.get(name) else KEEP.get(name,keep)); levels=LEVEL.get(name,levels); fixed=FIX.get(name) and FIX[name][1][cKDTree(FIX[name][0]).query(v)[1]]; smooth=1 if fixed is not None else ROUND.get(name,smooth)
    raw=v.copy(); y,x,z=np.radians(turn); Ry=np.array([[np.cos(y),0,np.sin(y)],[0,1,0],[-np.sin(y),0,np.cos(y)]]); Rx=np.array([[1,0,0],[0,np.cos(x),-np.sin(x)],[0,np.sin(x),np.cos(x)]]); Rz=np.array([[np.cos(z),-np.sin(z),0],[np.sin(z),np.cos(z),0],[0,0,1]])
    v=v@(Rz@Rx@Ry).T; size=np.ptp(v,axis=0); v=(v-[(v[:,0].max()+v[:,0].min())/2,(v[:,1].max()+v[:,1].min())/2,(v[:,2].max()+v[:,2].min())/2])/size.max()
    mid=((raw.max(0)+raw.min(0))/2,size.max()); W=adj(f,len(v)); v=taubin(v,W,smooth); n=normals(v,f); ns=n.copy()
    for _ in range(6): ns=.4*ns+.6*(W@ns); ns/=np.linalg.norm(ns,axis=1,keepdims=True)+1e-12
    print(name,len(v),len(f),'loaded',round(time.time()-t0,1)); G=shape(v,ns,f,W,SOFT.get(name,14)); k1,k2,most,least=principal(G,ns); k1f=k1; print('curvature',round(time.time()-t0,1))
    # the direction as a tensor, trusted where the form bends one way more than the other; spread into the parts where it does not
    an=(np.abs(k1)-np.abs(k2)); sure=an/(np.abs(k1)+np.abs(k2)+1.5); T=(least[:,:,None]*least[:,None,:]-most[:,:,None]*most[:,None,:]).reshape(-1,9)*sure[:,None]**1.5*np.minimum(np.abs(k1)/8,1)[:,None]
    from scipy.sparse.csgraph import dijkstra
    r0,pull=ROOT.get(name,((0,0,0),0.)); e3=np.vstack([f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]]); g_=sp.csr_matrix((np.linalg.norm(v[e3[:,0]]-v[e3[:,1]],axis=1),(e3[:,0],e3[:,1])),(len(v),len(v)))
    d0=np.linalg.norm(v-np.array(r0),axis=1); src0=np.argsort(d0)[:40]; geo=dijkstra(g_,False,indices=src0,min_only=True); bad=~np.isfinite(geo); geo[bad]=d0[bad]
    if fixed is not None: geo=fixed.astype(float)
    if name=='skull': geo=d0.copy()                                   # jaw and teeth are bodies of their own: the colour goes on over the gaps
    for _ in range(25 if fixed is None else 2): geo=.4*geo+.6*(W@geo)
    A_,B_,C_=v[f[:,0]],v[f[:,1]],v[f[:,2]]; fn=np.cross(B_-A_,C_-A_); a2=np.maximum((fn*fn).sum(1,keepdims=True),1e-24)
    gf=(geo[f[:,0]][:,None]*np.cross(fn,C_-B_)+geo[f[:,1]][:,None]*np.cross(fn,A_-C_)+geo[f[:,2]][:,None]*np.cross(fn,B_-A_))/a2; gv=np.zeros_like(v)
    for k in range(3): np.add.at(gv,f[:,k],gf*np.sqrt(a2))
    for _ in range(8): gv=.4*gv+.6*(W@gv)
    gv-=ns*(gv*ns).sum(1,keepdims=True); gv/=np.linalg.norm(gv,axis=1,keepdims=True)+1e-12; geo=geo/np.percentile(geo,99.5)
    T=T*(1-.75*pull)+pull*.35*(gv[:,:,None]*gv[:,None,:]).reshape(-1,9)
    print('field',round(time.time()-t0,1)); src=T.copy(); wt=np.linalg.norm(src,axis=1,keepdims=True); 
    for _ in range(90): T=(W@T)*.985+src*.15
    T=T.reshape(-1,3,3); P=np.eye(3)-ns[:,:,None]*ns[:,None,:]; e,vec=np.linalg.eigh(P@T@P); d=vec[:,:,2]; d-=ns*(d*ns).sum(1,keepdims=True); d/=np.linalg.norm(d,axis=1,keepdims=True)+1e-12
    print('spread',round(time.time()-t0,1)); ao,tk=seen(v,ns,f); 
    for _ in range(3): ao=.4*ao+.6*(W@ao); tk=.4*tk+.6*(W@tk)
    print('curvature, shade, thickness',round(time.time()-t0,1)); nb=neighbours(f,len(v)); edge=np.median(np.linalg.norm(v[f[:,0]]-v[f[:,1]],axis=1)); rng=np.random.default_rng(1)
    op,on=np.zeros((0,3)),np.zeros((0,3)); P_,N_,S_,L_=[],[],[0],[]
    Gf=shape(v,n,f,W,3); kf,_,_,lf=principal(Gf,n); hot=np.abs(kf)>max(np.percentile(np.abs(kf),EDGE.get(name,95)),30)       # its edges and creases: a line of their own
    fh=np.flatnonzero(hot[f].all(1)); fh=fh[np.argsort(-np.abs(kf)[f[fh]].mean(1))]; TT=(lf[:,:,None]*lf[:,None,:]).reshape(-1,9)*np.abs(kf)[:,None]**2
    for _ in range(24): TT=.3*TT+.7*(W@TT)
    e2,vc=np.linalg.eigh(TT.reshape(-1,3,3)); de=vc[:,:,2]*np.clip(e2[:,2:]/(np.percentile(e2[:,2],93)),0,1)
    print('edges begin',round(time.time()-t0,1)); p,q,b=trace(v,ns,f,nb,de,fh,np.full(len(v),.016),0.,.8,EDGEMIN.get(name,45),2500,.003,1_600_000,op,on,.8); print('edges',len(b)-1,len(p),round(time.time()-t0,1))
    if RIM.get(name):
        rp,rn,rl=RIM[name]; r2=(rp-mid[0])/mid[1]; b2=np.r_[0,np.cumsum(rl)]
        if name=='skull': p=np.vstack([p,r2]); q=np.vstack([q,rn]); b=np.r_[b,b2[1:]+b[-1]]
        else: p,q,b=r2,rn,b2
    edge_p,edge_n=p.copy(),q.copy(); P_.append(p); N_.append(q); base=b[-1]; S_+=list(b[1:]); L_+=[3]*(len(b)-1)
    pri=np.abs(k1)*(.3+ao); fp=pri[f].mean(1)
    for lv,(sep,_,lo,hi,_k) in enumerate(levels):
        order=np.argsort(-fp*rng.uniform(.6,1,len(f)))[:9000] if lv==0 else rng.permutation(len(f))
        st=min(.0035,sep*.3); s=np.full(len(v),sep); s*=np.clip(1.25-.5*np.minimum(np.abs(k1)/40,1),.7,1.3)
        p,q,b=trace(v,ns,f,nb,d,order,s,0.,.55,lo,hi,st,1_600_000,op,on,.7)
        op=np.vstack([op,p]+([edge_p] if lv==0 else [])); on=np.vstack([on,q]+([edge_n] if lv==0 else [])); P_.append(p); N_.append(q); S_+=list(b[1:]+base); base=S_[-1]; L_+=[lv]*(len(b)-1); print('level',lv,'lines',len(b)-1,'points',len(p),round(time.time()-t0,1))
    lp,ln,ls,ll=np.vstack(P_),np.vstack(N_),np.array(S_),np.array(L_)
    if name in MIRROR:                                                 # the same on both sides: what is right of the middle, and its mirror image
        P2,N2,B2,L2=[],[],[0],[]
        for i in range(len(ll)):
            a_,b_=ls[i],ls[i+1]; q_=lp[a_:b_]; on_=q_[:,0]>=-.0005
            if ll[i]==0: on_=on_&~calm(q_*mid[1]+mid[0])
            cut=np.flatnonzero(np.diff(np.r_[0,on_.astype(int),0]))
            for x0,x1 in zip(cut[::2],cut[1::2]):
                if x1-x0<(40 if ll[i]==0 else 6): continue
                for m in(1,-1): P2.append(lp[a_+x0:a_+x1]*[m,1,1]); N2.append(ln[a_+x0:a_+x1]*[m,1,1]); B2.append(B2[-1]+x1-x0); L2.append(ll[i])
        lp,ln,ls,ll=np.vstack(P2),np.vstack(N2),np.array(B2),np.array(L2)
    if name in BARE:                                                   # no gold on the shell's column between its spines: there it only makes crumbs
        lo_,hi_,wide=BARE[name]; c=v[(v[:,1]>lo_-.25)&(v[:,1]<lo_-.1)][:,[0,2]].mean(0); P2,N2,B2,L2=[],[],[0],[]
        for i in range(len(ll)):
            q_=lp[ls[i]:ls[i+1]]; on_=np.ones(len(q_),bool) if ll[i] else ~((np.linalg.norm(q_[:,[0,2]]-c,axis=1)<wide)&(q_[:,1]>lo_)&(q_[:,1]<hi_)); cut=np.flatnonzero(np.diff(np.r_[0,on_.astype(int),0]))
            for x0,x1 in zip(cut[::2],cut[1::2]):
                if x1-x0>=(18 if ll[i]==0 else 2): P2.append(q_[x0:x1]); N2.append(ln[ls[i]+x0:ls[i]+x1]); B2.append(B2[-1]+x1-x0); L2.append(ll[i])
        lp,ln,ls,ll=np.vstack(P2),np.vstack(N2),np.array(B2),np.array(L2)
    k0=np.repeat(ll,np.diff(ls))==0; near=cKDTree(lp[k0]).query(v)[0]
    np.savez_compressed(str(TRACED/f'{name}.npz'),v=v.astype('f4'),n=n.astype('f4'),ns=ns.astype('f4'),f=f.astype('i4'),k1=k1.astype('f4'),k2=k2.astype('f4'),fine=k1f.astype('f4'),d=d.astype('f4'),ao=ao.astype('f4'),thick=tk.astype('f4'),near=near.astype('f4'),geo=np.clip(geo,0,1).astype('f4'),lg=np.clip(geo,0,1)[cKDTree(v).query(lp)[1]].astype('f4'),lp=lp.astype('f4'),ln=ln.astype('f4'),ls=ls,ll=ll)
    print('done',round(time.time()-t0,1),'thick',np.percentile(tk,[5,50,95]).round(3),'ao',np.percentile(ao,[5,50,95]).round(2),'k1',np.percentile(np.abs(k1),[50,95]).round(1))
if __name__=='__main__':
    TRACED.mkdir(parents=True,exist_ok=True); bake(sys.argv[1],tuple(map(float,sys.argv[2:5])) if len(sys.argv)>4 else TURN.get(sys.argv[1],(0,0,0)))

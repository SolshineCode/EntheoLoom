"""Our own human skull, second build: bone from rounded solids after anatomical measures (cm, y up, face to +z), every tooth a body of its own with its root. No scan of a person."""
import os; os.environ.setdefault('OMP_NUM_THREADS','2')
import numpy as np,sys,time
from scipy.interpolate import CubicSpline
from skimage.measure import marching_cubes
H=float(sys.argv[1]) if len(sys.argv)>1 else .16; HERE=os.path.dirname(os.path.abspath(__file__)); t0=time.time()
xs=np.arange(H/2,8.6,H,'f4'); ys=np.arange(-13.4,11,H,'f4'); zs=np.arange(-11.8,10,H,'f4'); X,Y,Z=np.meshgrid(xs,ys,zs,indexing='ij')      # one half; the other is its mirror image
def U(a,b,k): h=np.maximum(k-np.abs(a-b),0)/k; return np.minimum(a,b)-h*h*h*k/6
def S(a,b,k): return -U(-a,b,k)
def ell(c,r):
    x,y,z=X-c[0],Y-c[1],Z-c[2]; k0=np.sqrt((x/r[0])**2+(y/r[1])**2+(z/r[2])**2); k1=np.sqrt((x/r[0]**2)**2+(y/r[1]**2)**2+(z/r[2]**2)**2)+1e-9; return k0*(k0-1)/k1
def ell2(c,r): return np.minimum(ell(c,r),ell((-c[0],c[1],c[2]),r))
def caps(A,B,ra,rb=None,flat=(1,1,1),k=.0):
    """Many rods as one body: A, B n x 3."""
    A,B=np.atleast_2d(np.array(A,'f4')),np.atleast_2d(np.array(B,'f4')); ra=np.broadcast_to(np.asarray(ra,'f4'),len(A)); rb=ra if rb is None else np.broadcast_to(np.asarray(rb,'f4'),len(A)); out=np.full(X.shape,9.,'f4')
    for a,b,r,q in zip(A,B,ra,rb):
        m=max(r,q)+1.6; lo,hi=np.minimum(a,b)-m,np.maximum(a,b)+m; s=tuple(slice(np.searchsorted(g,l),np.searchsorted(g,h)) for g,l,h in zip((xs,ys,zs),lo,hi)); x,y,z=X[s]-a[0],Y[s]-a[1],Z[s]-a[2]; d=b-a; t=np.clip((x*d[0]+y*d[1]+z*d[2])/(d@d+1e-9),0,1)
        v=np.sqrt(((x-t*d[0])/flat[0])**2+((y-t*d[1])/flat[1])**2+((z-t*d[2])/flat[2])**2)-(r+(q-r)*t); out[s]=U(out[s],v,k) if k else np.minimum(out[s],v)
    return out
def spl(P,n):
    P=np.array(P,float); t=np.r_[0,np.cumsum(np.linalg.norm(np.diff(P[:,:3],axis=0),axis=1))]; return CubicSpline(t,P)(np.linspace(0,t[-1],n))
def tube(P,n=14,flat=(1,1,1),k=.25): q=spl(P,n); return caps(q[:-1,:3],q[1:,:3],q[:-1,3],q[1:,3],flat,k)       # points with a radius each
def sheet(P,Q,n=30,k=.3,flat=(1,1,1)): p,q=spl(P,n),spl(Q,n); return caps(p[:,:3],q[:,:3],p[:,3],q[:,3],flat,k)        # a wall between two curves
# ---- the vault
d=ell((0,3.1,-1.7),(6.75,6.3,8.75)); d=U(d,ell2((3.0,4.0,-3.4),(4.15,4.5,5.0)),1.6); d=U(d,ell((0,2.6,3.3),(5.1,5.2,4.35)),2.4); d=U(d,ell((0,-.3,-7.3),(4.1,3.1,3.0)),2.2); d=U(d,ell((0,-2.3,-2.8),(4.9,2.4,5.4)),1.6); d=S(d,ell((8.3,.4,2.4),(2.3,4.3,3.4)),1.6)
d=U(d,caps((5.6,-2.9,-3.0),(5.2,-5.3,-2.4),1.25,.55),1.3)
# ---- the middle of the face as one mass, out of which the sockets are cut
f=ell((2.9,-1.0,4.1),(2.75,3.0,3.15)); f=U(f,ell((0,-1.2,4.6),(2.4,3.4,2.75)),1.0); f=U(f,ell((0,-4.6,4.2),(3.05,2.7,2.7)),1.0); d=U(d,f,1.1)
d=U(d,tube([(0,.75,7.25,.42),(1.5,.95,7.35,.50),(3.1,1.30,7.05,.48),(4.6,.75,6.1,.50),(5.15,-.35,5.3,.50)],16),1.7)            # brow, no spectacles: it melts into the forehead
d=U(d,tube([(5.15,-.35,5.3,.50),(5.2,-1.7,5.1,.52),(4.9,-2.9,5.55,.75),(3.7,-3.25,6.35,.62),(2.4,-2.85,6.75,.45),(1.35,-1.5,6.95,.36),(1.1,.1,7.05,.40)],22),1.25)
d=U(d,tube([(4.5,-3.35,5.75,.80),(5.4,-3.2,4.75,.72),(6.1,-3.0,3.3,.55),(6.5,-2.75,1.6,.46),(6.55,-2.5,-.2,.46),(6.2,-2.3,-1.9,.62)],24,(.62,1.05,1)),.6)      # cheek and arch, one line
d=U(d,ell((4.35,-3.05,5.25),(1.35,1.15,1.05)),1.1); d=U(d,sheet([(4.6,-3.5,5.2,.6),(3.75,-4.7,4.85,.6),(3.0,-6.1,4.3,.5)],[(3.0,-3.6,5.6,.6),(2.6,-4.8,5.5,.6),(2.3,-6.2,5.3,.5)],12),1.3)
# ---- the nose
d=U(d,sheet([(0,.35,7.35,.34),(0,-.7,7.75,.30),(0,-1.85,8.45,.20)],[(1.0,.1,7.1,.34),(1.1,-1.0,7.05,.34),(1.35,-2.4,7.0,.34)],12),.5); d=U(d,tube([(1.35,-2.2,7.0,.36),(1.5,-3.6,6.95,.40),(1.45,-5.2,6.6,.44)],8),1.3)
# ---- the upper jaw's arch
def arch(a,w,fr,zb): a=np.asarray(a,float); return w*np.sin(a),zb+(fr-zb)*np.cos(a)**.85
aa=np.linspace(0,1.45,9); ux,uz=arch(aa,2.72,6.75,1.9); d=U(d,sheet([(x,-7.02,z,.44) for x,z in zip(ux,uz)],[(x*.96,-5.2,z*.98,.5) for x,z in zip(ux,uz)],34),.7)
# ---- hollows
dep=np.clip((Z-.6)/(6.4-.6),0,1.25)**.62; cx=3.12-(6.4-Z)*.27; ca,sa=np.cos(np.radians(-11)),np.sin(np.radians(-11)); ex,ey=X-cx,Y+1.0; ex,ey=ca*ex+sa*ey,-sa*ex+ca*ey; eye=((np.abs(ex/1.98)**2.9+np.abs(ey/1.70)**2.9)**(1/2.9)-dep)*1.55; eye=np.maximum(eye,.7-Z); d=S(d,eye,.38)
np_=lambda c,r:(np.sqrt(((X-c[0])/r[0])**2+((Y-c[1])/r[1])**2)-1)*min(r); nose=U(np.minimum(np_((.50,-4.35),(.70,.72)),np_((-.50,-4.35),(.70,.72))),np_((0,-3.05),(.56,1.35)),.75); nose=np.maximum(nose,4.6-Z); d=S(d,nose,.22)
d=np.minimum(d,caps((0,-2.4,5.4),(0,-4.9,5.7),.09)); d=U(d,caps((0,-5.12,6.6),(0,-4.92,7.45),.30,.07),.3)
d=S(d,ell((2.75,-4.9,6.95),(.75,1.05,.62)),.8); d=S(d,ell((0,-6.6,1.9),(1.9,1.5,3.4)),.6)
# ---- the lower jaw: a wall between its lower border and the row of teeth, then the branch with its two horns
lx,lz=arch(aa,2.55,6.35,1.7); low=[(0,-11.75,6.55,.52),(1.3,-11.8,6.35,.52),(2.55,-11.55,5.2,.47),(3.55,-11.1,3.4,.45),(4.25,-10.55,1.5,.45),(4.7,-9.75,-.1,.46)]; top=[(0,-9.35,6.3,.40),(1.15,-9.35,5.95,.40),(2.0,-9.35,4.75,.42),(2.5,-9.3,3.1,.46),(3.1,-9.15,1.7,.48),(4.1,-8.6,.8,.42)]
j=sheet(low,top,40,.35); j=U(j,ell((0,-11.5,6.75),(1.05,.6,.5)),1.1); j=U(j,ell2((1.0,-11.85,6.6),(.55,.42,.45)),.6); j=S(j,ell((0,-10.45,7.35),(2.0,.5,.62)),.7)
j=U(j,sheet([(4.75,-9.85,-.35,.40),(5.0,-8.7,-1.0,.36),(5.25,-7.2,-1.2,.33),(5.45,-6.0,-1.3,.33)],[(4.15,-9.2,1.6,.38),(4.55,-8.2,2.0,.33),(4.95,-7.0,1.85,.30),(5.15,-6.0,1.6,.28)],16,.3),.55)
j=U(j,tube([(5.4,-6.2,-1.15,.42),(5.6,-5.1,-1.4,.36),(5.75,-4.2,-1.55,.42)],6),.5); j=U(j,ell((5.75,-3.95,-1.5),(.95,.42,.45)),.3); j=U(j,tube([(5.1,-6.2,1.3,.42),(5.25,-5.0,1.5,.30),(5.3,-4.1,1.35,.14)],7),.5)
# ---- teeth: neck, crown, root, turned to stand on their arch
def tooth(kind,w,hc,dp,root,n=28,m=30):
    s=np.linspace(-1,1,m); V=[]
    for t in s:
        if t<0: r=(1-(-t)**2.2)**.8; hw,hd,y=w*.36*r+1e-4,dp*.42*r+1e-4,-t*-1*root*1.0
        else:
            u=t; bulge=np.interp(u,[0,.35,.8,1],[.36,.45,.49,.46] if kind=='i' else [.36,.47,.40,.10] if kind=='c' else [.40,.48,.47,.36]); thin=np.interp(u,[0,.3,.8,1],[.42,.47,.24,.10] if kind=='i' else [.42,.50,.32,.10] if kind=='c' else [.42,.49,.46,.30]); hw,hd,y=w*bulge,dp*thin,u*hc
        th=np.linspace(0,2*np.pi,n,endpoint=False); e=2/2.7; c_,s_=np.cos(th),np.sin(th); x=hw*np.sign(c_)*np.abs(c_)**e; z=hd*np.sign(s_)*np.abs(s_)**e; yy=np.full(n,y)
        if kind=='m' and t>.8: yy=yy+.07*np.cos(2*th)*(t-.8)/.2
        V.append(np.stack([x,yy,z],1))
    V=np.stack(V); yc=V[-1].mean(0)+[0,.03 if kind!='m' else -.10,0]; v=np.vstack([V.reshape(-1,3),V[0].mean(0)-[0,.02,0],yc]); g=np.arange(m*n).reshape(m,n); a,b=g[:-1],g[1:]; q=[np.stack([a,b,np.roll(b,-1,1)],-1).reshape(-1,3),np.stack([a,np.roll(b,-1,1),np.roll(a,-1,1)],-1).reshape(-1,3),np.stack([np.full(n,m*n),g[0],np.roll(g[0],-1)],1),np.stack([np.full(n,m*n+1),np.roll(g[-1],-1),g[-1]],1)]
    return v,np.vstack(q)
UP=[('i',.92,1.10,.70,1.25),('i',.72,.97,.62,1.2),('c',.82,1.18,.80,1.6),('m',.70,.84,.90,1.3),('m',.67,.80,.90,1.3),('m',1.02,.74,1.08,1.2),('m',.96,.70,1.08,1.1)]; LO=[('i',.58,.95,.60,1.15),('i',.64,.95,.62,1.2),('c',.68,1.04,.76,1.5),('m',.70,.86,.80,1.3),('m',.72,.82,.85,1.3),('m',1.10,.76,1.0,1.2),('m',1.04,.72,1.0,1.1)]
TV=[];TF=[];RP=[];RN=[];RL=[]; off=0
def row(spec,w,fr,zb,gum,sgn,lean):
    global off
    a=np.linspace(0,1.5,600); x,z=arch(a,w,fr,zb); L=np.r_[0,np.cumsum(np.hypot(np.diff(x),np.diff(z)))]; at=.012
    for kind,wd,hc,dp,root in spec:
        i=np.searchsorted(L,at+wd/2); at+=wd+.02; tx,tz=x[i+1]-x[i],z[i+1]-z[i]; n=np.hypot(tx,tz); tx,tz=tx/n,tz/n; o=np.array([-tz,0,tx]); v,f=tooth(kind,wd,hc,dp,root); v=v.copy(); v[:,1]*=-sgn; f=f if sgn<0 else f[:,::-1]
        up=v[:,1]*-sgn; v[:,2]+=lean*up; P=np.stack([x[i]+v[:,0]*tx+v[:,2]*o[0],gum+v[:,1],z[i]+v[:,0]*tz+v[:,2]*o[2]],1)
        # the outline on its front
        th=np.linspace(np.radians(-28),np.radians(208),61); uu=np.sign(np.cos(th))*np.abs(np.cos(th))**.62; hh=.5+.5*np.sign(np.sin(th))*np.abs(np.sin(th))**.62; wk=np.interp(hh,[0,.35,.8,1],[.34,.44,.48,.43] if kind=='i' else [.34,.46,.36,.12] if kind=='c' else [.38,.46,.45,.36]); dk=np.interp(hh,[0,.3,.8,1],[.42,.47,.24,.10] if kind=='i' else [.42,.50,.32,.10] if kind=='c' else [.42,.49,.46,.30]); h2=.04+.92*hh
        lx_=uu*wk*wd; lv=dk*dp*np.sqrt(np.maximum(1-(np.abs(uu)*.9)**3,.1))+lean*h2*hc+.02; R=np.stack([x[i]+lx_*tx+lv*o[0],gum-sgn*h2*hc,z[i]+lx_*tz+lv*o[2]],1)
        for m in(1,-1): TV.append(P*[m,1,1]); TF.append((f if m>0 else f[:,::-1])+off); off+=len(P); RP.append(R*[m,1,1]); RN.append(np.tile(o*[m,1,1],(61,1))); RL.append(61)
row(UP,2.95,7.0,1.9,-7.18,1,.10); row(LO,2.55,6.50,1.75,-9.12,-1,.06)
bone=np.minimum(d,j); full=np.concatenate([bone[::-1],bone],0); XX=np.r_[-xs[::-1],xs]
g=(Y>3.0); wob=.24*np.sin(Y*5.1)+.16*np.sin(Y*11.7+1)+.18*np.sin(X*6.3); se=np.exp(-((Z-1.6-wob+.10*X**1.2)/.10)**2)*g; se=np.maximum(se,np.exp(-((X-.0+.0*Z)/.09)**2)*(Y>5)*(Z<1.6)*(Z>-8.2)); full=full+.04*np.concatenate([se[::-1],se],0)
v,f,_,_=marching_cubes(full,0.,spacing=(H,)*3); v=v+[XX[0],ys[0],zs[0]]; a,b,c=v[f[:,0]],v[f[:,1]],v[f[:,2]]; f=f if (a*np.cross(b,c)).sum()>0 else f[:,::-1]
import scipy.sparse as sp; from scipy.sparse.csgraph import connected_components
def M(y0,y1,fn): q=v[(v[:,1]>y0)&(v[:,1]<y1)]; return float(fn(q))
half=lambda q:2*np.abs(q[:,0]).max(); T_=np.vstack(TV)
print('bone triangles',len(f),'teeth',len(TV),'seconds',round(time.time()-t0,1))
for n,val,lo,hi in(('length of the vault',M(-3,9,lambda q:np.ptp(q[:,2])),17,19.5),('breadth of the vault',M(1,9,half),13,15),('across the cheek arches',M(-3.7,-1.8,half),12.4,14.2),('angles of the jaw',M(-10.6,-9.2,half),9.2,11),('chin to crown',float(np.ptp(v[:,1])),20,23),('nasion to chin',.35-float(v[:,1].min()),11,13),('sockets over nose width',3.96/(2*(.5+.70)),1.4,1.9)): print(f'  {n}: {val:.1f} ({lo} to {hi})','ok' if lo<=val<=hi else 'NOT RIGHT')
import fast_simplification as fs
if len(f)>175000: v,f=fs.simplify(v.astype('f4'),f.astype('i4'),target_count=150000,agg=3)
f=np.vstack([f,np.vstack(TF)+len(v)]); v=np.vstack([v,T_]); np.savez(os.path.join(sys.argv[2] if len(sys.argv)>2 else '.','skull.npz'),v=v,f=f,rp=np.vstack(RP),rn=np.vstack(RN),rl=np.array(RL)); print('all',len(f),'seconds',round(time.time()-t0,1))

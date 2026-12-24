"""Our own rose: petals that grow round in the golden angle, close in the middle, open and rolled outside. Opens to +z."""
import numpy as np,os,sys
HERE=os.path.dirname(os.path.abspath(__file__)); rng=np.random.default_rng(5); V=[];F=[];RP=[];RN=[];RL=[];A=[];off=0; N=30; nu,nv=46,40
for i in range(N):
    t=i/(N-1); phi=i*2.39996+rng.normal()*.10; L=.30+.30*t+.02*rng.normal(); W=.34+.52*t; beta=np.radians(4+66*t**1.25+rng.normal()*3); roll=np.radians(20+95*t**.8)
    s=np.linspace(0,1,nu); v=np.linspace(-1,1,nv); ang=beta*(.25+.95*s**1.1)+roll*np.clip((s-.70)/.30,0,1)**2; ds=L/(nu-1)
    rho=.012+.075*t+np.r_[0,np.cumsum(np.sin(ang[1:])*ds)]; y=-.10*t+np.r_[0,np.cumsum(np.cos(ang[1:])*ds)]
    w=W*np.clip(s,0,1)**.55*(1-.30*np.clip((s-.6)/.4,0,1)**2); R=np.maximum(rho,.085+.16*t*s)
    P=np.zeros((nu,nv,3))
    for k,x in enumerate(v):
        cut=1-.10*np.abs(x)**2.6-.035*np.exp(-(x/.16)**2)*(t>.35); q=np.clip(s*cut,0,1); r_=np.interp(q,s,rho); y_=np.interp(q,s,y); w_=np.interp(q,s,w); R_=np.interp(q,s,R)
        a=np.clip(x*w_/R_*.62,-2.0,2.0); r_=r_+(.020*np.sin(4.6*x+i)+.012*np.sin(9.7*x+2*i))*q**5*(.3+t)+.05*t*q*x*x*0; r_=r_+R_*(1-np.cos(a*.0))
        P[:,k]=np.stack([r_*np.cos(phi+a),r_*np.sin(phi+a),y_],1)
    du=np.gradient(P,axis=0); dv=np.gradient(P,axis=1); n=np.cross(du,dv); n/=np.linalg.norm(n,axis=2,keepdims=True)+1e-9; h=.0045*np.minimum(1,1.15-s)[:,None,None]*np.minimum(1,1.12-np.abs(v))[None,:,None]
    a,b=(P+n*h).reshape(-1,3),(P-n*h).reshape(-1,3); g=np.arange(nu*nv).reshape(nu,nv); q=np.stack([g[:-1,:-1],g[1:,:-1],g[1:,1:],g[:-1,1:]],-1).reshape(-1,4); f=np.vstack([q[:,[0,1,2]],q[:,[0,2,3]]]); M=nu*nv
    rim=np.r_[g[0],g[1:,-1],g[-1,-2::-1],g[-2:0:-1,0]]; r2=np.roll(rim,-1); side=np.vstack([np.stack([rim,r2,r2+M],1),np.stack([rim,r2+M,rim+M],1)])
    gi=np.r_[g[6:,1],g[-1,2:-2],g[:5:-1,-2]]; RP.append(((P+n*(h+.0012)).reshape(-1,3))[gi]); RN.append(n.reshape(-1,3)[gi]); RL.append(len(gi))
    V.append(np.vstack([a,b])); F.append(np.vstack([f,f[:,::-1]+M,side])+off); off+=2*M; A.append(np.tile(np.repeat(s,nv),2)*(.55+.45*t))
v,f=np.vstack(V),np.vstack(F); np.savez(os.path.join(sys.argv[1] if len(sys.argv)>1 else '.','rose.npz'),v=v,f=f,along=np.concatenate(A),rp=np.vstack(RP),rn=np.vstack(RN),rl=np.array(RL)); print(len(v),len(f),np.ptp(v,axis=0))

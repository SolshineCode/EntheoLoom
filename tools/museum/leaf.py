"""Our own rose leaf: a midrib, a toothed edge, side veins; it bends. Grows along +y, faces +z."""
import numpy as np,os,sys
HERE=os.path.dirname(os.path.abspath(__file__)); nu,nv=90,41; s=np.linspace(0,1,nu); v=np.linspace(-1,1,nv); w=.30*np.sin(np.pi*np.clip(s,0,1)**.8)**.85*(1-.1*s)+.004
P=np.zeros((nu,nv,3)); 
for k,x in enumerate(v):
    saw=1-.10*abs(x)**8*((s*13)%1.); P[:,k]=np.stack([x*w*saw,s+.05*abs(x)*w*2,-.30*(s-.35)**2+.22*(abs(x)*w)**1.3+.016*np.cos(2*np.pi*(s*9-abs(x)*1.3))*abs(x)*(w/.3)],1)
du,dv=np.gradient(P,axis=0),np.gradient(P,axis=1); n=np.cross(dv,du); n/=np.linalg.norm(n,axis=2,keepdims=True)+1e-9; h=.006; a,b=(P+n*h).reshape(-1,3),(P-n*h).reshape(-1,3); g=np.arange(nu*nv).reshape(nu,nv); q=np.stack([g[:-1,:-1],g[:-1,1:],g[1:,1:],g[1:,:-1]],-1).reshape(-1,4); f=np.vstack([q[:,[0,1,2]],q[:,[0,2,3]]]); M=nu*nv
rim=np.r_[g[0],g[1:,-1],g[-1,-2::-1],g[-2:0:-1,0]]; r2=np.roll(rim,-1); f=np.vstack([f,f[:,::-1]+M,np.stack([rim,r2+M,r2],1),np.stack([rim,rim+M,r2+M],1)])
L=[g[:,nv//2]]+[g[1:,0],g[1:,-1]]; V3=(P+n*(h+.002)).reshape(-1,3); R=[V3[i] for i in L]; N=[n.reshape(-1,3)[i] for i in L]
for k in range(1,12):                                                 # side veins, from the midrib to the edge
    for m in(-1,1):
        t=np.linspace(0,.96,24); si=np.clip(k/13+.10*t**.8,0,1)*(nu-1); vi=(m*t+1)/2*(nv-1); i0,j0=np.minimum(si.astype(int),nu-2),np.minimum(vi.astype(int),nv-2); fi,fj=(si-i0)[:,None],(vi-j0)[:,None]; bl=lambda A:(A[i0,j0]*(1-fi)+A[i0+1,j0]*fi)*(1-fj)+(A[i0,j0+1]*(1-fi)+A[i0+1,j0+1]*fi)*fj; R.append(bl(P)+bl(n)*(h+.002)); N.append(bl(n))
np.savez(os.path.join(sys.argv[1] if len(sys.argv)>1 else '.','leaf.npz'),v=np.vstack([a,b]),f=f,along=np.tile(np.repeat(s,nv)*.5+.5*np.tile(np.abs(v),nu),2),rp=np.vstack(R),rn=np.vstack(N),rl=np.array([len(x) for x in R])); print('leaf',len(f))

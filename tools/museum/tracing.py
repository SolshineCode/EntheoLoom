"""The walk over the triangles, compiled: neighbours of each triangle, and lines that follow a field of directions and keep a distance from each other (after Jobard and Lefer)."""
import numpy as np
from numba import njit
@njit(cache=True)
def neighbours(f,n):
    d={}; out=-np.ones((len(f),3),np.int64)
    for i in range(len(f)):
        for k in range(3):
            a,b=f[i,k],f[i,(k+1)%3]; key=min(a,b)*n+max(a,b)
            if key in d:
                j=d[key]; g,h=j//3,j%3; out[i,k]=g
                if out[g,h]<0: out[g,h]=i
            else: d[key]=i*3+k
    return out
@njit(cache=True)
def trace(v,vn,f,nb,dirs,seeds_f,sep,width,test,least,most,step,cap,oldp,oldn,turn):
    lo=np.array([v[:,0].min(),v[:,1].min(),v[:,2].min()])-.02; cell=sep.max()*1.001; dim=np.array([int((v[:,k].max()+.02-lo[k])/cell)+3 for k in range(3)])
    head=-np.ones(dim[0]*dim[1]*dim[2],np.int64); P=np.empty((cap,3)); Q=np.empty((cap,3)); nxt=np.empty(cap,np.int64); own=np.empty(cap,np.int64); cnt=0
    def _(): return 0
    for i in range(len(oldp)):
        c0=int((oldp[i,0]-lo[0])/cell)+1; c1=int((oldp[i,1]-lo[1])/cell)+1; c2=int((oldp[i,2]-lo[2])/cell)+1; h=(c0*dim[1]+c1)*dim[2]+c2
        P[cnt]=oldp[i]; Q[cnt]=oldn[i]; nxt[cnt]=head[h]; head[h]=cnt; own[cnt]=-1; cnt+=1
    starts=[0]; outp=np.empty((cap,3)); outn=np.empty((cap,3)); no=0
    buf=np.empty((2,most+2,3)); bn=np.empty((2,most+2,3)); lens=np.zeros(2,np.int64)
    for s in range(len(seeds_f)):
        fs=seeds_f[s]; ps=(v[f[fs,0]]+v[f[fs,1]]+v[f[fs,2]])/3; ds=sep[f[fs,0]]
        def_near=False
        for way in range(2):
            fc=fs; p=ps.copy(); cur=dirs[f[fc,0]]*(1. if way==0 else -1.); L=0
            while L<most:
                a,b,c=v[f[fc,0]],v[f[fc,1]],v[f[fc,2]]; fn=np.cross(b-a,c-a); ar=np.sqrt((fn*fn).sum())
                if ar<1e-16: break
                fn=fn/ar
                w0=(np.cross(c-b,p-b)*fn).sum()/ar; w1=(np.cross(a-c,p-c)*fn).sum()/ar; w2=1-w0-w1
                d=np.zeros(3); nn=np.zeros(3)
                for k,w in((0,w0),(1,w1),(2,w2)):
                    e=dirs[f[fc,k]]; sg=1. if (e*cur).sum()>=0 else -1.; d+=e*sg*w; nn+=vn[f[fc,k]]*w
                d=d-fn*(d*fn).sum(); l=np.sqrt((d*d).sum())
                if l<.25: break
                d/=l
                if L>0 and (d*cur).sum()<turn: break
                nn/=np.sqrt((nn*nn).sum())+1e-12
                # room left?
                dd=sep[f[fc,0]]*(1. if L==0 and way==0 else test); c0=int((p[0]-lo[0])/cell)+1; c1=int((p[1]-lo[1])/cell)+1; c2=int((p[2]-lo[2])/cell)+1; hit=False
                for x in range(c0-1,c0+2):
                    for y in range(c1-1,c1+2):
                        for z in range(c2-1,c2+2):
                            j=head[(x*dim[1]+y)*dim[2]+z]
                            while j>=0 and not hit:
                                qx=P[j,0]-p[0]; qy=P[j,1]-p[1]; qz=P[j,2]-p[2]
                                if qx*qx+qy*qy+qz*qz<dd*dd and Q[j,0]*nn[0]+Q[j,1]*nn[1]+Q[j,2]*nn[2]>.2: hit=True
                                j=nxt[j]
                if hit: break
                # itself (a spiral that comes back)
                if L>12:
                    for j in range(0,L-10,3):
                        qx=buf[way,j,0]-p[0]; qy=buf[way,j,1]-p[1]; qz=buf[way,j,2]-p[2]
                        if qx*qx+qy*qy+qz*qz<dd*dd*.8 and bn[way,j,0]*nn[0]+bn[way,j,1]*nn[1]+bn[way,j,2]*nn[2]>.2: hit=True; break
                    if hit: break
                buf[way,L]=p; bn[way,L]=nn; L+=1; cur=d; left=step
                for _k in range(24):
                    a,b,c=v[f[fc,0]],v[f[fc,1]],v[f[fc,2]]; fn=np.cross(b-a,c-a); ar=np.sqrt((fn*fn).sum())
                    if ar<1e-16: left=-1; break
                    fn=fn/ar; cur=cur-fn*(cur*fn).sum(); cl=np.sqrt((cur*cur).sum())
                    if cl<1e-6: left=-1; break
                    cur=cur/cl; tm=1e9; ek=-1
                    for k in range(3):
                        A=v[f[fc,k]]; B=v[f[fc,(k+1)%3]]; inn=np.cross(fn,B-A); il=np.sqrt((inn*inn).sum())+1e-20; inn=inn/il; vd=(cur*inn).sum()
                        if vd<-1e-9:
                            t=-((p-A)*inn).sum()/vd
                            if t<tm: tm=t; ek=k
                    tm=max(tm,0.)
                    if tm>=left or ek<0: p=p+cur*left; left=0; break
                    p=p+cur*tm; left-=tm; g=nb[fc,ek]
                    if g<0: left=-1; break
                    fc=g; ce=(v[f[fc,0]]+v[f[fc,1]]+v[f[fc,2]])/3; p=p+(ce-p)*1e-4
                if left!=0: break
            lens[way]=L
            if way==0 and L==0: break
        if lens[0]==0: continue
        tot=lens[0]+lens[1]-1
        if tot<least: continue
        if no+tot>=cap-2 or cnt+tot>=cap-2: break
        b0=no
        for j in range(lens[1]-1,0,-1): outp[no]=buf[1,j]; outn[no]=bn[1,j]; no+=1
        for j in range(lens[0]): outp[no]=buf[0,j]; outn[no]=bn[0,j]; no+=1
        starts.append(no)
        for j in range(b0,no):
            p=outp[j]; h=((int((p[0]-lo[0])/cell)+1)*dim[1]+int((p[1]-lo[1])/cell)+1)*dim[2]+int((p[2]-lo[2])/cell)+1
            P[cnt]=p; Q[cnt]=outn[j]; nxt[cnt]=head[h]; head[h]=cnt; own[cnt]=s; cnt+=1
    return outp[:no],outn[:no],np.array(starts)


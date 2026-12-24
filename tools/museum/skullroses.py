"""Skull with a wreath of roses: our own skull, our own roses, one light."""
import sys,numpy as np,cv2,draw
def T(at,size,face=(0,0,1),spin=0.):
    z=np.array(face,float); z/=np.linalg.norm(z); x=np.cross([0,1,0.01],z); x/=np.linalg.norm(x); y=np.cross(z,x); c,s=np.cos(spin),np.sin(spin); R=np.stack([x,y,z],1)@np.array([[c,-s,0],[s,c,0],[0,0,1]]); M=np.eye(4); M[:3,:3]=R*size; M[:3,3]=at; return M
def scene(D):
    D.things=[]; D.put('skull',rev=1.,gain=[1.15,.66,.34,.42])
    sv,sn=D.lib['skull'].v,D.lib['skull'].n
    def on(a,y,size,lift):
        """The place on the bone at this angle and height, and which way it faces there."""
        y=y-.045*np.cos(np.radians(a)); a_=np.degrees(np.arctan2(sv[:,0],sv[:,2]+.03)); m=(np.abs((a_-a+180)%360-180)<4)&(np.abs(sv[:,1]-y)<.018); r=np.hypot(sv[m,0],sv[m,2]+.03); k=r>r.max()-.02
        p,n=sv[m][k].mean(0),sn[m][k].mean(0); n=n/np.linalg.norm(n); return p+n*(lift*size+.004),n
    k=0
    for a,y,out,size,up in[(m*a,y,o,z,u) for a,y,o,z,u in((27,.262,.035,.215,.45),(72,.250,.045,.225,.40),(114,.255,.045,.175,.35),(150,.26,.04,.165,.35),
                            (49,.345,.03,.13,.8),(48,.175,.055,.125,-.05),(95,.335,.02,.13,.8),(96,.175,.055,.115,-.1),(13,.352,.035,.125,.9),(137,.18,.05,.11,-.1),(136,.335,.02,.12,.8)) for m in(1,-1)]+[(0,.262,.045,.165,.35),(0,.178,.052,.085,.0)]:
        p,f=on(a+1.5*np.sin(7*k),y+.006*np.cos(5*k),size,.115 if abs(a)<90 else .045); M=T(p,size,f+[0,up*.45,0],k*1.7); M[:3,2]*=.62; t=.50+.36*abs(a)/156+.02*(k%3); D.put('rose',M,phase=-t,widen=1.25 if size>.15 else 1.9).wake=t
        for q in range(6 if size>.18 else 4 if size>.12 else 0):    # leaves behind it, so that its back is never bare
            L=T(p-f*.09*size,size*.62,f+[0,up*.45,0],q*2*np.pi/(6 if size>.18 else 4)+k); L[:3,3]+=L[:3,1]*.62; L[:3,2]*=1.; D.put('leaf',L,phase=-t,widen=1.7).wake=t+.03
        k+=1
    for a,y,out,size,spin,up in((39,.36,.0,.17,-.5,.5),(60,.37,.0,.16,-.9,.6),(66,.15,.045,.15,3.5,-.1),(84,.36,.01,.17,-.7,.5),(84,.15,.05,.15,2.9,-.1),(106,.36,.01,.16,-.8,.5),(108,.15,.05,.14,3.2,-.1),(20,.39,-.02,.13,-.6,.9),(127,.36,.01,.15,-.6,.5)):
        for m in(1,-1):
            p,f=on(m*a,y,size,.03); M=T(p,size,f+[0,up*.4,0],m*spin); M[:3,3]+=M[:3,1]*.35; D.put('leaf',M,phase=-.6,widen=1.6).wake=.62+.02*(k%7); k+=1
    D.axis=(0,.03,0); D.see=.04; D.k=(1.,.42,1.,1.); D.gain=[1.15,.66,.34,.85]; D.anim=anim
def anim(D,age):
    """The light runs up from the jaw; the roses wake one after another; the lights in the sockets breathe."""
    for x in D.things:
        t=getattr(x,'wake',None)
        if t is not None: d=(age-t+.5)%1.-.5; x.light=(.95 if x.o.name=='rose' else .8)+(.85 if x.o.name=='rose' else .5)*(np.exp(-(d/.07)**2) if d<0 else np.exp(-(d/.24)**2))
    b=.20+.09*np.sin(2*np.pi*(age-.15)); D.sparks=[((.118,.018,.17),.15,b,(.27,0,1)),((-.118,.018,.17),.15,b,(-.27,0,1))]
if __name__=='__main__':
    D=draw.Draw(); scene(D); D.cam(float(sys.argv[2]),float(sys.argv[3]),float(sys.argv[4])); a=D.frame(float(sys.argv[5]) if len(sys.argv)>5 else .1); cv2.imwrite(sys.argv[1],draw.picture(a)); print(draw.STATS(a,D))

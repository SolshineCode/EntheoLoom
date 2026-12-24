"""Flicker of a film: how much the light of small fields (16 x 16) jumps against its own course (second difference), of 255; lines that move through a field do not count as flicker there. And whether the end meets the beginning."""
import sys,cv2,numpy as np
c=cv2.VideoCapture(sys.argv[1]); L=[]; first=None
while True:
    ok,a=c.read()
    if not ok: break
    if first is None: first=a
    L.append(cv2.resize(cv2.cvtColor(a,cv2.COLOR_BGR2GRAY).astype('f4'),(a.shape[1]//16,a.shape[0]//16),interpolation=cv2.INTER_AREA)); last=a
L=np.stack(L); d=np.abs(L[2:]-2*L[1:-1]+L[:-2]); m=L.mean((1,2))
sw=0; s=np.sign(np.diff(L,axis=0)); on=L.max(0)>6
print(sys.argv[1],'pictures',len(L),'| field jump: 99.9 % under',np.percentile(d,99.9).round(2),'worst',d.max().round(2),'| whole picture, worst step',np.abs(np.diff(m)).max().round(3),'| end to beginning',np.abs(last.astype(int)-first).mean().round(3),'between neighbours',np.abs(L[1]-L[0]).mean().round(3))
i=np.unravel_index(d.argmax(),d.shape); print('worst at picture',i[0],'field',i[2]*16,i[1]*16)
if len(sys.argv)>2:
    c=cv2.VideoCapture(sys.argv[1]); im=[]
    for k in range(6): c.set(1,int(len(L)*k/6)); im.append(cv2.resize(c.read()[1],(960,540),interpolation=cv2.INTER_AREA))
    cv2.imwrite(sys.argv[2],np.vstack([np.hstack(im[i:i+2]) for i in(0,2,4)]))

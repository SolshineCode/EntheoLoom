"""python film.py NAME SECONDS SUB LIMIT : a film in pieces. Goes on where the last piece ended, stops after LIMIT seconds; joins the pieces when all are there."""
from place import WORK
import sys,time,math,glob,os,subprocess,imageio_ffmpeg,draw,skullroses
F=imageio_ffmpeg.get_ffmpeg_exe(); name,sec,sub,limit=sys.argv[1],float(sys.argv[2]),int(sys.argv[3]),float(sys.argv[4]); N=int(sec*60); t0=time.time(); dir_=str(WORK/f'pieces_{name}'); os.makedirs(dir_,exist_ok=True)
def dog(D): D.put('fossil_dog'); q=draw.SET['fossil_dog']; D.sparks,D.axis=q['sparks'],q['axis']
FILMS=dict(skullroses=(skullroses.scene,lambda u:(.46*math.sin(u),.05+.03*math.sin(u+1.2),3.45),2),dog=(dog,lambda u:(1.08+.42*math.sin(u),.10+.04*math.sin(u+1.2),2.55),2))
scene,cam,rounds=FILMS[name]; done=sorted(glob.glob(dir_+'/p*.mp4')); at=int(done[-1].split('_')[-1][:-4]) if done else 0
if at<N:
    D=draw.Draw(); scene(D); tmp=f'{dir_}/now.mp4'
    ff=subprocess.Popen([F,'-y','-loglevel','error','-f','rawvideo','-pix_fmt','rgb24','-s',f'{D.W}x{D.H}','-r','60','-i','-','-vf','scale=out_color_matrix=bt709','-c:v','libx264','-threads','4','-preset','fast','-crf','12','-pix_fmt','yuv420p','-color_primaries','bt709','-color_trc','bt709','-colorspace','bt709',tmp],stdin=subprocess.PIPE); i=at
    while i<N and time.time()-t0<limit:
        w=[(i+(k+.5)/sub*.5)/N for k in range(sub)]; D.n=i; a=D.film([(cam(2*math.pi*x),rounds*x) for x in w]); ff.stdin.write(a.tobytes()); i+=1
    ff.stdin.close(); ff.wait(); os.replace(tmp,f'{dir_}/p{at:05d}_{i:05d}.mp4'); print(name,'pictures',at,'to',i,'of',N,'seconds',round(time.time()-t0,1),flush=True); at=i
if at>=N:
    open(dir_+'/list.txt','w').write(''.join(f"file '{os.path.basename(p)}'\n" for p in sorted(glob.glob(dir_+'/p*.mp4')))); subprocess.run([F,'-y','-loglevel','error','-f','concat','-i',dir_+'/list.txt','-c','copy','-movflags','+faststart',str(WORK/f'{name}_film.mp4')],check=True); print('FILM DONE',name)

from pathlib import Path
import json, subprocess, sys
import numpy as np

root=Path(__file__).resolve().parent
source=Path(sys.argv[1]) if len(sys.argv)>1 else root/'upload'/'ScreenRecording_11-30-2026 19-55-19_1.mp4'
fps=30
cmd=['ffmpeg','-v','error','-i',str(source),'-vf',f'fps={fps},crop=224:224:144:111','-f','rawvideo','-pix_fmt','rgb24','-']
data=subprocess.run(cmd,check=True,stdout=subprocess.PIPE).stdout
frames=np.frombuffer(data,dtype=np.uint8).reshape(-1,224,224,3)
palette={'R':np.array([255,0,0]),'O':np.array([255,165,0]),'Y':np.array([255,255,0]),'G':np.array([0,128,0]),'B':np.array([0,0,255]),'I':np.array([75,0,130]),'V':np.array([148,0,211])}
events=[]
for i,f in enumerate(frames):
 t=i/fps
 if not (1.1<t<7.5 or 12.5<t<19.58):continue
 candidates=[]
 for row in range(6):
  for col in range(6):
   x=round((col+.5)*224/6);y=round((row+.5)*224/6)
   p=np.median(f[y-5:y+5,x-5:x+5,:],axis=(0,1)).astype(float)
   chroma=p.max()-p.min()
   if chroma>35 and p.max()>45:
    # Player controls dim early video-7 frames. Compare hue/chromatic ratios,
    # not absolute brightness, so dim blue is not mistaken for indigo.
    chromatic=p/p.max()
    code=min(palette,key=lambda k:float(np.linalg.norm(chromatic-palette[k]/palette[k].max())))
    candidates.append((chroma,col,row,code,p.tolist()))
 if not candidates:continue
 candidates.sort(reverse=True)
 _,col,row,color,rgb=candidates[0]
 label=f'{chr(65+col)}{row+1}{color}'
 if events and events[-1]['symbol']==label and t-events[-1]['last']<.1:
  events[-1]['last']=t;events[-1]['samples']+=1
 else:events.append({'symbol':label,'first':t,'last':t,'samples':1,'rgb':rgb})
result={'sourceFilename':source.name,'method':'30 fps sample of original 224x224 puzzle grid at x144,y111; median central cell patches; nearest nominal seven-color RGB chromatic ratio with brightness normalized; windows exclude autoplay end screens; visual review performed separately','events':events}
(root/'recording_visual_events.json').write_text(json.dumps(result,indent=2))
print(json.dumps(result,indent=2))

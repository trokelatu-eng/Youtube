import { fileURLToPath } from 'node:url';
import fs from 'node:fs/promises';
const root=fileURLToPath(new URL('.', import.meta.url)),r=JSON.parse(await fs.readFile(root+'/arcus_data.json','utf8')).records;
const C='ROYGBIV',mod=(a,n)=>(a%n+n)%n,xy=s=>[s.charCodeAt(0)-65,+s[1]-1];
const count=a=>Object.entries(a.reduce((b,x)=>(b[x]=(b[x]||0)+1,b),{})).sort((a,b)=>b[1]-a[1]);
const prev=new Map(), transitions=[];
for(const z of r){if(z.morse.includes('?'))continue;const p=prev.get(z.morse);if(p){const a=xy(p.visualCoord),b=xy(z.visualCoord);transitions.push({m:z.morse,from:p.index,to:z.index,fromV:p.visual,toV:z.visual,gap:z.index-p.index,same:z.visual===p.visual,sameCoord:z.visualCoord===p.visualCoord,sameRow:a[0]===b[0],sameCol:a[1]===b[1],dr:mod(b[0]-a[0],6),dc:mod(b[1]-a[1],6),dcolor:mod(C.indexOf(z.visualColor)-C.indexOf(p.visualColor),7)});}prev.set(z.morse,z);}
const changes=transitions.filter(t=>!t.sameCoord),bins=[];
for(const [lo,hi] of [[1,6],[7,24],[25,72],[73,144],[145,576]]){const t=transitions.filter(t=>t.gap>=lo&&t.gap<=hi);bins.push({lo,hi,n:t.length,same:t.filter(t=>t.same).length,sameCoord:t.filter(t=>t.sameCoord).length,changes:t.filter(t=>!t.sameCoord).length});}
const geom=[];
// Test a single affine toroidal geometry, with color-dependent shift, on each color pair.
for(const mc of C)for(const vc of C){const subset=r.filter(z=>z.morseColor===mc&&z.visualColor===vc);if(subset.length<3)continue;let best=null;
for(const swap of [false,true])for(const sx of [-1,1])for(const sy of [-1,1]){const shifts=count(subset.map(z=>{let a=xy(z.morseCoord),b=xy(z.visualCoord);if(swap)a=a.reverse();return mod(b[0]-sx*a[0],6)+','+mod(b[1]-sy*a[1],6);}));if(!best||shifts[0][1]>best.n)best={swap,sx,sy,shift:shifts[0][0],n:shifts[0][1]};}
geom.push({mc,vc,n:subset.length,best});}
const result={transitionCount:transitions.length,sameFull:transitions.filter(t=>t.same).length,sameCoord:transitions.filter(t=>t.sameCoord).length,coordinateChanges:changes.length,changedSameRow:changes.filter(t=>t.sameRow).length,changedSameCol:changes.filter(t=>t.sameCol).length,deltaHistogram:count(changes.map(t=>`${t.dr},${t.dc}`)),colorOnlyDelta:count(transitions.filter(t=>t.sameCoord&&!t.same).map(t=>t.dcolor)),gapBins:bins,geometrySupport:geom.reduce((s,x)=>s+x.best.n,0),geometryN:geom.reduce((s,x)=>s+x.n,0),geometryByColorPair:geom,shortChanges:changes.filter(t=>t.gap<=24),transitions};
await fs.writeFile(root+'/arcus_cipher_geometry.json',JSON.stringify(result,null,2));
console.log(JSON.stringify({...result,geometryByColorPair:undefined,transitions:undefined},null,2));

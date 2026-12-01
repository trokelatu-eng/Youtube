import { fileURLToPath } from 'node:url';
import fs from 'node:fs/promises';
const root=fileURLToPath(new URL('.', import.meta.url)),r=JSON.parse(await fs.readFile(root+'/arcus_data.json','utf8')).records.filter(z=>z.morseColor!=='?');
const groups=Object.values(r.reduce((a,z)=>(a[z.morseColor+z.visualColor]??=[],a[z.morseColor+z.visualColor].push([[z.morseCoord.charCodeAt(0)-65,+z.morseCoord[1]-1],[z.visualCoord.charCodeAt(0)-65,+z.visualCoord[1]-1]]),a),{}));
const mod=a=>(a%6+6)%6;
let seed=246813579;const rng=()=>{seed^=seed<<13;seed^=seed>>>17;seed^=seed<<5;return(seed>>>0)/4294967296;};
const support=gs=>gs.reduce((sum,g)=>{let best=0;for(const swap of [0,1])for(const sx of [-1,1])for(const sy of [-1,1]){const n=new Uint16Array(36);for(const [a,b] of g){const dx=mod(b[0]-sx*a[swap]),dy=mod(b[1]-sy*a[1-swap]);n[6*dx+dy]++;}best=Math.max(best,...n);}return sum+best;},0);
const observed=support(groups),nulls=[];
for(let it=0;it<1000;it++){const gs=groups.map(g=>{const outs=g.map(x=>x[1]);for(let i=outs.length-1;i>0;i--){const j=Math.floor(rng()*(i+1));[outs[i],outs[j]]=[outs[j],outs[i]];}return g.map((x,i)=>[x[0],outs[i]]);});nulls.push(support(gs));}
const embedNulls=[];
for(let it=0;it<1000;it++){const perm=Array.from({length:36},(_,i)=>i);for(let i=35;i>0;i--){const j=Math.floor(rng()*(i+1));[perm[i],perm[j]]=[perm[j],perm[i]];}const gs=groups.map(g=>g.map(([a,b])=>{const z=perm[6*b[0]+b[1]];return[a,[Math.floor(z/6),z%6]];}));embedNulls.push(support(gs));}
const summary=ns=>{ns.sort((a,b)=>a-b);return{mean:ns.reduce((s,x)=>s+x,0)/ns.length,min:ns[0],max:ns.at(-1),q025:ns[25],q975:ns[975],atLeastObserved:ns.filter(x=>x>=observed).length};};
const result={observed,n:r.length,iterations:nulls.length,seed:246813579,pairShuffled:summary(nulls),gridLabelsPermuted:summary(embedNulls)};
await fs.writeFile(root+'/arcus_cipher_geometry_null.json',JSON.stringify(result,null,2));console.log(JSON.stringify(result,null,2));

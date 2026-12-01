import { fileURLToPath } from 'node:url';
import fs from 'node:fs/promises';
const root=fileURLToPath(new URL('.', import.meta.url));
const d=JSON.parse(await fs.readFile(root+'/arcus_data.json','utf8')), r=d.records;
const count=a=>Object.entries(a.reduce((o,k)=>(o[k]=(o[k]||0)+1,o),{})).sort((a,b)=>b[1]-a[1]);
function conditional(key,out,rs=r){
  const m=new Map();for(const z of rs){const a=key(z),b=out(z);if(!m.has(a))m.set(a,[]);m.get(a).push(b);}
  const t=[...m].map(([key,v])=>({key,n:v.length,outcomes:count(v)})).sort((a,b)=>b.n-a.n);
  return {keys:t.length,records:rs.length,uniqueKeys:t.filter(z=>z.outcomes.length===1).length,repeatedKeys:t.filter(z=>z.n>1).length,conflictingKeys:t.filter(z=>z.outcomes.length>1).length,maxAgreement:t.reduce((s,z)=>s+z.outcomes[0][1],0),entropy:t.reduce((s,z)=>s+z.outcomes.reduce((s,[x,n])=>s-n*Math.log2(n/z.n),0),0)/rs.length,table:t};
}
function components(key,out){
  const g=new Map();const add=(a,b)=>{if(!g.has(a))g.set(a,new Set());g.get(a).add(b);};
  for(const z of r){const a='M:'+key(z),b='V:'+out(z);add(a,b);add(b,a);}
  const seen=new Set(), comp=[];for(const a of g.keys()){if(seen.has(a))continue;const q=[a],members=[];seen.add(a);while(q.length){const b=q.pop();members.push(b);for(const n of g.get(b)){if(!seen.has(n)){seen.add(n);q.push(n);}}}comp.push(members.sort());}
  return comp.sort((a,b)=>b.length-a.length);
}
const out={counts:{morse:count(r.map(z=>z.morse)),visual:count(r.map(z=>z.visual)),morseCoord:count(r.map(z=>z.morseCoord)),visualCoord:count(r.map(z=>z.visualCoord)),morseColor:count(r.map(z=>z.morseColor)),visualColor:count(r.map(z=>z.visualColor))}};
for(const a of ['morse','morseCoord','morseColor'])for(const b of ['visual','visualCoord','visualColor'])out[a+'>'+b]=conditional(z=>z[a],z=>z[b]);
out.components={triple:components(z=>z.morse,z=>z.visual),coord:components(z=>z.morseCoord,z=>z.visualCoord)};
await fs.writeFile(root+'/arcus_mapping_results.json',JSON.stringify(out,null,2));
const prior=new Map(),progress=[];
for(let v=1;v<=96;v++){
  let repeated=0,exact=0,coord=0,color=0;
  for(const z of r.filter(x=>x.video===v)){
    const p=prior.get(z.morse)||[];
    if(p.length){repeated++;if(p.some(x=>x.visual===z.visual))exact++;if(p.some(x=>x.visualCoord===z.visualCoord))coord++;if(p.some(x=>x.visualColor===z.visualColor))color++;}
    p.push(z);prior.set(z.morse,p);
  }
  progress.push({video:v,repeated,exact,coord,color});
}
out.temporal=progress;
out.prefixes=[12,24,36,48,60,72,84,96].map(v=>({videos:v,...Object.fromEntries(['visual','visualCoord','visualColor'].map(key=>{const {table,...summary}=conditional(z=>z.morse,z=>z[key],r.filter(z=>z.video<=v));return[key,summary]}))}));
const segments=[];
for(let start=1;start<=96;start+=12){const rs=r.filter(z=>z.video>=start&&z.video<start+12),pairs=[];for(let i=0;i<rs.length;i++)for(let j=i+1;j<rs.length;j++)if(rs[i].morse===rs[j].morse)pairs.push([rs[i],rs[j]]);segments.push({first:start,last:start+11,repeatedMorsePairs:pairs.length,exactMatches:pairs.filter(([a,b])=>a.visual===b.visual).length,coordinateMatches:pairs.filter(([a,b])=>a.visualCoord===b.visualCoord).length,colorMatches:pairs.filter(([a,b])=>a.visualColor===b.visualColor).length});}
out.segments=segments;
await fs.writeFile(root+'/arcus_mapping_results.json',JSON.stringify(out,null,2));
console.log(JSON.stringify({segments},null,2));

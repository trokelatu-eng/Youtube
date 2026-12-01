import { fileURLToPath } from 'node:url';
import fs from 'node:fs/promises';
const root=fileURLToPath(new URL('.', import.meta.url));const {records:r}=JSON.parse(await fs.readFile(root+'/arcus_data.json','utf8'));
let seed=20261130;function random(){seed=(1664525*seed+1013904223)>>>0;return seed/4294967296;}
const cp=(source,target)=>{let repeatedPairs=0,exact=0,coords=0,color=0;for(let i=0;i<source.length;i++)for(let j=i+1;j<source.length;j++)if(source[i].morse===source[j].morse){repeatedPairs++;exact+=target[i].visual===target[j].visual;coords+=target[i].visualCoord===target[j].visualCoord;color+=target[i].visualColor===target[j].visualColor;}return{repeatedPairs,exact,coords,color};};
const out={windows:[],lags:[]};
for(let start=1;start<=96;start+=12){
 const rs=r.filter(z=>z.video>=start&&z.video<start+12),seen=new Map();let predicted=0,lastCorrect=0,majorityCorrect=0;
 for(const z of rs){const p=seen.get(z.morse)||[];if(p.length){predicted++;lastCorrect+=p.at(-1)===z.visual;const cnt={};for(const v of p)cnt[v]=(cnt[v]||0)+1;const max=Math.max(...Object.values(cnt));const candidates=Object.keys(cnt).filter(k=>cnt[k]===max);majorityCorrect+=candidates.includes(z.visual)?1/candidates.length:0;}p.push(z.visual);seen.set(z.morse,p);}
 const observed=cp(rs,rs);let atLeastExact=0,atLeastCoords=0,sumExact=0,sumCoords=0;
 for(let iter=0;iter<10000;iter++){const sh=[...rs];for(let i=sh.length-1;i>0;i--){const j=Math.floor(random()*(i+1));[sh[i],sh[j]]=[sh[j],sh[i]];}const s=cp(rs,sh);atLeastExact+=s.exact>=observed.exact;atLeastCoords+=s.coords>=observed.coords;sumExact+=s.exact;sumCoords+=s.coords;}
 out.windows.push({start,end:start+11,records:rs.length,uniqueMorse:seen.size,predicted,lastCorrect,majorityCorrect,observed,null:{iterations:10000,atLeastExact,atLeastCoords,meanExact:sumExact/10000,meanCoords:sumCoords/10000}});
}
for(const [start,end]of [[1,12],[13,24],[25,48],[49,96],[13,96]]){
 const lags=[];
 for(let lag=-60;lag<=60;lag++){const rs=r.filter(z=>z.video>=start&&z.video<=end&&z.index+lag>=0&&z.index+lag<r.length),vs=rs.map(z=>r[z.index+lag]);const score=cp(rs,vs);lags.push({lag,n:rs.length,...score,ratio:score.exact/score.repeatedPairs});}
 out.lags.push({start,end,best:lags.sort((a,b)=>b.ratio-a.ratio).slice(0,8)});
}
await fs.writeFile(root+'/arcus_mapping_temporal.json',JSON.stringify(out,null,2));console.log(JSON.stringify(out,null,2));

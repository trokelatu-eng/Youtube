import { fileURLToPath } from 'node:url';
import fs from 'node:fs/promises';
const root=fileURLToPath(new URL('.', import.meta.url));const {records:r}=JSON.parse(await fs.readFile(root+'/arcus_data.json','utf8'));const colors='ROYGBIV';const coord=s=>(s.charCodeAt(0)-65)*6+Number(s[1])-1;
const pairs=[];for(let i=0;i<4;i++)for(let j=i+1;j<4;j++)pairs.push([i,j]);
const modes=[...pairs.map(x=>({name:'rectangle'+x.join('-'),p:x})),{name:'coordAll'},{name:'colorAll'}];
const outputs=[];
function identity(){return Array.from({length:252},(_,i)=>i)}
for(const mode of modes)for(const side of ['source','target','both'])for(const time of ['each','afterVideo'])for(const reset of ['none','video']){
 let a=identity(),b=identity(),prev=0,queue=[];const observations=[];
 function swaps(arr,z){const mc=coord(z.morseCoord),vc=coord(z.visualCoord),mk=colors.indexOf(z.morseColor),vk=colors.indexOf(z.visualColor);if(mode.p){const q=[7*mc+mk,7*mc+vk,7*vc+mk,7*vc+vk];const [x,y]=mode.p.map(i=>q[i]);[arr[x],arr[y]]=[arr[y],arr[x]];}else if(mode.name==='coordAll'){for(let k=0;k<7;k++){const x=7*mc+k,y=7*vc+k;[arr[x],arr[y]]=[arr[y],arr[x]];}}else{for(let c=0;c<36;c++){const x=7*c+mk,y=7*c+vk;[arr[x],arr[y]]=[arr[y],arr[x]];}}}
 function apply(z){if(side==='source'||side==='both')swaps(a,z);if(side==='target'||side==='both')swaps(b,z);}
 for(const z of r){if(z.morseColor==='?')continue;if(prev!==z.video){if(time==='afterVideo'){for(const q of queue)apply(q);queue=[];}if(reset==='video'){a=identity();b=identity();}}prev=z.video;const m=7*coord(z.morseCoord)+colors.indexOf(z.morseColor),v=7*coord(z.visualCoord)+colors.indexOf(z.visualColor);observations.push([a[m],b[v]]);if(time==='each')apply(z);else queue.push(z);}
 const by=new Map();for(const [m,v]of observations){if(!by.has(m))by.set(m,new Map());const h=by.get(m);h.set(v,(h.get(v)||0)+1);}const value={mode:mode.name,side,time,reset,n:observations.length,keys:by.size,conflicting:[...by.values()].filter(z=>z.size>1).length,best:[...by.values()].reduce((s,z)=>s+Math.max(...z.values()),0)};outputs.push(value);
}
await fs.writeFile(root+'/arcus_mapping_layer_swaps.json',JSON.stringify(outputs,null,2));console.log(JSON.stringify(outputs.sort((a,b)=>(b.best-b.keys)-(a.best-a.keys)).slice(0,12),null,2));

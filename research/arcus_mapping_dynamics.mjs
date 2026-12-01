import { fileURLToPath } from 'node:url';
import fs from 'node:fs/promises';
const root=fileURLToPath(new URL('.', import.meta.url));const {records:r}=JSON.parse(await fs.readFile(root+'/arcus_data.json','utf8'));
const colors='ROYGBIV'; const index=s=>(s.charCodeAt(0)-65)*6+Number(s[1])-1;
const def={coord:{n:36,m:z=>index(z.morseCoord),v:z=>index(z.visualCoord)},color:{n:7,m:z=>colors.indexOf(z.morseColor),v:z=>colors.indexOf(z.visualColor)},triple:{n:252,m:z=>7*index(z.morseCoord)+colors.indexOf(z.morseColor),v:z=>7*index(z.visualCoord)+colors.indexOf(z.visualColor)}};
function score(pairs){const m=new Map();for(const [a,b]of pairs){if(!m.has(a))m.set(a,new Map());const q=m.get(a);q.set(b,(q.get(b)||0)+1);}return {n:pairs.length,keys:m.size,conflicting:[...m.values()].filter(z=>z.size>1).length,best:[...m.values()].reduce((s,z)=>s+Math.max(...z.values()),0)};}
const out=[];
for(const [name,cfg]of Object.entries(def)){
for(const update of ['none','m','v','both'])for(const reset of ['none','video']){
  let a=Array.from({length:cfg.n},(_,i)=>i),b=[...a],prev=0;const pairs=[];
  for(const z of r){if(z.morseColor==='?')continue;if(reset==='video'&&prev!==z.video){a=Array.from({length:cfg.n},(_,i)=>i);b=[...a];}prev=z.video;const m=cfg.m(z),v=cfg.v(z);pairs.push([a[m],b[v]]);if(update==='m'||update==='both')[a[m],a[v]]=[a[v],a[m]];if(update==='v'||update==='both')[b[m],b[v]]=[b[v],b[m]];}
  out.push({name,update,reset,...score(pairs)});
}
}
const recurrence=[];
for(const [name,cfg]of Object.entries(def))for(const op of ['shift','xor'])for(const k of ['m','v','sum','diff'])for(const direction of [1,-1])for(const side of ['m','v'])for(const reset of ['none','video']){
  let state=0,prev=0;const pairs=[];
  for(const z of r){if(z.morseColor==='?')continue;if(reset==='video'&&prev!==z.video)state=0;prev=z.video;const m=cfg.m(z),v=cfg.v(z),f=x=>op==='shift'?((x+direction*state)%cfg.n+cfg.n)%cfg.n:x^state;pairs.push([side==='m'?f(m):m,side==='v'?f(v):v]);const upd=k==='m'?m:k==='v'?v:k==='sum'?m+v:m-v;state=op==='shift'?((state+upd)%cfg.n+cfg.n)%cfg.n:state^upd;}
  recurrence.push({name,op,k,direction,side,reset,...score(pairs)});
}
const grid=[];
for(const direction of ['mToV','vToM'])for(const reset of ['none','video'])for(const writecolor of ['source','target'])for(const wipe of [false,true]){
 let states=new Map(),prev=0,checked=0,matches=0,conflicts=[];
 for(const z of r){if(z.morseColor==='?')continue;if(reset==='video'&&prev!==z.video)states=new Map();prev=z.video;
 const src=direction==='mToV'?z.morse:z.visual,dest=direction==='mToV'?z.visual:z.morse;
 const old=states.get(src.slice(0,2));if(old!==undefined){checked++;if(old===src[2])matches++;else conflicts.push({video:z.video,position:z.position,source:src,expected:old});}
 if(wipe)states.delete(src.slice(0,2));states.set(dest.slice(0,2),writecolor==='source'?src[2]:dest[2]);
 }
 grid.push({direction,reset,writecolor,wipe,checked,matches,firstConflicts:conflicts.slice(0,5)});
}
const withinVideo=[];for(const shift of [0,1,2,3,4,5])for(const reverse of [false,true]){
 const pairs=r.filter(z=>!z.morse.includes('?')).map(z=>{const p=((reverse?6-z.position:z.position-1)+shift)%6;const a=r[(z.video-1)*6+p];return[z.morse,a.visual];});withinVideo.push({shift,reverse,...score(pairs)});
}
await fs.writeFile(root+'/arcus_mapping_dynamics.json',JSON.stringify({swaps:out,recurrence,grid,withinVideo},null,2));
console.log(JSON.stringify({grid,withinVideo},null,2));

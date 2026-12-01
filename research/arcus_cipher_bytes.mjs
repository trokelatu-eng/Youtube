import { fileURLToPath } from 'node:url';
import fs from 'node:fs/promises';
const root=fileURLToPath(new URL('.', import.meta.url)),d=JSON.parse(await fs.readFile(root+'/arcus_data.json','utf8')),r=d.records;
const orders=[[0,1,2],[0,2,1],[1,0,2],[1,2,0],[2,0,1],[2,1,0]], bases=[6,6,7], alphabet='ROYGBIV';
const mod=(a,n)=>(a%n+n)%n;
const perms=a=>a.length===1?[a]:a.flatMap((x,i)=>perms(a.filter((_,j)=>i!==j)).map(p=>[x,...p]));
const score=bytes=>{let printable=0,letters=0,spaces=0,control=0;for(const b of bytes){if(b>=32&&b<=126)printable++; if(b===32)spaces++;if((b>=65&&b<=90)||(b>=97&&b<=122))letters++;if(b<32)control++;}return {printable,letters,spaces,control};};
const top=[],topEarly=[],topLate=[],maxPrintable={all:null,early:null,late:null};
function offer(v,arr=top){if(arr.length<20||v.score>arr.at(-1).score){arr.push(v);arr.sort((a,b)=>b.score-a.score);if(arr.length>20)arr.pop();}}
const rr=r.filter(x=>x.morseColor!=='?');
const vals=rr.map(x=>['visual','morse'].map(k=>[x[k].charCodeAt(0)-65,+x[k][1]-1,alphabet.indexOf(x[k][2])]));
let cases=0;
for(const cp of perms([0,1,2,3,4,5,6]))for(const order of orders)for(const revx of [false,true])for(const revy of [false,true]){
 const encoded=vals.map(pair=>pair.map(v=>{const a=[revx?5-v[0]:v[0],revy?5-v[1]:v[1],cp[v[2]]];return a[order[0]]*bases[order[1]]*bases[order[2]]+a[order[1]]*bases[order[2]]+a[order[2]];}));
 for(const fn of ['xor','sub256','sub252','add256']){
 const bs=encoded.map(([v,m])=>fn==='xor'?v^m:fn==='sub256'?mod(m-v,256):fn==='sub252'?mod(m-v,252):mod(m+v,256));
 for(const [name,a,arr] of [['all',bs,top],['early',bs.slice(0,72),topEarly],['late',bs.slice(72),topLate]]){const s=score(a),v={order,revx,revy,cp,fn,n:a.length,...s,score:s.printable+s.letters*.2+s.spaces*.5,preview:a.map(x=>x>=32&&x<=126?String.fromCharCode(x):'.').join('').slice(0,200)};offer(v,arr);if(maxPrintable[name]===null||s.printable>maxPrintable[name].printable)maxPrintable[name]=v;} cases++;
 }
}
await fs.writeFile(root+'/arcus_cipher_bytes.json',JSON.stringify({cases,n:rr.length,maxPrintable,top,topEarly,topLate},null,2));
console.log(JSON.stringify({cases,n:rr.length,maxPrintable},null,2));

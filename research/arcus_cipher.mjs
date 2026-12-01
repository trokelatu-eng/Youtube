import { fileURLToPath } from 'node:url';
import fs from 'node:fs/promises';
const root=fileURLToPath(new URL('.', import.meta.url));
const data=JSON.parse(await fs.readFile(root+'/arcus_data.json','utf8')), r=data.records;
const counts=a=>Object.entries(a.reduce((a,x)=>(a[x]=(a[x]??0)+1,a),{})).sort((a,b)=>b[1]-a[1]);
const stat=a=>{const c=counts(a),n=a.length;return {n,distinct:c.length,H:c.reduce((s,[x,v])=>s-v/n*Math.log2(v/n),0),IC:c.reduce((s,[x,v])=>s+v*(v-1),0)/(n*(n-1)),counts:c};};
const xy=s=>[s.charCodeAt(0)-65,Number(s[1])-1], num=s=>xy(s)[0]*6+xy(s)[1], mod=(x,n)=>(x%n+n)%n;
const alpha='ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789', color='ROYGBIV';
const channels={};
for(const name of ['visualCoord','morseCoord','visualColor','morseColor','visual','morse'])channels[name]=stat(r.map(x=>x[name]));
const tests={};
const test=(name,fn)=>{const a=r.map(fn).filter(x=>x!==null);tests[name]={...stat(a),stream:a.map(x=>alpha[Number(x)]??'?').join('')};};
test('coord36_m_minus_v',x=>mod(num(x.morseCoord)-num(x.visualCoord),36));
test('coord36_m_plus_v',x=>mod(num(x.morseCoord)+num(x.visualCoord),36));
for(const rs of [1,-1])for(const cs of [1,-1]){
 test(`separable_${rs}_${cs}`,x=>{const a=xy(x.morseCoord),b=xy(x.visualCoord);return mod(a[0]+rs*b[0],6)*6+mod(a[1]+cs*b[1],6);});
}
test('distance_sq',x=>{const a=xy(x.morseCoord),b=xy(x.visualCoord);return (a[0]-b[0])**2+(a[1]-b[1])**2;});
test('manhattan',x=>{const a=xy(x.morseCoord),b=xy(x.visualCoord);return Math.abs(a[0]-b[0])+Math.abs(a[1]-b[1]);});
test('color_difference7',x=>x.morseColor==='?'?null:mod(color.indexOf(x.morseColor)-color.indexOf(x.visualColor),7));
test('color_sum7',x=>x.morseColor==='?'?null:mod(color.indexOf(x.morseColor)+color.indexOf(x.visualColor),7));
const perPosition={};for(let p=1;p<=6;p++)perPosition[p]={visualCoord:stat(r.filter(x=>x.position===p).map(x=>x.visualCoord)),morseCoord:stat(r.filter(x=>x.position===p).map(x=>x.morseCoord))};
const result={channels,tests,perPosition};
await fs.writeFile(root+'/arcus_cipher_stats.json',JSON.stringify(result,null,2));
console.log(JSON.stringify({channels,tests:Object.fromEntries(Object.entries(tests).map(([k,v])=>[k,{...v,stream:v.stream.slice(0,200)}])),perPosition:Object.fromEntries(Object.entries(perPosition).map(([k,v])=>[k,Object.fromEntries(Object.entries(v).map(([kk,vv])=>[kk,{n:vv.n,distinct:vv.distinct,H:vv.H,IC:vv.IC}]))]))},null,2));

import fs from 'node:fs/promises';
import {fileURLToPath} from 'node:url';
const root=fileURLToPath(new URL('.',import.meta.url));
const data=JSON.parse(await fs.readFile(root+'/arcus_data.json','utf8'));
const complete=data.records.filter(r=>r.morseColor!=='?');
const palette='ROYGBIV';
const mod=x=>((x%7)+7)%7;
const inv=[0,1,4,5,2,3,6];
const encode=r=>[r.morseCoord.charCodeAt(0)-64,Number(r.morseCoord[1]),palette.indexOf(r.morseColor),r.visualCoord.charCodeAt(0)-64,Number(r.visualCoord[1]),palette.indexOf(r.visualColor)];
function exponents(vars,maxDegree){const out=[];function go(at,left,v){if(at===vars){out.push(v);return;}for(let e=0;e<=left;e++)go(at+1,left-e,[...v,e]);}go(0,maxDegree,[]);return out;}
function monomials(v,exps){return exps.map(e=>{let x=1;for(let i=0;i<v.length;i++)for(let k=0;k<e[i];k++)x=mod(x*v[i]);return x;});}
function rank(rows){if(!rows.length)return 0;const a=rows.map(r=>[...r]),n=a[0].length;let row=0;for(let c=0;c<n&&row<a.length;c++){let p=row;while(p<a.length&&a[p][c]===0)p++;if(p===a.length)continue;[a[p],a[row]]=[a[row],a[p]];const q=inv[a[row][c]];for(let j=c;j<n;j++)a[row][j]=mod(a[row][j]*q);for(let i=row+1;i<a.length;i++){const f=a[i][c];if(!f)continue;for(let j=c;j<n;j++)a[i][j]=mod(a[i][j]-f*a[row][j]);}row++;}return row;}
const tests=[];
for(const degree of [1,2,3]){
 const exps=exponents(6,degree);
 const splits=[{name:'all',records:complete},{name:'first_48_videos',records:complete.filter(r=>r.video<=48)},{name:'last_48_videos',records:complete.filter(r=>r.video>48)}];
 for(const s of splits){const rk=rank(s.records.map(r=>monomials(encode(r),exps)));tests.push({degree,subset:s.name,n:s.records.length,monomials:exps.length,rank:rk,nonzeroExactPolynomialRelations:exps.length-rk});}
}
function fit(pairs){const m=new Map();for(const [x,y]of pairs){if(!m.has(x))m.set(x,new Map());const z=m.get(x);z.set(y,(z.get(y)||0)+1);}return{n:pairs.length,inputs:m.size,conflictingInputs:[...m.values()].filter(z=>z.size>1).length,bestFixedMapFit:[...m.values()].reduce((s,z)=>s+Math.max(...z.values()),0)};}
const projectivePairs=complete.map(r=>{const [a,b,c,x,y,z]=encode(r);return[`${mod(b*inv[a])},${mod(c*inv[a])}`,`${mod(y*inv[x])},${mod(z*inv[x])}`];});
const projective={...fit(projectivePairs),identicalNormalizedPoints:projectivePairs.filter(([a,b])=>a===b).length};
const simple=[];
const sumprod=(a,b)=>({sum:mod(a+b),difference:mod(a-b),product:mod(a*b),ratio:mod(a*inv[b])});
for(const channel of ['morse','visual']){
 const vals=complete.map(r=>{const x=encode(r);return channel==='morse'?x.slice(0,3):x.slice(3);});
 for(const name of ['sum','difference','product','ratio']){
  const pairs=vals.map(([a,b,c])=>[sumprod(a,b)[name],c]);
  simple.push({channel,operation:name,...fit(pairs)});
 }
}
const result={hypothesis:'The six coordinate values are nonzero elements of GF(7), while seven rainbow colors supply all seven field values. Check fixed low-degree algebraic relations and homogeneous/projective interpretations.',encoding:{axes:'A..F ->1..6 and rows1..6',colors:'ROYGBIV ->0..6'},scope:'Exact fixed polynomial invariants of total degree<=3 in the six observed components; arbitrary hidden symbol permutations or dynamic coefficients are not covered. Affine relabelings of components do not change existence of a relation in the full monomial spaces tested.',tests,projective,simple,missing:'Video27 position6 omitted because Morse color is unknown'};
await fs.writeFile(root+'/arcus_field7_round2_results.json',JSON.stringify(result,null,2));
console.log(JSON.stringify(result,null,2));

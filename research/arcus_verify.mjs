import { fileURLToPath } from 'node:url';
import fs from 'node:fs/promises';
import crypto from 'node:crypto';
const root=fileURLToPath(new URL('.', import.meta.url));
const d=JSON.parse(await fs.readFile(root+'/arcus_data.json','utf8'));
const raw=await fs.readFile(root+'/arcus_source.csv');
if(crypto.createHash('sha256').update(raw).digest('hex')!==d.sha256)throw Error('Source hash mismatch');
const complete=d.records.filter(x=>!x.morse.includes('?'));
const groups=new Map();
for(const r of complete){if(!groups.has(r.morse))groups.set(r.morse,[]);groups.get(r.morse).push(r.visual);}
const repeated=[...groups].filter(([k,v])=>v.length>1);
const contradicted=repeated.filter(([k,v])=>new Set(v).size>1);
let maxFit=0;
for(const v of groups.values()){const m=new Map();v.forEach(x=>m.set(x,(m.get(x)||0)+1));maxFit+=Math.max(...m.values());}
const windows=[];
for(let start=1;start<=96;start+=12){
 const rr=d.records.filter(r=>r.video>=start&&r.video<start+12);
 let pairCount=0,exact=0,coordinate=0,repeatObservations=0,correct=0;const last=new Map();
 for(let i=0;i<rr.length;i++){
  if(last.has(rr[i].morse)){repeatObservations++;if(last.get(rr[i].morse)===rr[i].visual)correct++;}last.set(rr[i].morse,rr[i].visual);
  for(let j=0;j<i;j++)if(rr[i].morse===rr[j].morse){pairCount++;exact+=Number(rr[i].visual===rr[j].visual);coordinate+=Number(rr[i].visualCoord===rr[j].visualCoord);}
 }
 windows.push({start,end:start+11,pairCount,exact,coordinate,repeatObservations,correct});
}
const verified=JSON.parse(await fs.readFile(root+'/arcus_sourcecheck_verified.json','utf8'));
const corrections=[];
for(const v of d.videos){const actual=verified.find(x=>x.title===`Arcus Grid ${String(v.video).padStart(6,'0')}`);if(actual&&actual.url!==v.url)corrections.push({video:v.video,sheetRow:v.sheetRow,sourceURL:v.url,verifiedURL:actual.url,verifiedTitle:actual.title,verifiedChannel:actual.channelId,verification:'Original public Watch-page metadata; audiovisual transcription content not reverified'});}
const summary={sourceSHA256:d.sha256,videos:d.videos.length,records:d.records.length,complete:complete.length,uniqueMorse:groups.size,repeatedKeys:repeated.length,contradictedKeys:contradicted.length,maxFixedSubstitutionFit:maxFit,windows,metadataVideosVerified:verified.length,corrections,remainingUnknown:d.issues.filter(x=>x.type==='missing')};
if(summary.complete!==575||summary.uniqueMorse!==205||maxFit!==262||windows[0].exact!==18||windows[0].pairCount!==25||corrections.length!==2)throw Error('Unexpected primary findings');
await fs.writeFile(root+'/arcus_summary_verified.json',JSON.stringify(summary,null,2));
await fs.writeFile(root+'/arcus_verified_link_corrections.json',JSON.stringify({source:d.source,corrections,notes:'No source cells or audiovisual content modified.'},null,2));
console.log(JSON.stringify(summary,null,2));

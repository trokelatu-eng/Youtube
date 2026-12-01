import fs from 'node:fs';
const d=JSON.parse(fs.readFileSync('arcus_data.json','utf8'));
const validation=JSON.parse(fs.readFileSync('recording_validation.json','utf8'));
const known=new Set(validation.checks.filter(r=>r.visualMatchesTranscript&&r.morseMatchesTranscript).map(r=>`${r.video}:${r.position}`));
const rows=d.records.map(r=>({...r,Mr:r.morseCoord[0],Mc:r.morseCoord[1],Vr:r.visualCoord[0],Vc:r.visualCoord[1],verified:known.has(`${r.video}:${r.position}`)}));
const complete=rows.filter(r=>r.morseColor!=='?' && r.visualColor!=='?');
const tiny=r=>({video:r.video,position:r.position,morse:r.morse,visual:r.visual,verified:r.verified});
function fit(data,input,output){
 const table=new Map();
 for(const r of data){const k=input.map(f=>r[f]).join('/');const v=output.map(f=>r[f]).join('/');if(!table.has(k))table.set(k,new Map());const bucket=table.get(k);if(!bucket.has(v))bucket.set(v,[]);bucket.get(v).push(r);}
 let conflictingInputs=0,distinctAssignments=0,excessAssignments=0,minRecordRemovals=0,contradictingRecordPairs=0;
 let earliest=null,verifiedExample=null;
 for(const [k,b] of table){distinctAssignments+=b.size;if(b.size>1){conflictingInputs++;excessAssignments+=b.size-1;const v=[...b.values()];let n=v.reduce((s,a)=>s+a.length,0);minRecordRemovals+=n-Math.max(...v.map(a=>a.length));contradictingRecordPairs+=(n*n-v.reduce((s,a)=>s+a.length*a.length,0))/2;for(let i=0;i<v.length;i++)for(let j=i+1;j<v.length;j++){const a=v[i][0],z=v[j][0];const candidate={input:k,records:[tiny(a),tiny(z)]};if(!earliest||Math.max(a.index,z.index)<Math.max(...earliest.records.map(x=>(x.video-1)*6+x.position-1)))earliest=candidate;const av=v[i].find(x=>x.verified),zv=v[j].find(x=>x.verified);if(av&&zv&&!verifiedExample)verifiedExample={input:k,records:[tiny(av),tiny(zv)]};}}}
 return {input:input.join(','),output:output.join(','),n:data.length,observedInputs:table.size,distinctAssignments,conflictingInputs,excessAssignments,minRecordRemovals,contradictingRecordPairs,earliest,verifiedExample};
}
const staticColors=[];
for(const coord of ['visualCoord','morseCoord'])for(const color of ['visualColor','morseColor'])staticColors.push(fit(color==='morseColor'?complete:rows,[coord],[color]));
const perVideo=d.videos.map(v=>{
 const rr=rows.filter(r=>r.video===v.video);const n=f=>new Set(rr.map(r=>r[f])).size;
 return {video:v.video,verified:rr.every(r=>r.verified),visual:{letters:n('Vr'),numbers:n('Vc'),colors:n('visualColor'),coordinates:n('visualCoord'),transversal:n('Vr')===6&&n('Vc')===6&&n('visualColor')===6},morse:{letters:n('Mr'),numbers:n('Mc'),colors:rr.some(r=>r.morseColor==='?')?null:n('morseColor'),coordinates:n('morseCoord'),transversal:rr.some(r=>r.morseColor==='?')?null:n('Mr')===6&&n('Mc')===6&&n('morseColor')===6}};
});
const perVideoSummary={};
for(const ch of ['visual','morse']){perVideoSummary[ch]={};for(const f of ['letters','numbers','colors','coordinates']){const dist={};for(const v of perVideo){const k=String(v[ch][f]);dist[k]=(dist[k]||0)+1;}perVideoSummary[ch][f]=dist;}
perVideoSummary[ch].sixUniqueEachAxis=perVideo.filter(v=>v[ch].letters===6&&v[ch].numbers===6).map(v=>v.video);
perVideoSummary[ch].transversalVideos=perVideo.filter(v=>v[ch].transversal===true).map(v=>v.video);}
const permutations=[];
for(const key of [[],['morseColor'],['visualColor'],['morseColor','visualColor']]){const data=key.includes('morseColor')?complete:rows;permutations.push({key:key.length?key.join('+'):'none',forward:fit(data,[...key,'morseCoord'],['visualCoord']),inverse:fit(data,[...key,'visualCoord'],['morseCoord'])});}
const axes=['Mr','Mc','Vr','Vc'];const binary=[];
for(let i=0;i<4;i++)for(let j=i+1;j<4;j++)for(let k=0;k<4;k++)if(k!==i&&k!==j){const inputs=[axes[i],axes[j]],target=axes[k];const func=fit(rows,inputs,[target]);const leftCancellation=fit(rows,[inputs[0],target],[inputs[1]]);const rightCancellation=fit(rows,[inputs[1],target],[inputs[0]]);binary.push({inputs,target,kind:inputs[0][0]!==inputs[1][0]?'cross-channel':'same-channel',function:func,leftCancellation,rightCancellation});}
const result={scope:'Static functions and permutations under ordinal pairing; no dynamic/keyed-state search.',counts:{records:rows.length,complete:complete.length,verified:known.size,videos:d.videos.length},staticColors,perVideoSummary,verifiedVideos:perVideo.filter(v=>v.verified),perVideo,permutations,binary};
fs.writeFileSync('arcus_latin_static_results.json',JSON.stringify(result,null,2));
console.log(JSON.stringify({counts:result.counts,staticColors,perVideoSummary,verifiedVideos:result.verifiedVideos,permutations,binary:binary.map(b=>({inputs:b.inputs,target:b.target,kind:b.kind,conflictingInputs:b.function.conflictingInputs,observedInputs:b.function.observedInputs,excessAssignments:b.function.excessAssignments,earliest:b.function.earliest,verifiedExample:b.function.verifiedExample}))},null,2));

import { fileURLToPath } from 'node:url';
import fs from 'node:fs/promises';
import crypto from 'node:crypto';
const root = fileURLToPath(new URL('.', import.meta.url));
const raw = await fs.readFile(`${root}/arcus_source.csv`, 'utf8');
if (raw.includes('"')) throw new Error('Quoted CSV needs full CSV parser');
const rows = raw.trimEnd().split(/\r?\n/).map(x => x.split(','));
if (rows.some(x => x.length !== 21)) throw new Error('Expected 21 columns');
const records = [], videos = [], issues = [];
for (let r = 1; r < rows.length; r++) {
  const row = rows[r], video = Number(row[0].match(/\d+$/)[0]);
  const vv = {video, sheetRow: r+1, title:row[0], url:row[1], fullMorse:row[2], records:[]};
  for (let p = 0; p < 6; p++) {
    const visualCoord = row[3+3*p], visualColor=row[4+3*p], morse=row[5+3*p];
    const z = {index:records.length, video, position:p+1, sheetRow:r+1, visualCoord, visualColor, visual:visualCoord+visualColor, morse, morseCoord:morse.slice(0,2), morseColor:morse.slice(2)};
    if (!/^[A-F][1-6]$/.test(visualCoord) || !/^[ROYGBIV]$/.test(visualColor) || !/^[A-F][1-6][ROYGBIV?]$/.test(morse)) issues.push({type:'format',record:z});
    if(morse.includes('?')) issues.push({type:'missing',record:z});
    records.push(z); vv.records.push(z);
  }
  if(vv.records.map(z=>z.morse).join('') !== vv.fullMorse) issues.push({type:'full_morse_mismatch',video});
  videos.push(vv);
}
const urls = new Map();
for(const v of videos){if(urls.has(v.url))issues.push({type:'duplicate_url',videos:[urls.get(v.url),v.video],url:v.url});else urls.set(v.url,v.video);}
const data={source:'https://docs.google.com/spreadsheets/d/1rr3h04k42X5xZL753OSrPkbXbO3TDJiYef3QhAQHYKg/edit',retrievedDate:'2026-11-30',sha256:crypto.createHash('sha256').update(raw).digest('hex'),headers:rows[0],videos,records,issues};
await fs.writeFile(`${root}/arcus_data.json`,JSON.stringify(data,null,2));
console.log(JSON.stringify({videos:videos.length,records:records.length,first:videos[0].video,last:videos.at(-1).video,issues,sha256:data.sha256},null,2));

/* Read-only v2 import validation and first-answer comparison summary. */
const fs=require('node:fs'),path=require('node:path'),C=require('./core.js');
if(process.argv.length!==3){console.error('Usage: node validate_export.cjs <v2-export.json>');process.exit(2)}
const root='/data/lsr/dataflow/evidence/capacity/asr_audio_evidence_feasibility/reannotation_v2';
try{
 const data=JSON.parse(fs.readFileSync(path.join(root,'dataset.metadata.json')));
 const input=JSON.parse(fs.readFileSync(process.argv[2]));
 const x=C.exportState(C.validate(input,data),data);
 const rows=Object.values(x.analysis),counts={};
 for(const row of rows)counts[row.classification]=(counts[row.classification]||0)+1;
 console.log(JSON.stringify({schema_version:x.schema_version,dataset_id:x.dataset_id,progress:x.progress,
  first_answer_classes:counts,
  candidate_disambiguated_after_context:rows.filter(r=>r.candidate_disambiguated_after_context).length,
  resolved_after_more_information:rows.filter(r=>r.resolved_after_more_information).length,
  local_only_first_submissions:rows.filter(r=>r.local_only).length,
  note:'历史confirmed不计新版完成；综合判断不是纯音频支持金标；没有修改输入文件。'},null,2));
}catch(e){console.error('Invalid v2 export: '+e.message);process.exit(1)}

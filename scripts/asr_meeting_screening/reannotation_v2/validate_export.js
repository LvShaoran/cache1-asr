'use strict';
const fs=require('fs'),path=require('path'),C=require('./core.js');
const data=JSON.parse(fs.readFileSync(path.resolve(__dirname,'../../../evidence/capacity/asr_meeting_screening/reannotation_v2/dataset.metadata.json'),'utf8'));
if(process.argv.length!==3)throw Error('用法：node validate_export.js /path/to/idea1_meeting_equal_review_v2_446_....json');
const incoming=JSON.parse(fs.readFileSync(process.argv[2],'utf8'));
const checked=C.exportState(C.validate(incoming,data),data);
console.log(JSON.stringify({valid:true,dataset_id:checked.dataset_id,progress:checked.progress,annotator:checked.annotator},null,2));

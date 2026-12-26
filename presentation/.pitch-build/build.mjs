import fs from 'node:fs/promises';
import path from 'node:path';
import { pathToFileURL } from 'node:url';
import { Presentation, PresentationFile } from '@oai/artifact-tool';

const ROOT='/Users/matejpekar/Documents/RationAI/rakathon';
const BUILD=path.join(ROOT,'presentation/.pitch-build');
const OUTPUT=path.join(ROOT,'presentation/output');
const SKILL='/Users/matejpekar/.codex/plugins/cache/openai-primary-runtime/presentations/26.1013.11914/skills/presentations';
const PYTHON='/Users/matejpekar/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3';
process.env.RUNTIME_NODE_MODULES='/Users/matejpekar/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules';
process.env.RUNTIME_NODE='/Users/matejpekar/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/bin/node';
process.env.RUNTIME_PYTHON=PYTHON;
const {finalizePresentation,applyPresentationChartFont}=await import(pathToFileURL(path.join(SKILL,'container_tools/artifact_tool_utils.mjs')).href);
const FONT='Helvetica Neue';
const C={paper:'#F7F4EE',ink:'#252722',muted:'#6D7067',red:'#C83D2B',grid:'#DAD8CF',white:'#FFFFFF',light:'#B7BAB0',salmon:'#FF9D87'};
const presentation=Presentation.create({slideSize:{width:1280,height:720}});
presentation.theme.defaultFont=FONT;
presentation.theme.colorScheme={name:'Rakathon Editorial',themeColors:{accent1:C.red,accent2:C.muted,accent3:C.salmon,accent4:'#8A9A8C',accent5:'#AEA38F',accent6:C.ink,bg1:C.paper,bg2:C.ink,tx1:C.ink,tx2:C.muted,dk1:C.ink,dk2:C.muted,lt1:C.white,lt2:C.paper,hlink:C.red,folHlink:C.red}};

function text(slide,name,value,x,y,w,h,size=28,color=C.ink,bold=false,alignment='left'){
 const s=slide.shapes.add({geometry:'textbox',name,position:{left:x,top:y,width:w,height:h},fill:'none',line:{fill:'none',width:0}});
 s.text=value;
 s.text.style={typeface:FONT,fontSize:size,color,bold,alignment,verticalAlignment:'top',insets:0,autoFit:'none',wrap:'none'};
 return s;
}
function base(bg=C.paper){const s=presentation.slides.add();s.background.fill=bg;return s;}
function footer(slide,source,n,color=C.muted){text(slide,'source-note',source,72,670,1080,30,15,color);text(slide,'folio',String(n),1170,668,38,30,18,color,false,'right');}
function notes(slide,time,script,evidence){slide.speakerNotes.text=`TIME: ${time}\n\nSCRIPT\n${script}\n\nEVIDENCE AND INTERPRETATION\n${evidence}`;}
const script=await fs.readFile(path.join(ROOT,'presentation/three-minute-story.md'),'utf8');
const spoken=[...script.matchAll(/\*\*Say:\*\*\s+“([\s\S]*?)”/g)].map(x=>x[1]);
if(spoken.length!==5)throw new Error('Expected five spoken sections');

// 1. An editorial photograph supports the human context. All text is native.
{
const s=base();
const bytes=await fs.readFile(path.join(ROOT,'presentation/pitch-assets/clinic-editorial.png'));
s.images.add({blob:bytes.buffer.slice(bytes.byteOffset,bytes.byteOffset+bytes.byteLength),contentType:'image/png',alt:'Illustrative fictional woman holding an envelope in a clinic waiting room',fit:'cover',position:{left:0,top:0,width:1280,height:720}});
text(s,'event','RAKATHON 2026',72,58,500,26,18,C.red,true);
text(s,'title','Closing the\nmammography gap',72,109,640,136,53,C.ink,true);
text(s,'hero-statistic','80%',64,244,640,190,172,C.red,true);
text(s,'statistic-explanation','of non-attenders had\nother preventive care',74,450,620,112,42,C.ink,true);
text(s,'opportunity','An opportunity inside existing care',76,585,600,36,27,C.ink);
footer(s,'Analysis cohort: 306,189 non-attenders within 12 months. Exclusions in notes.',1,C.ink);
text(s,'image-disclosure','Illustrative image',1080,635,158,22,14,C.ink,false,'right');
notes(s,'0:00–0:25',spoken[0],`Source: ${ROOT}/exploration/NONATTENDANCE.md and exploration/nonattendance_results/primary_prevention.csv.\nThere are 1,344,556 invitations to 508,527 women, 2020–2024. Main descriptive analysis: first observed invitation per woman, age bands 45+, excluding recorded screening less than 30 months earlier. 436,612 women; 306,189 have no qualifying screening claim within 365 days. 80.2% of these non-attenders had some measured preventive claim: gyn, GP or dental prevention within 24 months, or other screening within 36 months. The 30-month restriction is analytical, not a clinical eligibility recommendation. No claim of deliberate refusal or causality.\nImage: AI-generated illustration, built-in image generation, fictional person, saved in presentation/pitch-assets/clinic-editorial.png.`);
}

// 2. A literal-data native chart, backed by the project's recorded learning curve.
{
const s=base();
text(s,'title','Useful prediction. Smaller gains',72,63,1136,80,56,C.ink,true);
text(s,'auc','0.84',66,195,420,160,138,C.red,true);
text(s,'auc-description','ROC AUC on\nunseen women',76,355,400,86,31,C.ink);
text(s,'experiment-count','57 model experiments',76,487,420,45,28,C.ink,true);
text(s,'dataset-scale','1.34 million invitations',76,535,430,40,25,C.muted);
const nums=JSON.parse(await fs.readFile(path.join(ROOT,'presentation/assets/cisla.json'),'utf8'));
const curve=nums.learning_curve_gb;
const ch=s.charts.add('line',{
position:{left:510,top:197,width:698,height:335},
title:'Gradient boosting learning curve',titleTextStyle:{fontSize:23,fill:C.ink,bold:true},
categories:['1%','3%','10%','30%','100%'],
series:[{name:'Test ROC AUC',values:['0.01','0.03','0.1','0.3','1.0'].map(k=>curve[k]),line:{fill:C.red,width:4,style:'solid'},marker:{symbol:'circle',size:8,fill:C.red},valuesFormatCode:'0.000'}],
hasLegend:false,lineOptions:{smooth:false},
xAxis:{title:{text:'Share of training women',textStyle:{fontSize:19,fill:C.muted}},textStyle:{fontSize:19,fill:C.muted},line:{fill:C.grid,width:1,style:'solid'},majorGridlines:null},
yAxis:{min:0.80,max:0.85,majorUnit:0.01,numberFormatCode:'0.00',textStyle:{fontSize:18,fill:C.muted},line:{fill:'none',width:0},majorGridlines:{fill:C.grid,width:1,style:'solid'}},
dataLabels:{showValue:false},chartFill:C.paper,plotAreaFill:C.paper,chartLine:{fill:'none',width:0},plotAreaLine:{fill:'none',width:0}});
applyPresentationChartFont(ch,{fontFamily:FONT});
text(s,'next-question','What support would help?',76,597,1124,49,36,C.ink,true);
footer(s,'12-month attendance. Patient-separated test. Diminishing returns across tested approaches.',2);
notes(s,'0:25–1:00',spoken[1],`Sources: ${ROOT}/training/classifiers/ablation/report.md; training/classifiers/ablation/results/ablation.csv; training/classifiers/ablation/results/best_per_family.csv; presentation/assets/cisla.json.\n57 fits: 38 capacity, 16 learning curve, 3 engineered-feature fits. Best raw-feature boosting test AUC 0.841322; engineered-feature boosting 0.842292. Random patient-level 70/15/15 split, 201,851 test invitations. Settings selected on validation; all invitations for a woman remain together. ROC AUC is ranking performance, not 84% accuracy and not estimated intervention benefit.\nChart: recorded single-model learning curve: fractions 1%,3%,10%,30%,100%; test AUC .8151,.8279,.8356,.8391,.8412 (rounded recorded values). Categorical spacing is intentionally equal; labels show actual fractions.\nSeparate robustness experiment in exploration/MODEL_FINDINGS.md uses disjoint women and time windows: train 2020–2021, validation January–June 2023, test July–December 2024. Full-cohort AUC .832 on 17,989 invitations, restricted-cohort .819 on 16,718. Do not conflate that evaluation with this slide's random patient split.\nOperational segments use observable history; they do not identify personal causes. Diminishing returns are empirical, not a mathematical prediction ceiling.`);
}

// 3. Typographic contrast between measured records and research hypotheses.
{
const s=base(C.ink);
text(s,'title','The missing barrier',72,67,1136,85,62,C.paper,true);
text(s,'recorded-label','RECORDED IN THE DATA',76,220,520,30,18,C.light,true);
text(s,'recorded-1','Screening history',76,279,540,60,39,C.paper);
text(s,'recorded-2','Previous invitations',76,353,540,60,39,C.paper);
text(s,'recorded-3','Preventive care',76,427,540,60,39,C.paper);
text(s,'hypotheses-label','POSSIBLE BARRIERS FROM RESEARCH',692,220,520,30,18,C.salmon,true);
text(s,'barrier-1','“I feel healthy.”',692,279,516,60,39,C.paper);
text(s,'barrier-2','“I’m worried.”',692,353,516,60,39,C.paper);
text(s,'barrier-3','“Booking is difficult.”',692,427,516,60,39,C.paper);
text(s,'research-deliverable','28 sources. Seven proposed Czech tests.',76,565,1132,55,36,C.salmon,true);
footer(s,'Research informs hypotheses. Claims do not establish an individual woman’s reason.',3,C.light);
notes(s,'1:00–1:30',spoken[2],`Sources: ${ROOT}/report/README.md; report/report.js; exploration/NONATTENDANCE.md; exploration/MODEL_FINDINGS.md.\nThe report is a focused narrative review, not a registered systematic review: 28 annotated sources, seven proposed Czech A/B tests, six recommendations, downloadable briefs and planning calculator.\nLow perceived need: Altová et al. 2023, conference abstract: https://academic.oup.com/eurpub/article/33/Supplement_2/ckad160.404/7327426 . Abstract-level evidence, not reason prevalence in the VZP cohort.\nFear and experience: Altová dissertation 2024: https://dspace.cuni.cz/handle/20.500.11956/196025 . Small qualitative sample; no population prevalence claim.\nBooking friction is a plausible pathway, not observed failed booking in the supplied claims. The displayed statements are illustrative paraphrases of possible barriers, not patient quotations or labels predicted by the model.\nSeven test topics: perceived need, reminder salience, booking friction, fear/discomfort, practical constraints, provider connection, and screening-record correction. Record correction has a different primary endpoint from attendance.`);
}

// 4. Native comparison chart keeps the trial result and context visible.
{
const s=base();
text(s,'title','A concrete appointment can help',72,65,1136,82,56,C.ink,true);
text(s,'trial-context','English study of 26,054 previous non-attenders',76,159,1128,38,26,C.muted);
const ch=s.charts.add('bar',{
position:{left:64,top:238,width:665,height:349},
title:'Completed screening',titleTextStyle:{fontSize:24,fill:C.ink,bold:true},
categories:['Asked to book','Specific appointment'],
series:[{name:'Attendance',values:[0.12,0.22],fill:C.red,points:[{idx:0,fill:'#A3AAA0'},{idx:1,fill:C.red}],valuesFormatCode:'0%'}],
hasLegend:false,barOptions:{direction:'column',grouping:'clustered',gapWidth:145},
xAxis:{textStyle:{fontSize:21,fill:C.ink},line:{fill:C.grid,width:1,style:'solid'},majorGridlines:null},
yAxis:{min:0,max:0.30,majorUnit:0.10,numberFormatCode:'0%',textStyle:{fontSize:18,fill:C.muted},line:{fill:'none',width:0},majorGridlines:{fill:C.grid,width:1,style:'solid'}},
dataLabels:{showValue:true,position:'outEnd',numberFormatCode:'0%',numberFormatSourceLinked:false,textStyle:{fontSize:34,fill:C.ink,bold:true}},
chartFill:C.paper,plotAreaFill:C.paper,chartLine:{fill:'none',width:0},plotAreaLine:{fill:'none',width:0}});
applyPresentationChartFont(ch,{fontFamily:FONT});
text(s,'intervention','Offer a slot.\nMake changes easy.',784,253,446,144,45,C.red,true);
text(s,'pilot-label','PROPOSED CZECH PILOT',790,451,420,30,18,C.muted,true);
text(s,'pilot-population','Eligible overdue women,\nwith real centre capacity',790,499,420,85,27,C.ink);
footer(s,'Allgood et al., 2017. Rounded trial rates. Foreign evidence motivates a Czech test.',4);
notes(s,'1:30–2:10',spoken[3],`Primary source: Allgood et al. 2017, A second timed appointment after missing breast screening: a randomised controlled trial. https://pubmed.ncbi.nlm.nih.gov/28522311/ ; full paper https://pmc.ncbi.nlm.nih.gov/articles/PMC5489696/ .\n26,054 previous non-attendees across six NHS centres, England. Approximate attendance 22% with a second fixed appointment versus 12% with an open invitation to book. RR1.81 (95% CI1.70–1.93). Assignment used odd/even screening identifiers. Values plotted are rounded published summary rates. This is an English missed-appointment cohort, unlike Czech insurer-letter recipients. It is external intervention evidence, not a locally measured gain or proof that booking caused all non-attendance.\nCzech proposal: choose one defined, eligible overdue population, participating centres with reserved capacity, easy decline/reschedule, accurate referral instructions, preservation of ordinary care and balanced screening information.\nClinician endorsement alone should not be sold as an established solution: Mehta et al. 2024 https://pmc.ncbi.nlm.nih.gov/articles/PMC11074930/ found 12.5% vs11.4%, not significant.\nCzech referral policy changed from July2026 in justified exceptional situations; do not imply universal removal of referral requirements. https://www.mamo.cz/news-detail/cs/518-zmeny-v-organizaci-screeningove-mamografie-od-1-7-2026/ .`);
}

// 5. Typographic pilot comparison and explicitly conditional impact arithmetic.
{
const s=base(C.red);
text(s,'title','One focused Czech pilot',72,64,1136,83,61,C.white,true);
text(s,'allocation','Randomly assign eligible overdue women 1:1',76,164,1128,42,28,C.paper);
text(s,'arm-a','A',73,247,80,95,76,C.white,true);
text(s,'control','Current\ninvitation',183,258,410,100,34,C.white);
text(s,'arm-b','B',693,247,80,95,76,C.white,true);
text(s,'intervention','Invitation +\nappointment offer',803,258,405,100,34,C.white);
text(s,'primary-outcome','Completed mammography within 90 days',76,408,1128,48,34,C.white,true);
text(s,'economic-outcome','Cost per additional completed screening',76,466,1128,40,27,C.paper);
text(s,'conditional-impact','3,000',69,545,365,105,92,C.white,true);
text(s,'conditional-explanation','additional screenings per 100,000 women\nif a pilot achieves a +3 percentage point gain',438,565,770,74,25,C.white);
footer(s,'Illustrative gain. No Czech intervention effect has been measured.',5,C.paper);
notes(s,'2:10–3:00',spoken[4],`Proposal only; no prospective Czech intervention gain is established. Sources: ${ROOT}/report/report.js; report/README.md; presentation/three-minute-story.md.\nIndividual randomization 1:1 within a prespecified eligible cohort. Stratify by centre and prior attendance. Primary endpoint: completed qualifying mammography within90days from the same allocation date in both arms, with a prespecified claims definition and adequate reporting lag. Analyse all women as assigned. Measure delivery, offered and accepted appointment, booking, completion, refusals, unused slots, costs and prespecified equity comparisons. Monitor displacement of usual care. Preserve balanced information and informed choice.\nConditional arithmetic only: 100,000 women times 0.03 absolute increase =3,000 additional completed screenings. This is not a measured result or a forecast of UK effect transfer, and does not estimate lives saved.\nSample size must use the selected cohort's90-day baseline and worthwhile gain. The report's example20%vs23%, alpha.05,power80%,individual randomization gives2,943perarm, but that is not a verified90-day baseline for the proposed cohort. Clinic/centre randomization requires cluster-specific sizing.\nImplemented artifacts: working risk models, inference code, readable segments/trees, reproducible analyses and offline evidence report. Next step: choose one focused pilot with VZP.\nAssignment: ${ROOT}/Rakathon.pdf, pp6–9, asks for prediction, associated factors/segments, interventions and experimental evaluation.`);
}

await fs.mkdir(OUTPUT,{recursive:true});
await fs.mkdir(path.join(BUILD,'previews'),{recursive:true});
for(let i=0;i<presentation.slides.items.length;i++){
 const s=presentation.slides.items[i];
 const png=await presentation.export({slide:s,format:'png',scale:1.5});
 await fs.writeFile(path.join(BUILD,'previews',`slide-${i+1}.png`),new Uint8Array(await png.arrayBuffer()));
 const layout=await s.export({format:'layout'});
 await fs.writeFile(path.join(BUILD,'previews',`slide-${i+1}.json`),await layout.text());
 console.log(`Rendered slide ${i+1}`);
}
const montage=await presentation.export({format:'webp',montage:true});
await fs.writeFile(path.join(OUTPUT,'rakathon-pitch-preview.webp'),new Uint8Array(await montage.arrayBuffer()));
await fs.writeFile(path.join(BUILD,'presentation.json'),JSON.stringify(presentation.toProto()));
const candidate=path.join(BUILD,'candidate.pptx');
await(await PresentationFile.exportPptx(presentation)).save(candidate);
console.log('Draft exported');
const finalPath=path.join(OUTPUT,'rakathon-three-minute-pitch.pptx');
const result=await finalizePresentation({
 workspaceDir:ROOT,candidatePath:candidate,finalPath,
 pythonExecutable:PYTHON,
 integrityValidatorPath:path.join(SKILL,'container_tools/inspect_presentation_package_integrity.py'),
 layoutValidatorPath:path.join(SKILL,'container_tools/inspect_presentation_layout_geometry.py'),
 layoutArgs:['--expected-slide-size-emu','12192000,6858000','--validate-bullet-geometry','--validate-heading-fit'],
 explicitTotalSlideCount:5,requiredNativeChartOwnerSlides:[2,4],requiredNativeTableOwnerSlides:[],
 materializeLiteralChartWorkbooks:true,
 fontPolicy:{basis:'design',families:[FONT]},verifyArtifactToolImport:true,
 receiptPath:path.join(BUILD,'validation.json')
});
console.log(JSON.stringify(result));

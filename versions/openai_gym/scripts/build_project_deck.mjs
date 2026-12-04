/* Build the editable course presentation and attach the offline demonstrations. */
import fs from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import {fileURLToPath, pathToFileURL} from 'node:url';
import {execFileSync} from 'node:child_process';

// Validators have no stdin. Some Linux sandboxes reject Node's unused child stdin pipe.
import childProcess from 'node:child_process';
import {syncBuiltinESMExports} from 'node:module';
import fsSync from 'node:fs';
import {tmpdir} from 'node:os';
const originalSpawn = childProcess.spawnSync;
if (originalSpawn('/usr/bin/true').error?.code === 'EPERM') {
 childProcess.spawnSync = (program,args,options={}) => {
  if (options.stdio || options.input != null) return originalSpawn(program,args,options);
  const temp=fsSync.mkdtempSync(path.join(tmpdir(),'rl-deck-stdio-'));
  const files=['out','err'].map(f=>path.join(temp,f));const fds=files.map(f=>fsSync.openSync(f,'w+'));
  try {
   const result=originalSpawn(program,args,{...options,stdio:['ignore',...fds]});
   [result.stdout,result.stderr]=files.map(f=>fsSync.readFileSync(f,options.encoding??null));
   result.output=[null,result.stdout,result.stderr];return result;
  } finally {fds.forEach(fd=>fsSync.closeSync(fd));fsSync.rmSync(temp,{recursive:true,force:true});}
 };
 syncBuiltinESMExports();
}
const ROOT=path.dirname(path.dirname(fileURLToPath(import.meta.url)));
const runtime=process.env.CODEX_PRIMARY_RUNTIME_DEPENDENCIES??path.join(os.homedir(),'.cache/codex-runtimes/codex-primary-runtime/dependencies');
process.env.RUNTIME_NODE_MODULES??=path.join(runtime,'node/node_modules');
const skill=process.env.PRESENTATIONS_SKILL??path.join(os.homedir(),'.codex/plugins/cache/openai-primary-runtime/presentations/26.1123.11515/skills/presentations');
const {Presentation,PresentationFile}=await import(pathToFileURL(path.join(process.env.RUNTIME_NODE_MODULES,'@oai/artifact-tool/dist/artifact_tool.mjs')));
const {finalizePresentation}=await import(pathToFileURL(path.join(skill,'container_tools/artifact_tool_utils.mjs')));
const runArg=process.argv[2];
const preview=runArg==='--preview';
if(!runArg)throw Error('Pass the completed sweep directory, or --preview to inspect the method slides.');
const run=preview?null:path.resolve(runArg);
const data=preview?null:JSON.parse(await fs.readFile(path.join(run,'analysis/summary.json'),'utf8'));
const native=Boolean(run && path.basename(run).startsWith('openai_gym_omx_'));
const backend=native?'OpenAI Gym 0.26.2':'Gymnasium';
const demo=native?JSON.parse(await fs.readFile(path.join(run,'analysis/native_video.json'),'utf8')):null;
const D=native?path.dirname(demo.poster):'image/mujoco/v6_mujoco_demo_20261128T100440_575507Z';
const V=native?demo.video:'video/mujoco/v6_mujoco_demo_20261128T100440_575507Z/v6_ppo_seed8000.mp4';
const p=Presentation.create({slideSize:{width:1280,height:720}});
const F='Noto Sans CJK KR', C={ink:'#182F3D',muted:'#506875',line:'#D6E2E4',light:'#EDF5F4',teal:'#096F66',orange:'#A95130',purple:'#775E99',paper:'#FFFFFF'};
const noLine={fill:'none',width:0}; const media=[];
function txt(s,str,x,y,w,h,size=27,{bold=false,color=C.ink,align='left'}={}){
 const a=s.shapes.add({name:String(str).slice(0,64),geometry:'textbox',position:{left:x,top:y,width:w,height:h},fill:'none',line:noLine});
 a.text=String(str);a.text.style={typeface:F,fontSize:size,bold,color,alignment:align,verticalAlignment:'middle',
 insets:{left:0,right:0,top:0,bottom:0},wrap:'none',autoFit:'none'};return a;
}
function rule(s,x,y,w,color=C.line,h=2){s.shapes.add({name:'구분선',geometry:'rect',position:{left:x,top:y,width:w,height:h},fill:color,line:noLine})}
function slide(title,note){let s=p.slides.add();s.background.fill=C.paper;s.speakerNotes.text=note;if(title){txt(s,title,64,42,1155,76,47,{bold:true});rule(s,65,131,1150)}return s;}
function caption(s,t){txt(s,t,67,643,1148,42,20,{color:C.muted});}
function para(s,title,body,y,{x=67,w=1150}={}){txt(s,title,x,y,w,44,29,{bold:true,color:C.teal});txt(s,body,x,y+53,w,70,25);}
async function pic(s,location,x,y,w,h,alt){const bytes=await fs.readFile(path.join(ROOT,location));return s.images.add({blob:new Uint8Array(bytes),contentType:location.endsWith('.jpg')?'image/jpeg':'image/png',alt,fit:'contain',position:{left:x,top:y,width:w,height:h}})}
function table(s,values,x,y,width,height,colWidths,size=23){const t=s.tables.add({rows:values.length,columns:values[0].length,left:x,top:y,width,height,columnWidths:colWidths,values});
 t.styleOptions={headerRow:false,bandedRows:false,bandedColumns:false,firstColumn:false,lastColumn:false};
 t.borders.assign({style:'solid',fill:'#BFCFD2',width:.7});
 for(let i=0;i<values.length;i++){
  t.rows[i].height=height/values.length;
  for(let j=0;j<values[i].length;j++){
   const cell=t.getCell(i,j);cell.fill=i===0?'#214653':(i%2?'#FFFFFF':'#F0F6F5');
   cell.text.style={typeface:F,fontSize:size,bold:i===0||j===0,color:i===0?'#FFFFFF':C.ink,alignment:'left',verticalAlignment:'middle'};
  }
 }
 return t;
}
const axisText={typeface:F,fontSize:17,fill:C.muted};
function chart(s,type,opts){return s.charts.add(type,{chartFill:'#FFFFFF',plotAreaFill:'#FFFFFF',chartLine:noLine,plotAreaLine:noLine,...opts});}
async function movieSlide(title,poster,movie,embedName,description,notes){let s=slide(title,notes);await pic(s,poster,141,148,998,455,'동영상 미리보기. 클릭하면 재생됩니다.');caption(s,description);media.push({slide:p.slides.items.length,path:movie,name:embedName});return s;}
const relative=(p)=>path.relative(ROOT,p);
const lineages=native?'image/openai_gym/lineage.csv':'image/training/full_history/v6_full_lineage_metrics.csv';
{
 const s=slide(null,'연구 질문은 기준 경로에 더한 PPO 보정의 크기와 학습 조건이 집기·이송 성공에 미치는 영향이다. 표지 사진은 운영자가 PPO 사용을 확인한 11월 시나리오 A 촬영본의 62초 장면이다. 출처 video/original/KakaoTalk_20261124_102736920.mp4');
 txt(s,'OpenMANIPULATOR-X',65,89,1130,53,39,{bold:true,color:C.teal});
 txt(s,'로봇팔 집기·이송의\nPPO 관절 보정',61,193,625,183,62,{bold:true});
 txt(s,'MuJoCo 학습과 실물 제어 비교',65,426,600,57,31,{color:C.muted});
 txt(s,'학습 설정과 보정 강도를 바꾸면\n같은 배치에서 집기 성공률이 얼마나 달라질까?',65,504,613,71,23);
 await pic(s,'image/robot/ppo_lift_scenario_a.jpg',704,166,510,357,'실물 로봇이 파란 블록을 들어 올리는 시나리오 A');
 rule(s,65,605,1147);txt(s,`딥 강화학습 프로젝트   ·   ${backend} / MuJoCo   ·   PyTorch / Stable-Baselines3`,66,622,1146,45,22,{color:C.muted});
}
{
 const s=slide('두 물체 중 하나를 골라 운반한다',`${backend} API에 맞춘 커스텀 MuJoCo 환경이다. 물체에 가상 부착을 하지 않고 손가락 접촉과 물리로 운반한다. 받침 높이, x·y 좌표, 물체 방향을 무작위화한다. 출처 source/omx_train_ws/configs/omx_turtlebot3_v6.yaml 및 envs/omx_turtlebot3_v5_env.py.`);
 await pic(s,D+'/scene_only.jpg',67,160,543,439,'실행한 v6 MuJoCo 장면');
 para(s,`${backend} · MuJoCo 환경`,'고정된 베이스와 4관절 팔을 사용한다.\n선반 위 두 물체의 위치와 방향이 달라진다.',173,{x:649,w:570});
 para(s,'성공 판정','지정된 물체를 집어 오른쪽으로 회전한 뒤\n운반차에 놓고 시작 자세로 돌아와야 한다.',337,{x:649,w:570});
 txt(s,'물리 적분 2 ms  ·  정책 제어 20 ms',650,523,550,50,24,{bold:true,color:C.teal});
 caption(s,'RGB 마커 모서리 투영과 PnP로 위치를 추정한다. 에피소드마다 물체 ID와 선반 배치를 초기화한다.');
}
{
 const s=slide('관측과 행동, 정책과 가치 함수','관측은 69개 숫자로 구성된다. 정책은 이미지 한 장을 입력받지 않는다. 훈련 중 대각 Gaussian 행동을 표집하고 평가는 그 평균을 결정론적으로 사용한다. Critic은 할인된 미래 보상 기댓값을 회귀한다. 출처 reports/ppo_model_spec.json, reports/RL_TRAINING_GUIDE.md, https://stable-baselines3.readthedocs.io/en/master/modules/ppo.html');
 table(s,[['항목','입력 또는 출력','이 작업에서의 역할'],['관측 o','69개 수치','관절·손끝·목표·마커·진행 단계·이전 행동'],['정책 π(o)','69 → 128 → 128 → 4','각 관절에 더할 연속 보정 행동의 평균'],['가치 V(o)','69 → 128 → 128 → 1','현재 관측에서 얻을 할인 미래 보상 추정'],['행동 a','4개 값, 각각 −1~1','기준 경로에 제한된 크기로 반영']],67,174,1146,351,[216,326,604]);
 txt(s,'PPO는 가치 추정으로 행동의 이점을 구하고, 확률비 클리핑으로 정책을 갱신한다.',68,558,1128,63,27,{bold:true,color:C.teal});
 caption(s,'Actor와 Critic은 각각 Tanh 은닉층 두 개를 쓴다. 학습할 때 행동을 표집하고, 평가 때는 평균 행동을 사용한다.');
}
{
 const s=slide('보상은 경로 진전과 작업 완료를 반영한다','오차는 관절 목표까지의 거리다. 5(e이전−e현재)는 같은 스텝의 물리 적분 전후 오차 차이다. 보상은 환경이 계산하고 PPO가 이를 관측해 학습한다. 충돌, 낙하, 높이 이탈 등의 패널티는 코드 분기에 따라 적용한다. 실제 적용 순서와 단계·실패 조건은 frozen v5 _arm_step 및 v5 step.');
 txt(s,'일반 제어 스텝에서 받는 보상',68,162,1100,53,29,{bold:true,color:C.teal});
 txt(s,'5 × 목표 오차 감소량 − 0.005 − 0.003‖a‖² − 0.002‖a − 이전 a‖²',69,227,1141,75,32,{bold:true});
 rule(s,68,329,1142);
 table(s,[['이벤트','보상','의미'],['경유점 도달 / 일반 단계 완료','+1 / +8','기준 경로와 작업 순서를 따라 진행'],['전체 작업 성공','+50','배치와 시작 자세 복귀까지 완료'],['충돌·낙하 / 접근 중 관측 만료','−15 / −20','실패 유형에 따라 종료']],67,350,1145,253,[440,215,490],22);
 caption(s,'누적 보상에는 행동의 크기와 변화량도 들어간다. 성공률과 성공한 작업의 시간도 함께 평가한다.');
}
{
 const s=slide('학습 조건과 평가 설계','네 설정 모두 공통 v5 400,000스텝 체크포인트와 옵티마이저 상태를 이어받았다. 학습 시드 642,1642,2642. 관측·보상·신경망을 유지하고 각 모델을 200,704스텝 학습했다. 초기 조건 해시를 검증하여 평가 시드 9000~9049를 짝지었다. 출처 configs/v6_ppo_sweep.json, scripts/run_ppo_sweep.py.');
 table(s,[['설정','학습률','할인율 γ','엔트로피 계수'],['기본 PPO','0.00015','0.995','0.002'],['학습률 2배','0.00030','0.995','0.002'],['할인율 낮춤','0.00015','0.980','0.002'],['엔트로피 계수 10배','0.00015','0.995','0.020']],67,160,1146,301,[353,261,254,278]);
 txt(s,'학습 시드 3개 × 설정 4종 = 모델 12개',68,482,1141,57,32,{bold:true,color:C.teal});
 txt(s,'모델마다 200,704스텝을 추가 학습하고 같은 50개 배치에서 평가한다.',69,550,1139,52,26);
 caption(s,'공통 PPO 설정은 환경 4개, rollout 512, 배치 256, epoch 5, GAE λ 0.95, clip 0.20, value 계수 0.5다.');
}
{
 const s=slide(native?'기본 PPO의 전체 학습 이력':'배포 v6의 전체 학습 이력',native?'공통 v5 체크포인트까지의 실제 로그와 OpenAI Gym에서 독립적으로 학습한 기본 설정 시드 642의 전체 추가 학습 기록이다. 출처 '+lineages:'부모 v5는 총 1,001,472스텝까지 별도로 학습했지만 배포 v6는 400,000스텝 체크포인트에서 분기했다. 차트는 100개 이내의 최근 완료 에피소드 평균이며 분기 앞뒤에 새 점을 보간하지 않았다. v0~v6의 여덟 회차 원본 그래프는 image/training/full_history/. 출처 '+lineages);
 const rows=(await fs.readFile(path.join(ROOT,lineages),'utf8')).trim().split(/\r?\n/).slice(1).map(r=>r.split(','));
 const stages=[...new Set(rows.map(r=>r[0]))];
 const series=stages.map((key,i)=>{const v=rows.filter(r=>r[0]===key&&r[1]==='rollout/ep_rew_mean');return {name:i?'v6 적응 학습':'v5 사전 학습',values:v.map(r=>Number(Number(r[3]).toFixed(6))),xValues:v.map(r=>Number(r[2])/1000),line:{fill:i?C.orange:C.teal,width:2.5},marker:{symbol:'none'}}});
 chart(s,'scatter',{position:{left:65,top:163,width:1145,height:367},title:'학습 에피소드 평균 누적 보상',titleTextStyle:{typeface:F,fontSize:21,fill:C.ink},scatterOptions:{style:'line'},series,hasLegend:true,legend:{position:'bottom',textStyle:axisText},xAxis:{min:0,max:610,majorUnit:100,textStyle:axisText,title:{text:'누적 학습 스텝 (천)',textStyle:axisText}},yAxis:{textStyle:axisText,majorGridlines:{fill:C.line,width:1}}});
 txt(s,'v5 400,000스텝  +  v6 200,704스텝  =  600,704스텝',68,550,1142,61,31,{bold:true,color:C.teal});
 caption(s,'청록색 선은 분기까지의 v5 기록, 주황 선은 v6 추가 학습 기록이다. 학습 보상은 별도 배치의 평가 점수와 구분한다.');
}
if(!preview){
 const stats=data.stats, keys=Object.keys(stats);const fmt=(x,n=2)=>x==null?'—':x.toFixed(n);const signed=(x,n=1)=>(x>0?'+':'')+fmt(x,n);
 const common=data.common_layouts_all_models.length;const evidence=relative(path.join(run,'analysis/summary.json'));const notes='출처 '+evidence;
 const bySuccess=[...keys].sort((a,b)=>stats[b].successes-stats[a].successes);const best=bySuccess[0];const worst=bySuccess.at(-1);
 const ranks=bySuccess.filter(c=>stats[c].successes===stats[best].successes).map(c=>stats[c].label).join('·');
 {
  const s=slide('학습 시드별 성공 횟수',`점수는 보관된 모델을 다시 읽어 평가한 50개 에피소드의 성공 횟수다. 세 시드는 같은 50개의 초기 배치를 사용했다. 합계의 분모 150에는 배치 반복이 포함된다. ${notes}`);
  table(s,[['PPO 설정','시드 642','시드 1642','시드 2642','전체 성공률'],...keys.map(c=>[stats[c].label,...stats[c].successes_by_training_seed.map(n=>n+' / 50'),fmt(stats[c].success_pct,1)+'%'])],67,170,1145,319,[322,191,195,195,242],23);
  txt(s,`최고 평균 성공률  ${ranks}  ${stats[best].successes}/150회`,69,515,1136,71,30,{bold:true,color:C.teal});
  const comparison=stats[bySuccess.find(c=>c!=='base')];
  const ci=comparison.paired.success_pp_ci95;
  caption(s,`${comparison.label}의 기본 대비 성공률 차이는 ${signed(comparison.paired.delta_success_pp)}%p, 배치 재표집 95% 구간은 ${signed(ci[0])}~${signed(ci[1])}%p였다.`);
 }
 {
  const s=slide('완료 시간과 에피소드 보상',`시간은 모든 12개 모델이 성공한 배치 ${common}개에 한정했다. 보상은 모델당 50개 평가 전체 평균이다. 기본 대비 차이는 대응 비교다. ${notes}`);
  table(s,[['PPO 설정','공통 성공 시간','전체 평균 보상','성공 전환 / 실패 전환¹'],...keys.map((c,i)=>[stats[c].label,fmt(stats[c].common_success_seconds)+'초',fmt(stats[c].return_all),i?`${stats[c].paired.gained}회 / ${stats[c].paired.lost}회`:'기준'])],67,166,1148,322,[299,249,253,347],23);
  txt(s,`공통 성공 배치 ${common}개에서 기본은 ${fmt(stats.base.common_success_seconds,3)}초, 할인율 0.98은 ${fmt(stats.gamma_low.common_success_seconds,3)}초였다.`,68,515,1140,64,29,{bold:true,color:C.teal});
  caption(s,'¹ 기본 설정과 같은 학습 시드·평가 배치에서 성공 여부가 바뀐 횟수다. 시간은 MuJoCo의 물리 시간이다.');
 }
 {
  const s=slide('실패 위치와 정책 갱신',`작업 종료 사유는 환경의 최종 판정을 사용한다. 갱신량은 98개 rollout의 train/approx_kl를 모두 사용했다. PPO 출력 분포의 학습 표준편차와 결정론적 평가 결과를 구분한다. ${notes}`);
  const stale=c=>stats[c].outcomes.stale_rgb_target??0;const timeouts=c=>stats[c].outcomes.phase_timeout??0;
  table(s,[['PPO 설정','RGB 만료','단계 초과','기타 실패','평균 근사 KL','최종 탐험 σ¹'],...keys.map(c=>[stats[c].label,''+stale(c),''+timeouts(c),''+(stats[c].n-stats[c].successes-stale(c)-timeouts(c)),fmt(stats[c].mean_kl,4),fmt(stats[c].mean_final_std,3)])],67,169,1146,313,[289,142,142,145,170,258],21);
  txt(s,`할인율 0.98에서 접근 중 목표 관측 만료가 ${stale("base")}회에서 ${stale("gamma_low")}회로 줄었다.`,68,517,1138,69,29,{bold:true,color:C.teal});
  caption(s,'¹ 마지막 학습 업데이트에서 기록한 행동 분포 표준편차의 세 모델 평균이다. 평가 실행은 평균 행동을 사용했다.');
 }
 {
  const s=slide(native?'OpenAI Gym에서 바꾼 보정 강도':'기존 v6의 보정 강도 실험',`동일한 저장 v6 모델에서 보정 계수만 바꾸었다. 0.00은 영벡터를 넣은 MuJoCo 내부 기준 경로다. 0.06 및 0.12는 동일 PPO 행동을 각 계수로 반영한다. 행동 비용은 계수 적용 전 행동에 부과된다. 출처 data/runs/${data.scale_run_id}/summary.json`);
  const sc=data.archived_scale_study;table(s,[['보정 계수','성공 횟수','공통 성공 시간','평균 누적 보상'],...sc.conditions.map(r=>[fmt(r.residual_scale),`${r.successes} / ${r.episodes}`,fmt(r.common_success_mean_time_s)+'초',fmt(r.mean_total_reward)])],67,170,1145,291,[228,253,325,339]);
  txt(s,`세 조건의 공통 성공 배치  ${sc.common_success_n} / 50개`,68,499,1140,61,32,{bold:true,color:C.teal});
  caption(s,'계수 0.00은 MuJoCo 기준 경로를 그대로 따른다. 실물의 기본 mp_control과는 경로 생성 방식이 다르다.');
 }
 if(native){
  await movieSlide('OpenAI Gym에서 실행한 OMX 로봇팔',demo.poster,V,'mujoco_ppo.mp4',
    `할인율 0.98 · 학습 시드 ${demo.training_seed} · 평가 배치 ${demo.layout} · 물리 시간 ${demo.simulated_seconds.toFixed(2)}초 · 1배속`,
    `새로 학습한 PPO를 저장한 뒤 첫 평가 배치에서 다시 실행했다. 성공·물리 시간·누적 보상이 평가 행과 일치했다. ${V}`);
 }else{
 await movieSlide('MuJoCo에서 실행한 v6 PPO',D+'/05_ROTATE_RIGHT.png',V,'mujoco_ppo.mp4','화면을 누르면 재생된다. 시드 8000에서 물체 집기·운반·배치·시작 자세 복귀까지 30.50초가 걸렸다.',`저장된 v6 정책을 MuJoCo에서 결정론적으로 실행한 실제 렌더링이다. 영상은 성공한 한 회차를 선택했다. 출처 ${V} 및 reports/MUJOCO_VIDEO_VALIDATION.md.`);
 }
 {
  const s=slide('MuJoCo와 실물의 팔 동작이 다른 이유','실물 설명 범위는 성공한 mp_control + ROS C++ relay 경로다. 시뮬레이션에서 접촉·경유점 진행 정보가 정책에 들어가지만 실물 observer는 일부 슬롯을 기본값으로 채운다. 실물에서는 joint3 좌표 변환, pitch/yaw 제약과 유사한 구간 재전송 억제도 적용된다. 실제 모터 지연·마찰 기여도는 따로 계측하지 않았다. 출처 reports/SIM_TO_REAL_CONTROL.md, source/robot_packages/omx_turtlebot3_control_cpp/src/ros_policy_relay.cpp, https://mujoco.readthedocs.io/en/stable/computation/index.html#actuation-model');
  table(s,[['비교 항목','MuJoCo 학습·평가','실물 mp_control + PPO'],['기준 경로','역기구학이 만든 관절 경유점','카메라 정렬과 실측 파지 자세로 경로 구성'],['보정 적용','20 ms마다 다음 관절 목표에 누적','경로 구간을 받을 때 목표각에 소량 가산'],['정책 관측','모의 마커 위치·접촉·경유점 진행률','실제 카메라·관절과 일부 고정 관측값'],['실행 장치','접촉을 포함한 물리 엔진과 위치 서보','ROS 궤적 제어기와 실물 모터']],67,166,1147,365,[204,437,506],22);
  txt(s,'같은 정책이라도 입력 관측과 기준 경로, 보정을 적용하는 시점이 달라진다.',68,566,1141,58,27,{bold:true,color:C.teal});
  caption(s,'실물 로그에서 전송된 구간의 마지막 목표각은 PPO 보정으로 최대 0.00144 rad 달라졌다.');
 }
 await movieSlide('실물 비교 영상', 'image/robot/mp_control_vs_ppo_hardware.png','video/comparison/mp_control_vs_ppo_hardware.mp4','robot_comparison.mp4','왼쪽은 기본 mp_control, 오른쪽은 mp_control + PPO다. 화면을 누르면 48초간 재생된다.',`촬영자가 제어 조건을 확인했다. 왼쪽 6월 원본 75~121초, 오른쪽 11월 원본 시나리오 A 44~86초에서 실물 화면을 사용했다. 물체·배치·카메라가 달라 실물 속도 비교에는 사용하지 않았다. 출처 video/comparison/physical_comparison.json, https://youtu.be/wjoOCyJBLjs`);
 {
  const s=slide('결론',`모델별 결과와 조건부 부트스트랩 신뢰구간은 ${evidence} 및 ${native?'reports/OPENAI_GYM_OMX.md':'reports/PPO_PARAMETER_ANALYSIS.md'}에서 확인할 수 있다. 50개 초기 배치와 세 학습 시드, 하나의 공유 부모 체크포인트에 대한 실험이다. 추가 학습 전 모델은 같은 환경에서 ${data.frozen_parent_reference.successes}/50회 성공했다. 실물 영상은 온라인 정책 튜닝 효과의 대조 실험이 아니다.`);
  para(s,'학습 설정',`${ranks}에서 ${stats[best].successes}/150회 성공했다.\n기본 설정의 실패 ${stats[best].paired.gained}회가 성공으로 바뀌었고, 반대로 실패한 경우는 ${stats[best].paired.lost}회였다.`,159);
  const zero=data.archived_scale_study.conditions[0],full=data.archived_scale_study.conditions.at(-1);
  para(s,'보정의 기여',`기존 v6의 성공은 보정 0.00에서 ${zero.successes}/50회, 0.12에서 ${full.successes}/50회였다.\n강한 보정은 한 배치의 시간 초과를 해소했고, 다른 여섯 배치에서 관측이 만료됐다.`,309);
  para(s,'실물 적용','촬영본과 명령 로그에서 이송 절차와 보정 명령을 확인했다.\n실물에서 설정별 성공률을 비교하려면 같은 물체와 배치에서 반복 시험해야 한다.',464);
 }
 {
  const s=slide('부록 · 설정별 전체 학습 곡선',`각 시점에서 학습 시드 세 개의 기록을 모았다. 네 설정의 환경과 초기 체크포인트는 고정했다. 학습 성공률은 최근 최대 100개 에피소드의 성공률이다. 원본 progress.csv와 env_N.monitor.csv는 ${relative(run)}에 보관했다.`);
  const metrics=['rollout/ep_rew_mean','train/std'];const legendShort=['기본','학습률 2배','할인율 0.98','엔트로피 10배'];
  const lines=(await fs.readFile(path.join(run,'analysis/training_rollouts.csv'),'utf8')).trim().split(/\r?\n/);
  const fields=lines.shift().split(',');
  const rollouts=lines.map(line=>Object.fromEntries(line.split(',').map((v,i)=>[fields[i],fields[i]==='condition'?v:(v===''?null:Number(v))])));
  const logs=keys.map(c=>data.training_seeds.map(seed=>rollouts.filter(r=>r.condition===c&&r.training_seed===seed)));
  metrics.forEach((key,i)=>{
   const series=logs.map((g,k)=>{let xy=g[0].map((r,j)=>({x:r['time/total_timesteps']/1000,v:g.map(l=>l[j][key])})).filter(r=>r.v.every(Number.isFinite));return {name:legendShort[k],xValues:xy.map(v=>v.x),values:xy.map(v=>Number((v.v.reduce((a,b)=>a+b)/v.v.length).toFixed(6))),line:{fill:[C.ink,C.orange,C.teal,C.purple][k],width:2},marker:{symbol:'none'}}});
   chart(s,'scatter',{position:{left:i?646:62,top:170,width:572,height:376},title:['학습 에피소드 평균 누적 보상','탐험 분포의 평균 표준편차'][i],titleTextStyle:{typeface:F,fontSize:19},scatterOptions:{style:'line'},series,hasLegend:i===0,legend:{position:'bottom',textStyle:{...axisText,fontSize:13}},xAxis:{min:0,max:202,majorUnit:50,title:{text:'추가 학습 스텝 (천)',textStyle:axisText},textStyle:axisText},yAxis:{min:i ? 0.60 : undefined,textStyle:axisText,majorGridlines:{fill:C.line,width:1}}});
  });
  caption(s,'선은 설정별 학습 시드 3개의 평균이다. 그래프와 같은 시점의 로그·12개 모델 파일·시드별 평가 수치를 폴더에 보관했다.');
 }
 {
  const replay=JSON.parse(await fs.readFile(path.join(run,'analysis/case_video.json'),'utf8'));
  const stopped=replay.conditions.find(key=>!replay.outcomes[key].success);
  const finished=replay.conditions.find(key=>replay.outcomes[key].success);
  const elapsed=key=>fmt(replay.outcomes[key].time_s)+'초';
  await movieSlide('부록 · 같은 배치에서 갈라진 두 모델',replay.poster,replay.video,'paired_ppo_case.mp4',
    `배치 ${replay.eval_seed}에서 ${stats[stopped].label} 모델은 ${elapsed(stopped)}에 멈췄고, ${stats[finished].label} 모델은 ${elapsed(finished)}에 완주했다.`,
    `같은 물체 배치와 카메라를 고정한 실제 MuJoCo 정책 재실행이다. 학습 시드 ${replay.training_seed}에서 기본 설정과 변경 설정의 성공·관측 만료가 갈린 첫 배치를 선택했다. 왼쪽과 오른쪽의 성공 여부·종료 시간·누적 보상이 보관한 평가 행과 일치했다. 이 한 장면의 비교와 600회 평균은 각각 해석한다. 출처 ${relative(path.join(run,'analysis/case_video.json'))}`);
 }
}
const build=preview?'/tmp/rl_slides_method_preview':path.join(run,'presentation_build');await fs.mkdir(build,{recursive:true});
const draft=path.join(build,'authored.pptx');await (await PresentationFile.exportPptx(p)).save(draft);
if(preview){console.log(draft);process.exit(0);}
const spec=path.join(build,'media.json');await fs.writeFile(spec,JSON.stringify(media,null,2));const candidate=path.join(build,'candidate.pptx');
execFileSync('/usr/bin/python3',[path.join(ROOT,'scripts/embed_presentation_videos.py'),draft,candidate,spec],{stdio:'inherit'});
const final=path.join(ROOT,'ppt',native?'OMX_OpenAI_Gym_실험결과.pptx':'OMX_PPO_실험결과.pptx');
const toolsdir=path.join(skill,'container_tools');
await finalizePresentation({workspaceDir:ROOT,candidatePath:candidate,finalPath:final,pythonExecutable:path.join(runtime,'python/bin/python'),integrityValidatorPath:path.join(toolsdir,'inspect_presentation_package_integrity.py'),layoutValidatorPath:path.join(toolsdir,'inspect_presentation_layout_geometry.py'),layoutArgs:['--expected-slide-size-emu','12192000,6858000','--validate-bullet-geometry','--validate-heading-fit',...[3,4,5,7,8,9,10,12].flatMap(n=>['--require-native-table-slide',String(n)])],requiredNativeTableOwnerSlides:[3,4,5,7,8,9,10,12],requiredNativeChartOwnerSlides:[6,15],materializeLiteralChartWorkbooks:true,fontPolicy:{basis:'design',families:[F]},verifyArtifactToolImport:true,receiptPath:path.join(build,'validation.json')});
if(native){
 const images=path.join(ROOT,'image','openai_gym','slides');
 await fs.mkdir(images,{recursive:true});
 for(let i=0;i<p.slides.items.length;i++){
  const png=await p.export({slide:p.slides.items[i],format:'png',scale:1});
  await fs.writeFile(path.join(images,`slide-${String(i+1).padStart(2,'0')}.png`),new Uint8Array(await png.arrayBuffer()));
 }
}
console.log(final);

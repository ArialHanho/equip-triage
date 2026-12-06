"""V6: nested temporal syntax and Korean endings; past tests are development."""
import hashlib
import random
from .temporal_study import training_rows as old_training,data as old_data
from .data import STATUS,panel,encoded
from equip_triage.joint import prepare

NESTED=(
 ('For {c}, the current reading, after an earlier {p}, is {s}.','{c}에서 현재 판독은 이전 {p} 확인 이후 {s}.'),
 ('After {p} was reported earlier, the value currently observed at {c} is {s}.','이전에 {p}로 기록된 {c}의 현재 관측값은 {s}.'),
 ('Currently at {c}, following the historical {p}, the measured result is {s}.','현재 {c}에서, 과거 {p}였던 조건을 지나, 측정값은 {s}.'),
 ('The old reading for {c} was {p}. The current measurement is {s}.','과거 {c}의 값이 {p}였으나 현재 측정한 결과는 {s}.'),
 ('At {c}, the current recheck is {s}. This is separate from the previous {p}.','{c} 현재 재확인값: {s}. 예전 {p} 기록과 구분.'),
 ('The latest {c} reading, unlike the previously recorded {p}, is {s}.','{c} 최신 판독은, 앞서 기록한 {p}와 달리, {s}.'),
 ('Earlier value {p}; the current result of a recheck at {c} is {s}.','이전 값 {p}; {c} 재점검에서 지금 얻은 결과는 {s}.'),
 ('For {c}, {s} is observed now. The historical note says {p}.','{c}에서 지금 관측된 값: {s}. 과거 메모는 {p}.'),
)
CAL=(
 ('kr_c0','The current reading at {c}, after previous {p}, is {s}.','{c} 현재 판독은, 이전 {p} 이후 다시 측정한 값으로, {s}.'),
 ('kr_c1','Current result {s} at {c}; the old {p} is historical.','{c} 현재 결과가 {s}으로 확인됨; 과거 {p}와 구별함.'),
 ('kr_c2','Previously {p} at {c}; the most recent observation is {s}.','과거 {p}였던 {c}의 가장 최근 관측값은 {s}.'),
 ('kr_c3','The old {p} precedes the current {s} at {c}.','{c}에서 이전 {p}에 이어 현재 재확인한 값은 {s}.'),
)
FINAL=(
 ('kr_f0','Current verified reading for {c}: {s}. Before rechecking: {p}.','{c}의 현재 확인 결과는, 재확인 전 {p}였다는 기록과 달리, {s}.'),
 ('kr_f1','For {c}, previous {p}; current locally observed value {s}.','{c}에서 과거에 {p}로 적었지만 지금 확인한 판독값은 {s}.'),
 ('kr_f2','The latest observation at {c} is {s}, following an earlier {p}.','{c} 현재 관측값은 {s}으로 기록되었고 앞선 관측은 {p}.'),
 ('kr_f3','At {c}, the current reading is {s}; keep {p} in the old record.','이전 {p} 기록이 남아 있는 {c}를 현재 재측정한 결과는 {s}.'),
 ('kr_f4','Earlier {p}; the current measurement at {c} gives {s}.','{c}는 과거 {p}로 기록됨. 현재 판독에서는 {s}으로 확인됨.'),
 ('kr_f5','Current {s} at {c}; the preceding check gave {p}.','현재 {c}의 측정 결과는, 이전 확인에서 {p}였던 상황을 지나, {s}.'),
 ('kr_f6','For {c}, now {s}, unlike the previous observation {p}.','과거 기록의 {p}와 비교할 때 지금 {c}에서 관측한 값은 {s}.'),
 ('kr_f7','The reading now is {s} at {c}. Previous result: {p}.','{c}에서 지금 확인한 값은 {s}이며 과거 결과는 {p}.'),
)

def training_rows():
 base=old_training();rng=random.Random(620261205);aug={}
 for _ in range(40000):
  lang=rng.randrange(2);label=rng.randrange(3);past_label=rng.randrange(3)
  status=rng.choice(STATUS[label])[lang];past=rng.choice(STATUS[past_label])[lang]
  lane=rng.choice(('port A','channel A','port B','channel B') if lang==0 else ('A 포트','A 채널','B 포트','B 채널'))
  phrase=status
  if lang==1 and rng.randrange(3)==0:phrase+=rng.choice(('으로','이라고','임'))
  frame=rng.choice(NESTED)[lang];text=frame.format(c=lane,s='__CURRENT__',p=past)
  start=text.index('__CURRENT__');text=text.replace('__CURRENT__',phrase)
  if len(text.encode('utf-8'))>160:continue
  row=dict(text=text,label=label,start=start,end=start+len(phrase),family='nested_temporal_training')
  aug.setdefault((text,label,start),row)
  if len(aug)==4096:break
 return base+list(aug.values())

def data(part):
 if part=='selection':return old_data('test')
 frames,size,source=(CAL,8,'train') if part=='calibration' else (FINAL,12,'test')
 rows=[e for fi,f in enumerate(frames) for rep in range(size) for e in panel(source,f,fi+150,rep)]
 if any(len(n['text'].encode('utf-8'))>160 for e in rows for n in e.packet['notes']):raise ValueError('Overlong V6 frame')
 return rows,[prepare(e.packet) for e in rows]

def manifest(part):
 rows,_=data(part)
 return dict(rows=len(rows),families=sorted({e.family for e in rows}),
             labeled_sha256=hashlib.sha256(b''.join(encoded(e.envelope()) for e in rows)).hexdigest())

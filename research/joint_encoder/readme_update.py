"""Update the existing GitHub README sections and matching white diagrams."""
from pathlib import Path
import subprocess
from xml.etree.ElementTree import Element,SubElement,tostring
from xml.sax.saxutils import escape

def diagrams():
 pages=[]
 for ko in (False,True):
  overview=[
   ('input',28,90,244,80,'원문 메모·로그' if ko else 'Visible memo + logs','시점·등록 후보·근거 ID' if ko else 'Cutoff · registry · source IDs','#eaf3fb','#44789d'),
   ('route',315,90,300,80,'관측 문자 기준 분기' if ko else 'Observed script routing','한글 포함 메모 → 한국어 경로' if ko else 'Hangul note → Korean path','#f5f7fa','#52677a'),
   ('ko',28,240,380,80,'한국어 구간 전문가' if ko else 'Korean span experts','원문·자모 CNN / GRU + 어텐션' if ko else 'Raw / jamo CNN · GRU + attention','#eee8f6','#8064a2'),
   ('en',480,240,290,80,'영어 v5 고정' if ko else 'English · frozen v5','같은 가중치와 0.7 임계값' if ko else 'Same weights and threshold 0.7','#eaf3fb','#44789d'),
   ('policy',250,420,300,88,'공유 근거 조건' if ko else 'Shared evidence policy','관측 일치·원본 조건·0.7' if ko else 'Claims · logs · guards · 0.7','#e8f3ee','#48796a'),
   ('output',200,575,400,70,'첫 점검 또는 보류 + 근거 ID' if ko else 'First check or hold + source IDs','합성 자료의 제한된 연구 과제' if ko else 'Constrained synthetic research task','#f5f7fa','#52677a')]
  oe=[('input','route',[(272,130),(315,130)]),('route','ko',[(465,170),(465,205),(218,205),(218,240)]),
      ('route','en',[(615,130),(710,130),(710,240)]),('ko','policy',[(218,320),(218,370),(370,370),(370,420)]),
      ('en','policy',[(625,320),(625,370),(450,370),(450,420)]),('policy','output',[(400,508),(400,575)])]
  detail=[
   ('text',200,75,400,70,'원문 단어·문자 오프셋' if ko else 'Observed words · raw offsets','추론 입력에 구절 정답 없음' if ko else 'No gold span supplied at inference','#f5f7fa','#52677a'),
   ('raw',28,185,330,80,'원문 UTF-8 CNN' if ko else 'Raw UTF-8 CNN','문자 임베딩 / 커널 3·5 / 풀링' if ko else 'Byte embedding · kernels 3/5 · pooling','#eaf3fb','#44789d'),
   ('jamo',442,185,330,80,'NFD 자모 UTF-8 CNN' if ko else 'NFD jamo UTF-8 CNN','단어 내부 분해 / 원문 오프셋 유지' if ko else 'Decompose inside words · keep offsets','#eee8f6','#8064a2'),
   ('mix',200,310,400,70,'게이트 잔차 + 정규화' if ko else 'Gated residual + LayerNorm','단어 폭 64 / 채널 거리 임베딩 0' if ko else 'Word width 64 · channel distances zero','#e8f3ee','#48796a'),
   ('context',28,445,350,90,'BiGRU + 게이트 어텐션' if ko else 'BiGRU + gated attention','2층 GRU / 4헤드 Pre-LN 보강' if ko else '2 GRU layers · 4-head Pre-LN refinement','#eee8f6','#8064a2'),
   ('value',442,445,330,90,'지역 단어 값 분류기' if ko else 'Local word-value classifier','선택 구간 1~4단어 / 문맥값 제외' if ko else '1–4 span words · no contextual values','#eaf3fb','#44789d'),
   ('span',28,590,350,75,'구간 끝점·길이 점수' if ko else 'Span endpoints + length score','구간·널 선택의 softmax' if ko else 'Softmax over spans + null','#eee8f6','#8064a2'),
   ('claim',442,590,330,75,'현재 주장 확률' if ko else 'Current claim probability','범위 초과 / 범위 안 / 불명' if ko else 'Above / within / unknown','#e8f3ee','#48796a')]
  de=[('text','raw',[(400,145),(400,165),(193,165),(193,185)]),('text','jamo',[(400,145),(400,165),(607,165),(607,185)]),
      ('raw','mix',[(193,265),(193,285),(350,285),(350,310)]),('jamo','mix',[(607,265),(607,285),(450,285),(450,310)]),
      ('mix','context',[(350,380),(350,412),(203,412),(203,445)]),('mix','value',[(450,380),(450,412),(607,412),(607,445)]),
      ('context','span',[(203,535),(203,590)]),('span','claim',[(378,627),(442,627)]),('value','claim',[(607,535),(607,590)])]
  for kind,nodes,edges,height in (('overview',overview,oe,680),('detail',detail,de,700)):
   title=('로그·메모 결합 인코더' if ko else 'Joint log–memo encoder') if kind=='overview' else ('한국어 구간 리더 내부' if ko else 'Inside the Korean span reader')
   svg=[f'<svg xmlns="http://www.w3.org/2000/svg" width="800" height="{height}" viewBox="0 0 800 {height}" role="img" aria-labelledby="title">',f'<title id="title">{escape(title)}</title>',
        '<defs><marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="5" markerHeight="5" orient="auto"><path d="M0 0 10 5 0 10z" fill="#52677a"/></marker></defs>',
        f'<rect width="800" height="{height}" fill="#fff"/>',f'<text x="400" y="38" text-anchor="middle" font-family="Noto Sans CJK KR,Arial,sans-serif" font-size="24" font-weight="600" fill="#203243">{escape(title)}</text>']
   for _,_,points in edges:
    svg.append('<polyline points="'+' '.join(f'{x},{y}' for x,y in points)+'" fill="none" stroke="#52677a" stroke-width="2" marker-end="url(#arrow)"/>')
   for _,x,y,w,h,label,sub,fill,stroke in nodes:
    svg.extend([f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="7" fill="{fill}" stroke="{stroke}" stroke-width="2"/>',
                f'<text x="{x+w/2}" y="{y+30}" text-anchor="middle" font-family="Noto Sans CJK KR,Arial,sans-serif" font-size="20" font-weight="600" fill="#203243">{escape(label)}</text>',
                f'<text x="{x+w/2}" y="{y+56}" text-anchor="middle" font-family="Noto Sans CJK KR,Arial,sans-serif" font-size="15" fill="#52677a">{escape(sub)}</text>'])
   svg.append('</svg>');suffix='ko' if ko else 'en'
   Path(f'docs/assets/witness-korean-{kind}-{suffix}.svg').write_text('\n'.join(svg),encoding='utf-8')
   pages.append((f'{kind}-{suffix}',title,nodes,edges,height))
 mx=Element('mxfile',host='app.diagrams.net')
 for identity,title,nodes,edges,height in pages:
  page=SubElement(mx,'diagram',id=identity,name=identity);graph=SubElement(page,'mxGraphModel',dx='800',dy=str(height),grid='1',gridSize='10',page='1',pageWidth='800',pageHeight=str(height));root=SubElement(graph,'root')
  SubElement(root,'mxCell',id='0');SubElement(root,'mxCell',id='1',parent='0')
  for ident,x,y,w,h,label,sub,fill,stroke in nodes:
   cell=SubElement(root,'mxCell',id=ident,value=label+'<br><small>'+sub+'</small>',style=f'rounded=1;whiteSpace=wrap;html=1;fillColor={fill};strokeColor={stroke};fontColor=#203243;fontSize=18;',vertex='1',parent='1')
   SubElement(cell,'mxGeometry',x=str(x),y=str(y),width=str(w),height=str(h),attrib={'as':'geometry'})
  for i,(source,target,points) in enumerate(edges):
   cell=SubElement(root,'mxCell',id='edge'+str(i),source=source,target=target,edge='1',parent='1',style='edgeStyle=orthogonalEdgeStyle;rounded=0;html=1;endArrow=block;endFill=1;strokeColor=#52677a;')
   geo=SubElement(cell,'mxGeometry',relative='1',attrib={'as':'geometry'});arr=SubElement(geo,'Array',attrib={'as':'points'})
   for x,y in points[1:-1]:SubElement(arr,'mxPoint',x=str(x),y=str(y))
 Path('docs/assets/witness-korean.drawio').write_text(tostring(mx,encoding='unicode'),encoding='utf-8')

def update_readmes(short,parameters,retained,safe,surpassed):
 # Keep the existing default-branch layout; update only the joint-model section.
 compact='\n'.join('|'.join(line.split('|')[:-2]+['']) for line in short.splitlines())
 for ko in (False,True):
  name='README.ko.md' if ko else 'README.md';path=Path(name);text=path.read_text(encoding='utf-8')
  start='## 로그·메모 결합 인코더' if ko else '## Joint log and memo encoder'
  end='## CSV 로그 검토' if ko else '## CSV log review'
  if start not in text or end not in text:
   text=subprocess.check_output(['git','show','origin/main:'+name],text=True,encoding='utf-8')
  caption=('한글 메모는 한국어 전문가, 그 외에는 고정 영어 경로를 사용하고 공유 근거 조건으로 상태를 합성하는 구조' if ko else 'Observed script selects Korean experts or the frozen English path, followed by shared evidence conditions.')
  suffix='ko' if ko else 'en';bench=compact
  if ko:bench=bench.replace('| Model | EN F1 | KO F1 | False releases EN / KO |','| 모델 | 영어 F1 | 한국어 F1 | 오해제 영 / 한 |')
  intro=('**연구용 프리뷰입니다.** 현재 구간을 선택하고 지역 값 표현으로 판독하는 Witness 모델입니다. 영어 경로를 고정하고 한국어 자모·긴 구절 문맥을 읽는 전문가를 추가했습니다.' if ko else
         '**Research preview.** Witness selects the current evidence span and classifies its local words. The English path is frozen; Korean experts add subcharacter composition and longer-clause context.')
  scope=('저장소 루트에서 포함된 연구 가중치로 합성 예제를 판독할 수 있습니다.' if ko else 'Run the bundled research checkpoint from the checkout on the synthetic examples.')
  mechanism=('판단 시점까지 관측되고 수신된 로그·메모를 등록 후보별로 묶습니다. 메모의 현재 주장과 해당 채널 로그의 일치를 지속·해소·불명으로 합성합니다. 기한·고유 채널·최신 원본 선택은 명시적 도메인 조건이며, 순번 누락·충돌 등은 별도 정책으로 보류합니다.' if ko else
             'The cutoff selects available observations for each registered candidate. The current memo claim is composed with its channel log into continuing, cleared or unknown. Freshness, unique channel binding and latest-source selection are explicit domain priors; gaps and conflicts independently veto a release.')
  heading='### 결합 인코더 내부' if ko else '### Inside the joint encoder'
  inside=('한국어 리더는 원문·NFD 자모 CNN의 단어 표현, BiGRU와 게이트 어텐션을 사용합니다. 문맥은 연속 1~4단어 구간을 선택하고 지역 값 분류기는 그 단어만 판독합니다. 원문 오프셋을 유지하며 추론에 구절 정답을 넣지 않습니다. 독립 리더의 상태 판독이 다르면 불명으로 처리합니다.' if ko else
          'The Korean reader combines raw/NFD-jamo word CNNs, a BiGRU and gated self-attention. Context selects contiguous 1–4-word spans; the local value classifier reads those words. Original offsets are retained, with no gold span at inference. Disputed states between independent readers become unknown.')
  status=(f'파라미터 {parameters:,}개입니다. 기존 영어 경로와 0.7 임계값을 고정하고 동일 자료에서 다음과 같이 비교했습니다.' if ko else
          f'The model has {parameters:,} parameters and keeps the English path and 0.7 threshold frozen. Measurements on the same inputs are below.')
  note=('새 합성 문장군 8개, 언어별 1,920건·정답 보류 1,440건입니다. Qwen은 고정 프롬프트의 제로샷 비교이며 나머지 새 모델은 지도학습합니다. 상태 어휘와 합성 동작은 공유합니다. 독립 현장 성능이나 과적합 부재를 입증한 수치는 아닙니다.' if ko else
        'Eight new authored synthetic wording families; 1,920 packets and 1,440 gold holds per language. Qwen is a fixed-prompt zero-shot control; other newly fitted readers are supervised. Vocabulary and synthetic mechanism recur. These results do not establish field transfer or absence of overfitting.')
  block=f'''{start}

{intro}

{scope}

```sh
python -m pip install .
python -m equip_triage.joint --model models/witness-korean.pt --input examples/joint-observations.jsonl
```

{mechanism} [Schema / API](docs/JOINT_ENCODER.md) · [Model card](docs/KOREAN_EXPERT_CARD.md)

![{caption}](docs/assets/witness-korean-overview-{suffix}.svg)

[Editable architecture · English / Korean](docs/assets/witness-korean.drawio)

{heading}

![Korean span reader: raw and jamo word composition, context selection and local value classification.](docs/assets/witness-korean-detail-{suffix}.svg)

{inside} [Implementation](equip_triage/joint/korean.py) · [Editable layer detail](docs/assets/witness-korean.drawio)

{status}

{bench}

{note} [Methods, papers and complete comparisons](research/joint_encoder/KOREAN_STUDY.md) · [Original joint-v1 pilot](research/joint_encoder/REPORT.md)

'''
  a=text.index(start);z=text.index(end,a);text=text[:a]+block+text[z:]
  if ko:
   old='결합 인코더는 등록된 점검 후보 두 개의 상태를 추정하고 각 상태를 뒷받침할 것으로 추정한 로그 행과 메모 줄의 ID를 반환합니다.'
   text=text.replace(old,'결합 인코더는 등록된 점검 후보 두 개의 상태와 첫 점검 또는 보류를 반환하고, 판단에 사용한 로그 행·메모 줄의 ID를 함께 보여 줍니다.')
  else:
   text=text.replace('For two registered checks, the joint encoder estimates which issue continues and predicts which log row and memo line support each state.','For two registered checks, the joint encoder returns candidate states, a first check or hold, and the supporting log-row and memo-line IDs.')
  path.write_text(text,encoding='utf-8')

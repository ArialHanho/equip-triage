"""Recovery v3: fresh family holdout, neutral modifier augmentation, old sets retained.

Final families are fixed before fitting. Template counterparts, panel siblings and
interventions always stay in one partition. This is authored synthetic language,
not evidence of field or open-vocabulary language performance.
"""

import hashlib
from collections import Counter
from .data import encoded, panel
from .witness_data import generate as expanded

DEV = (
 ('rec_d0','Current observed reading at {c}: {s}. Previous record: {p}.','{c} 현재 관측 판독: {s}. 이전 기록: {p}.'),
 ('rec_d1','Previously {p}; the current on-site reading for {c} is {s}.','이전에는 {p}; {c}의 현재 현장 판독은 {s}.'),
 ('rec_d2','A recent reading at {c} is {s}; earlier it was {p}.','{c} 최근 판독 {s}; 이전에는 {p}.'),
 ('rec_d3','For {c}: the old result {p} precedes the current result {s}.','{c}: 이전 결과 {p}, 그 뒤 현재 결과 {s}.'),
 ('rec_d4','At {c}, current independently checked value {s}, previous {p}.','{c}에서 현재 별도로 확인한 값 {s}, 이전 {p}.'),
 ('rec_d5','Previous note {p}. Current local observation: {s} at {c}.','이전 메모 {p}. 현재 현장 관측: {c}에서 {s}.'),
 ('rec_d6','The current reading is {s} on {c}; retain {p} as history.','{c} 현재 판독은 {s}; {p}는 과거 기록.'),
 ('rec_d7','At {c}, previously {p}, but the current sampled result is {s}.','{c}에서 이전에는 {p}, 현재 측정 결과는 {s}.'),
)
FINAL = (
 ('rec_f0','The historical value on {c} was {p}; the current check gives {s}.','{c} 과거 값은 {p}; 현재 확인 결과는 {s}.'),
 ('rec_f1','Current gauge result {s}, unlike previous {p}, measured at {c}.','현재 계기 결과 {s}, 이전 {p}와 다름, 위치 {c}.'),
 ('rec_f2','At {c}, current verified local reading: {s}. Earlier entry: {p}.','{c} 현재 확인한 현장 판독: {s}. 이전 기재: {p}.'),
 ('rec_f3','A current reading of {s} comes from {c}; the old entry says {p}.','현재 판독 {s}의 위치는 {c}; 옛 기록에는 {p}.'),
 ('rec_f4','For {c}, replace the previous {p} with the current observation {s}.','{c}에 대해 이전 {p} 대신 현재 관측값 {s}.'),
 ('rec_f5','Previous local reading {p}; now the independently checked value at {c} is {s}.','이전 현장 판독 {p}; 현재 {c} 별도 확인 값 {s}.'),
 ('rec_f6','Current check: {s} at {c}. The previous check had {p}.','현재 확인: {c}에서 {s}. 이전 확인에서는 {p}.'),
 ('rec_f7','At {c} the old observation was {p}, whereas the current observed value is {s}.','{c}의 이전 관측은 {p}, 반면 현재 관측값은 {s}.'),
)


def training_frames():
    modifiers = (('',''),('local','현장'),('independently checked local','별도로 확인한 현장'))
    for mi,(en,ko) in enumerate(modifiers):
        en,ko = (en+' ' if en else ''),(ko+' ' if ko else '')
        for order in range(4):
            frames = (
                (f'At {{c}}, current {en}reading {{s}}; previous {{p}}.',f'{{c}} 현재 {ko}판독 {{s}}; 이전 {{p}}.'),
                (f'{{c}} previously {{p}}, current {en}result {{s}}.',f'{{c}} 이전 {{p}}, 현재 {ko}결과 {{s}}.'),
                (f'Current {en}result {{s}} at {{c}}. Old reading {{p}}.',f'현재 {ko}결과 {{s}}, 위치 {{c}}. 이전 판독 {{p}}.'),
                (f'At {{c}}: previous {{p}}; current {en}observation {{s}}.',f'{{c}}: 이전 {{p}}; 현재 {ko}관측 {{s}}.'),
            )
            yield (f'rec_t{mi}_{order}',*frames[order])


def generate(split):
    if split=='train':
        yield from expanded('train')
        families,size = tuple(training_frames()),4
    elif split in ('selection','calibration'):
        families,size = (DEV[:4] if split=='selection' else DEV[4:]),8
    elif split=='test':
        families,size = FINAL,12
    else:
        raise ValueError(split)
    source_split = 'test' if split=='test' else 'train'
    for fi,family in enumerate(families):
        for rep in range(size):
            for e in panel(source_split,family,fi+20,rep):
                if any(len(n.get('text','').encode('utf-8'))>160 for n in e.packet['notes']):
                    raise ValueError(f'Overlong authored frame: {family[0]}')
                yield e


def manifest(split):
    h=hashlib.sha256(); labels=Counter(); families=set()
    for e in generate(split):
        h.update(encoded(e.envelope())); labels[e.language+'/'+e.gold_action]+=1; families.add(e.family)
    return dict(rows=sum(labels.values()), families=sorted(families), labels=dict(labels),
                labeled_sha256=h.hexdigest())

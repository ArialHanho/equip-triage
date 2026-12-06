"""Follow-up v2 wording shift, fixed before the scoped model is trained.

Original records and the first follow-up result are preserved. Additional train
frames contain previous/current claims in one clause, before or after the channel.
New final frames use fresh panel identities and are reserved for one final score.
"""

from collections import Counter
import hashlib

from .data import encoded, generate as original, panel

TRAIN = (
    ('scope_t0', '{c} was {p}, but now {s}.', '{c}는 전에는 {p}, 현재는 {s}.'),
    ('scope_t1', 'Previously {p}, now {s} at {c}.', '전에는 {p}, 현재 {c} 값은 {s}.'),
    ('scope_t2', 'Now {s} at {c}; earlier {p}.', '현재 {s}, 위치는 {c}; 이전에는 {p}.'),
    ('scope_t3', '{p} was the old value. {c} currently reads {s}.', '이전 값은 {p}. {c} 현재 값은 {s}.'),
    ('scope_t4', 'At {c}, {s} now, instead of the previous {p}.', '{c}에서 현재 {s}, 이전 값 {p}와 다름.'),
    ('scope_t5', '{c}: previous {p}, current {s}.', '{c}: 이전 {p}, 현재 {s}.'),
    ('scope_t6', 'Current {s}, previous {p}, reading location {c}.', '현재 {s}, 이전 {p}, 측정 위치는 {c}.'),
    ('scope_t7', '{c} current {s}, with {p} in the earlier record.', '{c} 현재 {s}, 앞선 기록에는 {p}.'),
    ('scope_t8', 'At {c}, old {p}; current value {s}.', '{c}에서 이전 {p}; 현재 값 {s}.'),
    ('scope_t9', '{c} previously showed {p}. Current result: {s}.', '{c}의 이전 표시는 {p}. 현재 결과: {s}.'),
)
VAL = (
    ('scope_v0', '{c} is currently {s}, although previously {p}.', '{c}는 현재 {s}, 다만 이전에는 {p}.'),
    ('scope_v1', 'Previous value {p}; {s} is the current reading at {c}.', '이전 값 {p}; 현재 {c}에서 {s} 판독.'),
    ('scope_v2', 'The current result at {c} is {s}, the old one was {p}.', '{c}의 현재 결과 {s}, 옛 값은 {p}.'),
    ('scope_v3', 'At {c}, previous {p} has become current {s}.', '{c}에서 이전 {p}, 현재 바뀐 값 {s}.'),
)
TEST = (
    ('scope_f0', 'Review of {c}: previous result {p}; now the reading is {s}.', '{c} 검토: 이전 결과 {p}; 현재 판독 {s}.'),
    ('scope_f1', 'For {c}, the old entry {p} is replaced by current {s}.', '{c}에 대해 이전 기재 {p}, 현재 대체 값은 {s}.'),
    ('scope_f2', 'Current observation is {s} at {c}. Historical value: {p}.', '현재 관측은 {s}, 대상 {c}. 과거 값: {p}.'),
    ('scope_f3', 'Old entry {p}. The current observation on {c} is {s}.', '과거 기재 {p}. {c}의 현재 관측값은 {s}.'),
    ('scope_f4', 'At {c} the previous result was {p}, whereas now it is {s}.', '{c}의 이전 결과는 {p}, 반면 현재는 {s}.'),
    ('scope_f5', 'Current result {s}, compared with previous {p}, for {c}.', '현재 결과 {s}, 비교할 이전 값 {p}, 대상은 {c}.'),
)


def generate(split):
    if split in ('train','val'):
        yield from original(split)
    frames, size = {'train':(TRAIN,12), 'val':(VAL,8), 'test':(TEST,12)}[split]
    for fi, family in enumerate(frames):
        for rep in range(size):
            for example in panel(split, family, fi+8, rep):
                if any(len(n.get('text','').encode('utf-8')) > 160 for n in example.packet['notes']):
                    raise ValueError('Authored frame exceeds the complete-row contract')
                yield example


def manifest(split):
    digest, labels, families = hashlib.sha256(), Counter(), set()
    for example in generate(split):
        digest.update(encoded(example.envelope()))
        labels[example.language+'/'+example.gold_action] += 1
        families.add(example.family)
    return dict(version='witness-wording-v2', rows=sum(labels.values()),
                families=sorted(families), labels=dict(labels), labeled_sha256=digest.hexdigest())

"""Character-gram claim classifier with the same authored claim-label supervision."""

import re
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from .baselines import current_note, reading


class CharClaims:
    def __init__(self):
        self.vector = TfidfVectorizer(analyzer='char', ngram_range=(2,5), min_df=2,
                                      sublinear_tf=True)
        self.classifier = LogisticRegression(C=4, max_iter=400, random_state=17)

    def fit(self, snapshots, cases):
        text, labels = [], []
        for s,e in zip(snapshots,cases):
            source = {rid:u for u in s.units for rid in u.ids}
            for j,rid in enumerate(e.memos):
                if rid is not None and rid in source:
                    text.append(source[rid].text)
                    labels.append(e.memo_claims[j])
        self.classifier.fit(self.vector.fit_transform(text), labels)
        return self

    def outputs(self, snapshots):
        notes = [[current_note(s,j) for j in range(2)] for s in snapshots]
        text = [n.text if n else '' for row in notes for n in row]
        probs = self.classifier.predict_proba(self.vector.transform(text)).reshape(-1,2,3)
        result = []
        for s,nn,pp in zip(snapshots,notes,probs):
            states, refs = [], []
            for n,prob in zip(nn,pp):
                entities = re.findall(r'\b[AB]\b',n.text) if n else []
                lane = entities[0].lower() if len(entities)==1 else None
                j = len(states)
                obs = reading(s,j,lane) if lane else None
                state = np.array([0.,0.,1.])
                if n is not None and obs is not None:
                    k = ('above','within').index(obs.band)
                    state[k],state[2] = prob[k],1-prob[k]
                states.append(state)
                refs.append((obs.ids if obs else (),n.ids if n else ()))
            result.append(dict(state=np.asarray(states),direct=None,refs=refs))
        return result

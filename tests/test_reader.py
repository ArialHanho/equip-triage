"""Reader contracts: finite consistency gradients, batching and checkpoint API."""

from pathlib import Path
import tempfile
import unittest

import torch

from equip_triage.joint import batch,load_model,predict,prepare
from equip_triage.joint.reader import READER_VERSION,ReaderEvidence,SpanReader,entity
from research.joint_encoder.data import generate
from research.joint_encoder.recovery_study import claim_loss,consistency


class ReaderContract(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_schema_entity_ignores_articles_and_rejects_ambiguity(self):
        self.assertEqual(entity('A current reading of normal comes from port B.')[0],1)
        self.assertEqual(entity('A 채널의 현재 결과')[0],0)
        self.assertEqual(entity('port A and channel B')[0],2)
        self.assertEqual(entity('No channel is stated.')[0],2)

    def test_padded_span_consistency_has_finite_gradients(self):
        rows=[dict(text='Port A is normal.',label=1,start=10,end=16),
              dict(text='Earlier high; port B is now within limits.',label=1,start=27,end=40)]
        m=SpanReader(width=32).train();text=[r['text'] for r in rows]
        a,b=m(text),m(text)
        loss=.5*(claim_loss(a,rows)+claim_loss(b,rows))+.25*consistency(a,b)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None))

    def test_padding_does_not_change_claims(self):
        for context in ('attention','gru'):
            m=SpanReader(width=32,context=context).eval()
            with torch.inference_mode():
                a=m(['port A now normal.'])['probability'][0]
                b=m(['port A now normal.','Earlier high; channel B now within limits.'])['probability'][0]
            torch.testing.assert_close(a,b,atol=2e-6,rtol=2e-6)

    def test_checkpoint_roundtrip_and_absent_evidence(self):
        from dataclasses import replace
        packet=next(generate('pilot_train')).packet
        m=ReaderEvidence(SpanReader(width=32)).eval()
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'reader.pt'
            torch.save(dict(format=READER_VERSION,reader_spec=dict(kind='span',width=32,dropout=.1),
                            model=m.state_dict(),threshold=.9),p)
            loaded,t=load_model(p)
            self.assertEqual(predict(m,packet,t),predict(loaded,packet,t))
        empty=replace(prepare(packet),units=())
        with torch.inference_mode():out=m(batch([empty]))
        self.assertTrue(out['state'].softmax(-1)[...,2].gt(.999).all())

    def test_consensus_disagreement_becomes_unknown(self):
        from equip_triage.joint.ensemble import ConsensusEnsemble
        class Fixed(torch.nn.Module):
            def __init__(self,probabilities):
                super().__init__()
                self.base=ReaderEvidence(SpanReader(width=32))
                self.register_buffer('probabilities',torch.tensor(probabilities))
            def forward(self,b):
                out=self.base(b)
                out['state']=self.probabilities.log()[None].expand(len(b.row_ids),-1,-1)
                return out
        models=[Fixed([[.9,.05,.05],[.05,.9,.05]]),
                Fixed([[.05,.9,.05],[.05,.9,.05]])]
        s=prepare(next(generate('pilot_train')).packet)
        with torch.inference_mode():out=ConsensusEnsemble(models).eval()(batch([s]))
        self.assertEqual(out['consensus'].tolist(),[[False,True]])
        self.assertEqual(out['state'].argmax(-1).tolist(),[[2,1]])
        self.assertEqual(out['direct'].argmax(-1).tolist(),[2])

    def test_consensus_checkpoint_roundtrip(self):
        from equip_triage.joint.ensemble import CONSENSUS_VERSION,ConsensusEnsemble
        models=[ReaderEvidence(SpanReader(width=32)) for _ in range(2)]
        m=ConsensusEnsemble(models).eval();packet=next(generate('pilot_train')).packet
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'consensus.pt'
            torch.save(dict(format=CONSENSUS_VERSION,threshold=.6,
                            members=[dict(format=READER_VERSION,reader_spec=dict(kind='span',width=32,dropout=.1),
                                          model=member.state_dict()) for member in models]),p)
            loaded,t=load_model(p)
            self.assertEqual(predict(m,packet,t),predict(loaded,packet,t))
        self.assertIn('readers_agree',predict(m,packet,t)['candidates'][0])


if __name__=='__main__':unittest.main()

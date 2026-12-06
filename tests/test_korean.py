"""Script retention, Unicode offsets, refined-context batching and serialization."""
from pathlib import Path
import tempfile
import unicodedata
import unittest
import torch
from equip_triage.joint import batch,load_model,prepare,predict
from equip_triage.joint.reader import READER_VERSION,ReaderEvidence,SpanReader,make_reader
from equip_triage.joint.korean import SCRIPT_VERSION,ScriptExpert,NFDWords,has_hangul
from research.joint_encoder.data import generate

class KoreanContract(unittest.TestCase):
 @classmethod
 def setUpClass(cls):torch.set_num_threads(2)

 def test_nfd_composition_keeps_raw_offsets(self):
  word='정상';m=NFDWords(32).eval()
  with torch.inference_mode():
   a,_,off=m([word]);b,_,_=m([unicodedata.normalize('NFD',word)])
  torch.testing.assert_close(a,b)
  self.assertEqual(off[0][1],(0,len(word)))
  self.assertTrue(has_hangul(word));self.assertTrue(has_hangul(unicodedata.normalize('NFD',word)))
  self.assertFalse(has_hangul('normal at port A'))

 def test_refined_gru_is_padding_invariant(self):
  m=make_reader(dict(kind='korean_hybrid_jamo',width=32,dropout=.1)).eval()
  with torch.inference_mode():
   a=m(['현재 A 포트는 정상.'])['probability'][0]
   b=m(['현재 A 포트는 정상.','이전에는 높음. 현재 B 채널을 다시 관측한 결과는 범위 안.'])['probability'][0]
  torch.testing.assert_close(a,b,atol=2e-6,rtol=2e-6)

 def test_english_path_and_checkpoint_remain_exact(self):
  spec=dict(kind='korean_hybrid_jamo',width=32,dropout=.1)
  en=ReaderEvidence(SpanReader(width=32)).eval();ko=ReaderEvidence(make_reader(spec)).eval()
  model=ScriptExpert(en,ko).eval();packet=next(generate('pilot_train')).packet
  snapshot=prepare(packet)
  self.assertFalse(any(has_hangul(u.text) for u in snapshot.units if u.modality=='memo'))
  with torch.inference_mode():
   a=en(batch([snapshot]));b=model(batch([snapshot]))
  for key in ('state','direct','memo','log','claim'):
   self.assertTrue(torch.equal(a[key],b[key]),key)
  obj=dict(format=SCRIPT_VERSION,threshold=.7,
           english=dict(format=READER_VERSION,reader_spec=dict(kind='span',width=32,dropout=.1),model=en.state_dict()),
           korean=dict(format=READER_VERSION,reader_spec=spec,model=ko.state_dict()))
  with tempfile.TemporaryDirectory() as tmp:
   path=Path(tmp)/'expert.pt';torch.save(obj,path);loaded,t=load_model(path)
   self.assertEqual(predict(model,packet,t),predict(loaded,packet,t))

 def test_log_pool_keeps_uncertainty_distinct_from_hard_veto(self):
  from equip_triage.joint.ensemble import LogOpinionPool
  class Fixed(torch.nn.Module):
   def __init__(self,prob):
    super().__init__();self.base=ReaderEvidence(SpanReader(width=32));self.register_buffer('p',torch.tensor(prob))
   def forward(self,b):
    out=self.base(b);out['state']=self.p.log()[None].expand(len(b.row_ids),-1,-1);return out
  m=LogOpinionPool([Fixed([[.999,.000001,.000999],[.000001,.999,.000999]]),
                    Fixed([[.1,.000001,.899999],[.000001,.999,.000999]])]).eval()
  s=prepare(next(generate('pilot_train')).packet)
  with torch.inference_mode():out=m(batch([s]))
  self.assertFalse(bool(out['consensus'][0,0]))
  self.assertGreater(float(out['state'].exp()[0,0,0]),.9)
  self.assertTrue(torch.isfinite(out['state']).all())

 def test_script_log_pool_checkpoint_on_both_scripts(self):
  from equip_triage.joint.ensemble import LOGPOOL_VERSION,LogOpinionPool
  spec=dict(kind='korean_hybrid_jamo',width=32,dropout=.1)
  en=ReaderEvidence(SpanReader(width=32));members=[ReaderEvidence(make_reader(spec)) for _ in range(2)]
  model=ScriptExpert(en,LogOpinionPool(members)).eval()
  obj=dict(format=SCRIPT_VERSION,threshold=.7,english=dict(format=READER_VERSION,reader_spec=dict(kind='span',width=32,dropout=.1),model=en.state_dict()),
           korean=dict(format=LOGPOOL_VERSION,members=[dict(format=READER_VERSION,reader_spec=spec,model=m.state_dict()) for m in members]))
  stream=iter(generate('pilot_train'));packets=[next(stream).packet,next(stream).packet]
  with tempfile.TemporaryDirectory() as tmp:
   path=Path(tmp)/'log.pt';torch.save(obj,path);loaded,t=load_model(path)
   for packet in packets:self.assertEqual(predict(model,packet,t),predict(loaded,packet,t))

if __name__=='__main__':unittest.main()

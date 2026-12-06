"""Small contract checks for the new research encoder, not performance tests."""

from dataclasses import replace
from pathlib import Path
import tempfile
import unittest

import torch

from equip_triage.joint import JointEncoder, batch, load_model, prepare, predict
from equip_triage.joint.sources import VERSION
from research.joint_encoder.data import generate


class WitnessContract(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.snapshot = prepare(next(generate('pilot_train')).packet)

    def test_batch_padding_and_absent_evidence(self):
        s = self.snapshot
        empty = replace(s, units=())
        long = replace(s, units=tuple(replace(u, text='a long unrelated word '*6)
                                      if u.modality=='memo' else u for u in s.units))
        for mode in ('witness','witness_anchor','witness_words','witness_scoped','witness_grounded'):
            with self.subTest(mode=mode), torch.inference_mode():
                model = JointEncoder(mode, width=32).eval()
                single = model(batch([s]))
                mixed = model(batch([s, empty, long]))
                torch.testing.assert_close(single['state'][0], mixed['state'][0], atol=3e-6, rtol=3e-6)
                prob = mixed['state'].softmax(-1)
                self.assertTrue(torch.isfinite(prob).all())
                torch.testing.assert_close(prob.sum(-1), torch.ones_like(prob[..., 0]))
                self.assertTrue(prob[1, :, 2].gt(.999).all())
                self.assertEqual(mixed['memo'][1].argmax(-1).tolist(), [len(s.units)]*2)

    def test_scoped_entities_keep_case_and_read_across_clauses(self):
        from equip_triage.joint.witness import ScopedMemoRoles
        model = ScopedMemoRoles(32).eval()
        with torch.inference_mode():
            channel, claim = model(['At a station, port A previously high; now normal.',
                                    'No channel is stated.', 'port A and port B'])
        self.assertEqual(channel.argmax(-1).tolist(), [0,2,2])
        self.assertTrue(torch.isfinite(claim).all())

    def test_existing_joint_layout_loads(self):
        model = JointEncoder('joint')
        self.assertFalse(any(k.startswith('witness.') for k in model.state_dict()))
        self.roundtrip(model, 'joint', 32)

    def test_word_checkpoint_and_semantic_api(self):
        self.roundtrip(JointEncoder('witness_words'), 'witness_words', 32)

    def test_grounded_checkpoint(self):
        self.roundtrip(JointEncoder('witness_grounded'), 'witness_grounded', 32)

    def test_authored_annotation_is_outside_model_input(self):
        from research.joint_encoder.data import STATUS, panel
        from research.joint_encoder.witness_data import TRAIN
        example = next(panel('train', TRAIN[5], 8, 0))
        notes = {n['id']:n for n in example.packet['notes']}
        for j,rid in enumerate(example.memos):
            start,end = example.memo_spans[j]
            phrase = notes[rid]['text'][start:end]
            self.assertIn(phrase, [term for pair in STATUS[example.memo_claims[j]] for term in pair])
        self.assertNotIn('memo_claims',example.packet)
        self.assertNotIn('memo_spans',batch([prepare(example.packet)]).__dataclass_fields__)

    def test_ensemble_checkpoint(self):
        from equip_triage.joint.ensemble import ENSEMBLE_VERSION, ProbabilityEnsemble
        models = [JointEncoder('witness_words') for _ in range(2)]
        model = ProbabilityEnsemble(models).eval()
        packet = next(generate('pilot_train')).packet
        before = predict(model, packet, .6)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'ensemble.pt'
            torch.save(dict(format=ENSEMBLE_VERSION, threshold=.6,
                            members=[dict(config=dict(mode='witness_words',width=32,backbone='bytes'),
                                          model=m.state_dict()) for m in models]), path)
            loaded, threshold = load_model(path)
            self.assertEqual(before, predict(loaded, packet, threshold))

    def roundtrip(self, model, mode, width):
        packet = next(generate('pilot_train')).packet
        model.eval()
        before = predict(model, packet, .5)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'model.pt'
            torch.save(dict(format=VERSION, config=dict(mode=mode,width=width,backbone='bytes'),
                            model=model.state_dict(), threshold=.5, public_revision=None), path)
            loaded, threshold = load_model(path)
            after = predict(loaded, packet, threshold)
        self.assertEqual(before, after)
        if mode=='witness_words':
            semantic = after['candidates'][0]['witness']
            self.assertEqual(set(semantic['referenced_channel']), {'a','b','unknown'})
            self.assertAlmostEqual(sum(semantic['memo_claim'].values()), 1, places=6)


if __name__ == '__main__':
    unittest.main()

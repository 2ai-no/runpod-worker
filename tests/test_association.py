"""Synthetic CPU checks for conservative object-to-box association."""
import json
import contextlib
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from PIL import Image

from contract import build_output, parse_proposals
from engine import GenerationResult, ModelEngine


def proposals(*objects):
    return parse_proposals(json.dumps({'objects': list(objects)}))


def box(query, x=.1):
    return {'query': query, 'bbox': [x, .1, .2, .2], 'score': .8}


class AssociationTests(unittest.TestCase):
    def detector_engine(self, detections, *, tiles):
        engine = ModelEngine.__new__(ModelEngine)
        engine.settings = {'tiles': tiles, 'box_threshold': .35}
        engine.torch = SimpleNamespace(inference_mode=contextlib.nullcontext)
        inputs = {'input_ids': object()}
        class Inputs(dict):
            def to(self, device):
                return self
            @property
            def input_ids(self):
                return self['input_ids']
        class Processor:
            def __call__(self, **kwargs):
                return Inputs(inputs)
            def post_process_grounded_object_detection(self, raw, input_ids, threshold, **kwargs):
                return [detections]
        engine.detector_processor = Processor()
        engine.detector = Mock(return_value={})
        engine.device = 'cpu'
        return engine

    def test_capped_detections_do_not_claim_uniqueness(self):
        # The second cup is the 81st unique detection after score ordering.
        boxes = [[(i % 10) * 45, (i // 10) * 45, (i % 10) * 45 + 20, (i // 10) * 45 + 20] for i in range(81)]
        raw = {'boxes': [SimpleNamespace(tolist=lambda b=b: b) for b in boxes],
               'scores': [SimpleNamespace(item=lambda i=i: 1 - i / 1000) for i in range(81)],
               'text_labels': ['cup'] + ['plate'] * 79 + ['cup']}
        engine = self.detector_engine(raw, tiles=False)
        notices, usage = [], {'detector_calls': 0}
        with Image.new('RGB', (500, 500)) as image, patch('engine.time.monotonic', return_value=0):
            detections, complete = engine.detect(image, ['cup', 'plate'], 100, usage, notices)
        self.assertEqual(len(detections), 80)
        self.assertEqual(sum(d['query'] == 'cup' for d in detections), 1)
        self.assertFalse(complete)
        self.assertTrue(any('80 rammer' in notice for notice in notices))
        result = engine.associate(proposals({'label': 'Kopp', 'grounding_label': 'cup'}), detections,
                                  detection_complete=complete)
        self.assertIsNone(result[0]['bbox'])
        self.assertIn('kobling', result[0]['uncertainty'])

    def test_interrupted_tiles_do_not_claim_uniqueness(self):
        raw = {'boxes': [SimpleNamespace(tolist=lambda: [10, 10, 40, 40])],
               'scores': [SimpleNamespace(item=lambda: .8)], 'text_labels': ['cup']}
        engine = self.detector_engine(raw, tiles=True)
        notices, usage = [], {'detector_calls': 0}
        with Image.new('RGB', (500, 500)) as image, patch('engine.time.monotonic', side_effect=[0, 94]):
            detections, complete = engine.detect(image, ['cup'], 100, usage, notices)
        self.assertEqual(len(detections), 1)
        self.assertEqual(usage['detector_calls'], 1)
        self.assertFalse(complete)
        self.assertTrue(any('Tidsgrensen' in notice for notice in notices))
        result = engine.associate(proposals({'label': 'Kopp', 'grounding_label': 'cup'}), detections,
                                  detection_complete=complete)
        self.assertIsNone(result[0]['bbox'])
        self.assertIn('kobling', result[0]['uncertainty'])

    def test_two_names_and_same_name_with_distinct_text_remain_separate(self):
        for labels in [('Rød kopp', 'Blå kopp'), ('Kopp', 'Kopp')]:
            original = proposals(*[{'label': label, 'grounding_label': 'cup',
                                    'visible_text': text, 'brand': text,
                                    'description': text} for label, text in zip(labels, ('A', 'B'))])
            for detections in ([box('cup')], [box('cup'), box('cup', .6)]):
                result = ModelEngine.associate(original, detections)
                self.assertEqual([(o['label'], o['visible_text'], o['brand'], o['description']) for o in result],
                                 [(labels[0], 'A', 'A', 'A'), (labels[1], 'B', 'B', 'B')])
                self.assertTrue(all(o['bbox'] is None and o['confidence'] is None and 'kobling' in o['uncertainty'] for o in result))

    def test_group_multiple_boxes_and_no_match_keep_observation_and_count(self):
        original = proposals({'label': 'Kopper', 'grounding_label': 'cup', 'quantity': 3})
        for detections in ([], [box('cup')], [box('cup'), box('cup', .6)]):
            result = ModelEngine.associate(original, detections)
            self.assertEqual(len(result), 1)
            self.assertEqual(result[0]['quantity'], 3)
            self.assertIsNone(result[0]['bbox'])

    def test_exact_queries_do_not_cross_associate(self):
        original = proposals({'label': 'Kopp', 'grounding_label': 'cup'},
                             {'label': 'Tekopp', 'grounding_label': 'tea cup'})
        result = ModelEngine.associate(original, [box('tea cup', .6), box('cup')])
        self.assertEqual([(o['label'], o['bbox'][0]) for o in result], [('Kopp', .1), ('Tekopp', .6)])

    def test_limit_warning_is_not_hidden_by_association(self):
        # Exercise the downstream boundary directly, beyond the overview's 40-line limit.
        original = [dict(proposals({'label': str(i), 'grounding_label': 'cup'})[0]) for i in range(81)]
        associated = ModelEngine.associate(original, [box('cup')])
        self.assertEqual(len(associated), 81)
        output = build_output('photo-1', associated, [], {}, 'test')
        self.assertEqual(len(output['objects']), 80)
        self.assertTrue(any('80 forslag' in warning for warning in output['warnings']))

    def test_changed_crop_updates_only_target_and_clears_old_score(self):
        original = proposals({'label': 'Kopp', 'grounding_label': 'cup', 'visible_text': 'A'},
                             {'label': 'Skål', 'grounding_label': 'bowl', 'visible_text': 'B'})
        objects = ModelEngine.associate(original, [box('cup'), box('bowl', .6)])
        engine = ModelEngine.__new__(ModelEngine)
        engine.settings = {'verify_crops': 1}
        engine.describe = Mock(return_value=GenerationResult('{"present":true,"label":"Glass","visible_text":"C"}', 'eos'))
        with Image.new('RGB', (100, 100)) as image, patch('engine.time.monotonic', return_value=10):
            result = engine.verify_crops(image, objects, 100, {'crops_verified': 0}, [])
        self.assertEqual((result[0]['label'], result[0]['visible_text'], result[0]['confidence']), ('Glass', 'C', None))
        self.assertEqual((result[1]['label'], result[1]['visible_text'], result[1]['confidence']), ('Skål', 'B', .8))


if __name__ == '__main__':
    unittest.main()

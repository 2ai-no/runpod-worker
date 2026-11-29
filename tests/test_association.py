"""Synthetic CPU checks for conservative object-to-box association."""
import json
import unittest
from unittest.mock import Mock, patch

from PIL import Image

from contract import build_output, parse_proposals
from engine import GenerationResult, ModelEngine


def proposals(*objects):
    return parse_proposals(json.dumps({'objects': list(objects)}))


def box(query, x=.1):
    return {'query': query, 'bbox': [x, .1, .2, .2], 'score': .8}


class AssociationTests(unittest.TestCase):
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

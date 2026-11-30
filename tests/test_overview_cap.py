"""Synthetic bounded-overview regressions; no private responses, model or GPU."""
import contextlib
import io
import json
import unittest
from unittest.mock import Mock, patch

from PIL import Image

import contract
import engine


DONE = '{"done":true}'
PRIVATE = 'SYNTHETIC_PRIVATE_TAIL_123456'


def records(count):
    return [json.dumps({'label': f'Observasjon {i}', 'grounding_label': 'cup'})
            for i in range(count)]


def metadata(log):
    line = next(line for line in log.splitlines() if line.startswith('model_overview_parse '))
    return dict(field.split('=', 1) for field in line.split(' ', 1)[1].split())


class OverviewCapParserTests(unittest.TestCase):
    def test_39_40_41_with_and_without_done_and_known_interruption(self):
        for count in (39, 40, 41):
            for done in (False, True):
                for interrupted in (False, True):
                    with self.subTest(count=count, done=done, interrupted=interrupted):
                        text = '\n'.join(records(count) + ([DONE] if done else []))
                        diagnostics = contract.ProposalParseDiagnostics()
                        if not done and not interrupted:
                            with self.assertRaisesRegex(contract.ContractError, '^incomplete_model_records$'):
                                contract.parse_proposal_records(text, diagnostics=diagnostics)
                        else:
                            result, complete = contract.parse_proposal_records(
                                text, interrupted=interrupted, diagnostics=diagnostics)
                            self.assertEqual([p['label'] for p in result],
                                             [f'Observasjon {i}' for i in range(min(count, 40))])
                            self.assertEqual(complete, done and count <= 40)
                        self.assertEqual(diagnostics.validated_objects, count)
                        self.assertEqual(diagnostics.decoded_json_records, count + int(done))
                        self.assertEqual(diagnostics.omitted_objects, max(0, count - 40))

    def test_invalid_records_before_at_and_after_cap_are_not_hidden(self):
        invalid = ['not json', '{}', '[]', 'null', '{"label":}',
                   '{"label":"x","quantity":NaN}', '{"done":1}',
                   '{"done":true,"label":"x"}']
        for valid_prefix in (0, 38, 39, 40, 41, 80):
            for bad in invalid:
                for interrupted in (False, True):
                    with self.subTest(prefix=valid_prefix, bad=bad, interrupted=interrupted):
                        text = '\n'.join(records(valid_prefix) + [bad, DONE])
                        with self.assertRaisesRegex(contract.ContractError, '^invalid_model_record$'):
                            contract.parse_proposal_records(text, interrupted=interrupted)

    def test_known_interruption_retains_prefix_only_for_unfinished_final_line(self):
        for count in (39, 40, 41):
            text = '\n'.join(records(count)) + '\n{"label":"' + PRIVATE
            with self.subTest(count=count):
                diagnostics = contract.ProposalParseDiagnostics()
                result, complete = contract.parse_proposal_records(
                    text, interrupted=True, diagnostics=diagnostics)
                self.assertEqual((len(result), complete), (min(40, count), False))
                self.assertEqual((diagnostics.decoded_json_records, diagnostics.validated_objects),
                                 (count, count))
                self.assertEqual(diagnostics.omitted_objects, max(0, count - 40))
                self.assertNotIn(PRIVATE, json.dumps(result) + repr(diagnostics))
                with self.assertRaisesRegex(contract.ContractError, '^invalid_model_record$'):
                    contract.parse_proposal_records(text)
                for malformed in (text + '\n', text + '\n' + DONE):
                    with self.assertRaisesRegex(contract.ContractError, '^invalid_model_record$'):
                        contract.parse_proposal_records(malformed, interrupted=True)

    def test_done_does_not_hide_duplicates_or_later_records_after_cap(self):
        for count in (0, 39, 40, 41, 89):
            for tail in (DONE, records(1)[0], '{"label":', 'malformed'):
                for interrupted in (False, True):
                    with self.subTest(count=count, tail=tail, interrupted=interrupted):
                        text = '\n'.join(records(count) + [DONE, tail])
                        with self.assertRaisesRegex(contract.ContractError, '^model_records_after_done$'):
                            contract.parse_proposal_records(text, interrupted=interrupted)

    def test_large_valid_response_is_bounded_and_entire_tail_is_checked(self):
        lines = records(1000)
        text = '\n'.join(lines + [DONE])
        self.assertLess(len(text.encode()), contract.MAX_JSON_BYTES)
        diagnostics = contract.ProposalParseDiagnostics()
        result, complete = contract.parse_proposal_records(text, diagnostics=diagnostics)
        self.assertEqual((len(result), complete), (40, False))
        self.assertEqual(diagnostics.log_fields(), {
            'response_bytes': len(text.encode()), 'line_count': 1001, 'line_index': 1001,
            'decoded_json_records': 1001, 'validated_objects': 1000, 'omitted_objects': 960})
        with self.assertRaisesRegex(contract.ContractError, '^invalid_model_record$'):
            contract.parse_proposal_records('\n'.join(lines + ['{}', DONE]), interrupted=True)
        with self.assertRaisesRegex(contract.ContractError, '^invalid_model_json_size$'):
            contract.parse_proposal_records(text + 'x' * contract.MAX_JSON_BYTES, interrupted=True)

    def test_blank_lines_do_not_consume_object_cap(self):
        text = '\n'.join(records(40) + [''] * 25000 + [DONE])
        diagnostics = contract.ProposalParseDiagnostics()
        result, complete = contract.parse_proposal_records(text, diagnostics=diagnostics)
        self.assertEqual((len(result), complete), (40, True))
        self.assertEqual((diagnostics.line_count, diagnostics.line_index), (25041, 25041))
        self.assertEqual((diagnostics.validated_objects, diagnostics.omitted_objects), (40, 0))

    def test_reused_diagnostics_clear_omitted_count(self):
        diagnostics = contract.ProposalParseDiagnostics()
        contract.parse_proposal_records('\n'.join(records(89)), interrupted=True, diagnostics=diagnostics)
        self.assertEqual(diagnostics.omitted_objects, 49)
        contract.parse_proposal_records(DONE, diagnostics=diagnostics)
        self.assertEqual((diagnostics.validated_objects, diagnostics.omitted_objects), (0, 0))


class OverviewCapEngineTests(unittest.TestCase):
    def make_engine(self, text, reason, *, grounding=False):
        model = engine.ModelEngine.__new__(engine.ModelEngine)
        model.settings = {'max_new_tokens': 3072, 'verify_crops': 2}
        model.detector = object() if grounding else None

        def generate(image, prompt, *, tokens, seconds, usage, stage):
            usage['input_tokens'] += 2902
            usage['output_tokens'] += 2395
            usage['vlm_calls'] += 1
            usage['overview_time_limits'] = int(reason == 'time_limit')
            usage['overview_token_limits'] = int(reason == 'token_limit')
            return engine.GenerationResult(text, reason)

        model.describe = Mock(side_effect=generate)

        def detect(image, queries, deadline, usage, notices):
            usage['detector_calls'] += 1
            return [], True

        model.detect = Mock(side_effect=detect)
        model.verify_crops = Mock(wraps=model.verify_crops)
        return model

    def test_partial_v1_output_keeps_finish_reason_and_separate_object_limit(self):
        for reason in ('eos', 'stopped', 'time_limit', 'token_limit'):
            with self.subTest(reason=reason):
                text = '\n'.join(records(89) + ([DONE] if reason in ('eos', 'stopped') else []))
                model = self.make_engine(text, reason, grounding=True)
                log = io.StringIO()
                with Image.new('RGB', (8, 8)) as image, contextlib.redirect_stdout(log), \
                        patch('engine.time.monotonic', return_value=100):
                    output = model.run(image, 'synthetic-image', 137, Mock())
                self.assertEqual(set(output), {'schema_version', 'image_id', 'objects', 'warnings', 'model', 'usage'})
                self.assertEqual(output['schema_version'], 'sakora-vision-v1')
                self.assertEqual(output['image_id'], 'synthetic-image')
                self.assertEqual([o['label'] for o in output['objects']],
                                 [f'Observasjon {i}' for i in range(40)])
                self.assertTrue(all(o['bbox'] is None and o['confidence'] is None for o in output['objects']))
                usage = output['usage']
                self.assertEqual((usage['overview_complete'], usage['overview_objects'],
                                  usage['overview_object_limits'], usage['overview_omitted_objects']),
                                 (0, 40, 1, 49))
                self.assertEqual((usage['input_tokens'], usage['output_tokens'], usage['vlm_calls'],
                                  usage['detector_calls'], usage['crops_verified']), (2902, 2395, 1, 1, 0))
                self.assertEqual(usage['overview_time_limits'], int(reason == 'time_limit'))
                self.assertEqual(usage['overview_token_limits'], int(reason == 'token_limit'))
                self.assertTrue(any('ufullstendig' in w and '40 observasjoner' in w for w in output['warnings']))
                self.assertEqual(any('tids- eller tokengrense' in w for w in output['warnings']),
                                 reason in ('time_limit', 'token_limit'))
                event = metadata(log.getvalue())
                self.assertEqual((event['code'], event['outcome'], event['finish_reason']),
                                 ('overview_object_limit', 'partial', reason))
                self.assertEqual((event['validated_objects'], event['omitted_objects']), ('89', '49'))
                model.describe.assert_called_once()
                self.assertEqual(model.describe.call_args.kwargs['tokens'], 3072)
                self.assertEqual(model.describe.call_args.kwargs['seconds'], 95)
                model.detect.assert_called_once()
                model.verify_crops.assert_called_once()
                self.assertIn('0c351dd01ed87e9c1b53cbc748cba10e6187ff3b', output['model'])
                self.assertIn('12bdfa3120f3e7ec7b434d90674b3396eccf88eb', output['model'])

    def test_valid_omitted_fields_are_not_returned_or_logged(self):
        extra = json.dumps({'label': PRIVATE, 'visible_text': PRIVATE, PRIVATE: PRIVATE})
        model = self.make_engine('\n'.join(records(40) + [extra, DONE]), 'eos')
        log = io.StringIO()
        with Image.new('RGB', (8, 8)) as image, contextlib.redirect_stdout(log):
            result = model.run(image, 'synthetic-image', 137, Mock())
        self.assertNotIn(PRIVATE, log.getvalue() + json.dumps(result))
        model.describe.assert_called_once()

    def test_invalid_excess_remains_error_and_never_reaches_grounding(self):
        model = self.make_engine('\n'.join(records(41) + ['{"' + PRIVATE + '":true}', DONE]),
                                 'time_limit', grounding=True)
        log = io.StringIO()
        with Image.new('RGB', (8, 8)) as image, contextlib.redirect_stdout(log), \
                self.assertRaisesRegex(contract.ContractError, '^invalid_model_record$'):
            model.run(image, 'synthetic-image', 137, Mock())
        event = metadata(log.getvalue())
        self.assertEqual((event['code'], event['outcome'], event['finish_reason']),
                         ('invalid_model_record', 'error', 'time_limit'))
        self.assertEqual(event['omitted_objects'], '1')
        self.assertNotIn(PRIVATE, log.getvalue())
        model.describe.assert_called_once()
        model.detect.assert_not_called()


if __name__ == '__main__':
    unittest.main()

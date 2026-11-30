"""Published error fixtures plus the explicit bounded-overview partial exception.

These fixtures exercise format handling; they are not the production response.
"""
import contextlib
import io
import json
import unittest
from unittest.mock import Mock, patch

from PIL import Image

import contract
import engine


RECORD = '{"label":"Kopp","grounding_label":"cup"}'
DONE = '{"done":true}'
SECRET = 'SYNTHETIC_PRIVATE_VALUE_123456'


def parsed_metadata(line):
    fields = dict(part.split('=', 1) for part in line.split(' ', 1)[1].split())
    counters = {'response_bytes', 'line_count', 'line_index', 'decoded_json_records',
                'validated_objects', 'omitted_objects'}
    return {key: int(value) if key in counters else value for key, value in fields.items()}


def expected_object(label='Kopp', visible_text=''):
    return {'label': label, 'category': 'Annet', 'description': '', 'quantity': None,
            'brand': '', 'model': '', 'visible_text': visible_text, 'confidence': None,
            'bbox': None, 'uncertainty': '', '_query': 'cup'}


def acceptance_fixtures():
    """(name, response, interrupted, expected result or exact published error)."""
    one = [expected_object()]
    escaped = 'Sitat: "hei" \\ mappe\nLinje to: blå skål ☕'
    cases = [
        ('two_objects', RECORD + '\n' + RECORD.replace('Kopp', 'Skål') + '\n' + DONE,
         False, ([expected_object(), expected_object('Skål')], True)),
        ('empty_done', DONE, False, ([], True)),
        ('escaped_unicode', json.dumps({'label': 'Kopp', 'grounding_label': 'cup',
                                       'visible_text': escaped}, ensure_ascii=False) + '\n' + DONE,
         False, ([expected_object(visible_text=escaped)], True)),
        ('crlf_blank_lines', '\r\n' + RECORD + '\r\n \r\n' + DONE + '\r\n', False, (one, True)),
        ('scalar', 'true', False, 'invalid_model_record'),
        ('array', '[' + RECORD + ']', False, 'invalid_model_record'),
        ('wrapper', '{"objects":[' + RECORD + ']}', False, 'invalid_model_record'),
        ('pretty_object', json.dumps({'label': 'Kopp', 'grounding_label': 'cup'}, indent=2),
         False, 'invalid_model_record'),
        ('fence', '```json\n' + RECORD + '\n' + DONE + '\n```', False, 'invalid_model_record'),
        ('invalid_middle', RECORD + '\n{"label":}\n' + DONE, False, 'invalid_model_record'),
        ('missing_label', RECORD + '\n{"description":"' + SECRET + '"}', False, 'invalid_model_record'),
        ('too_many', '\n'.join([RECORD] * 41), True, ([expected_object()] * 40, False)),
        ('oversized', 'x' * (contract.MAX_JSON_BYTES + 1), True, 'invalid_model_json_size'),
        ('deep', '[' * 2000 + '0' + ']' * 2000, True, 'invalid_model_record'),
        ('nonstring', None, False, 'invalid_model_json_size'),
    ]
    for interrupted in (False, True):
        suffix = '_limited' if interrupted else '_eos'
        cases += [
            ('missing_done' + suffix, RECORD, interrupted,
             (one, False) if interrupted else 'incomplete_model_records'),
            ('partial_tail' + suffix, RECORD + '\n{"label":"Sk', interrupted,
             (one, False) if interrupted else 'invalid_model_record'),
            ('no_complete_record' + suffix, '{"label":"Sk', interrupted,
             'incomplete_model_records' if interrupted else 'invalid_model_record'),
            ('empty' + suffix, '', interrupted, 'incomplete_model_records'),
            ('terminated_bad_line' + suffix, RECORD + '\n{"label":"Sk\n', interrupted,
             'invalid_model_record'),
            ('complete_bad_line' + suffix, RECORD + '\n{"label":}', interrupted,
             'invalid_model_record'),
            ('extra_done' + suffix, DONE + '\n' + DONE, interrupted, 'model_records_after_done'),
            ('after_done' + suffix, DONE + '\n' + RECORD, interrupted, 'model_records_after_done'),
            ('partial_after_done' + suffix, DONE + '\n{"label":', interrupted,
             'model_records_after_done'),
        ]
        for number in ('NaN', 'Infinity', '-Infinity'):
            cases.append((number + suffix, RECORD + '\n{"label":"Kopp","quantity":' + number + '}',
                          interrupted, 'invalid_model_record'))
    return cases


class PublishedAcceptanceFixtures(unittest.TestCase):
    def test_published_acceptance_and_exact_errors(self):
        # Only valid excess records gain capped partial acceptance in this patch.
        for name, text, interrupted, expected in acceptance_fixtures():
            with self.subTest(case=name):
                if isinstance(expected, str):
                    with self.assertRaises(contract.ContractError) as error:
                        contract.parse_proposal_records(text, interrupted=interrupted)
                    self.assertEqual(str(error.exception), expected)
                    continue
                self.assertEqual(contract.parse_proposal_records(text, interrupted=interrupted), expected)

    def test_engine_preserves_output_errors_and_one_inference_call(self):
        for name, text, interrupted, expected in acceptance_fixtures():
            reasons = ('time_limit', 'token_limit') if interrupted else ('eos',)
            for reason in reasons:
                with self.subTest(case=name, finish=reason):
                    model = engine.ModelEngine.__new__(engine.ModelEngine)
                    model.settings = {'max_new_tokens': 3072, 'verify_crops': 0}
                    model.detector = None
                    model.describe = Mock(return_value=engine.GenerationResult(text, reason))
                    with Image.new('RGB', (8, 8)) as image, contextlib.redirect_stdout(io.StringIO()), \
                            patch('engine.time.monotonic', return_value=100):
                        if isinstance(expected, str):
                            error_code = 'model_output_' + reason if expected == 'incomplete_model_records' and interrupted else expected
                            with self.assertRaises(contract.ContractError) as error:
                                model.run(image, 'synthetic-image', 137, Mock())
                            self.assertEqual(str(error.exception), error_code)
                        else:
                            output = model.run(image, 'synthetic-image', 137, Mock())
                            objects, complete = expected
                            self.assertEqual(output['objects'], [{k: v for k, v in obj.items() if k != '_query'} for obj in objects])
                            self.assertEqual(output['schema_version'], 'sakora-vision-v1')
                            self.assertEqual(output['usage'], {'input_tokens': 0, 'output_tokens': 0,
                                'vlm_calls': 0, 'detector_calls': 0, 'crops_verified': 0,
                                'overview_complete': int(complete), 'overview_objects': len(objects),
                                'overview_object_limits': int(name == 'too_many'),
                                'overview_omitted_objects': int(name == 'too_many'),
                                'analysis_ms': 0, 'analysis_width': 8, 'analysis_height': 8})
                            self.assertEqual(any('ufullstendig' in s for s in output['warnings']), not complete)
                    model.describe.assert_called_once()
                    self.assertEqual(model.describe.call_args.kwargs['tokens'], 3072)
                    self.assertEqual(model.describe.call_args.kwargs['seconds'], 95)


class ParseDiagnosticsTests(unittest.TestCase):
    def test_decoded_json_values_are_not_validated_objects(self):
        counts = contract.ProposalParseDiagnostics()
        with self.assertRaises(contract.ContractError):
            contract.parse_proposal_records(RECORD + '\n{}\n' + DONE, diagnostics=counts)
        self.assertEqual(counts.log_fields(), {'response_bytes': len((RECORD + '\n{}\n' + DONE).encode()),
            'line_count': 3, 'line_index': 2, 'decoded_json_records': 2, 'validated_objects': 1,
            'omitted_objects': 0})
        # A done marker is decoded JSON, never an inventory object.
        contract.parse_proposal_records(DONE, diagnostics=counts)
        self.assertEqual((counts.decoded_json_records, counts.validated_objects), (1, 0))

    def test_physical_lines_include_blanks_and_stop_at_first_error(self):
        text = '\n' + RECORD + '\n \n' + DONE + '\n' + RECORD + '\n' + RECORD
        counts = contract.ProposalParseDiagnostics()
        with self.assertRaisesRegex(contract.ContractError, 'model_records_after_done'):
            contract.parse_proposal_records(text, diagnostics=counts)
        self.assertEqual((counts.line_count, counts.line_index), (6, 5))
        self.assertEqual((counts.decoded_json_records, counts.validated_objects), (2, 1))

    def test_time_limit_tail_counts_only_complete_validated_prefix(self):
        text = RECORD + '\n{"label":"' + SECRET
        counts = contract.ProposalParseDiagnostics()
        result, complete = contract.parse_proposal_records(text, interrupted=True, diagnostics=counts)
        self.assertFalse(complete)
        self.assertEqual(len(result), 1)
        self.assertEqual((counts.line_count, counts.line_index), (2, 2))
        self.assertEqual((counts.decoded_json_records, counts.validated_objects), (1, 1))

    def test_reused_diagnostics_are_cleared_before_size_rejection(self):
        counts = contract.ProposalParseDiagnostics()
        contract.parse_proposal_records(RECORD + '\n' + DONE, diagnostics=counts)
        with self.assertRaises(contract.ContractError):
            contract.parse_proposal_records('x' * (contract.MAX_JSON_BYTES * 2), diagnostics=counts)
        self.assertEqual(counts.log_fields(), {'response_bytes': contract.MAX_JSON_BYTES + 1,
            'line_count': 0, 'line_index': 0, 'decoded_json_records': 0, 'validated_objects': 0,
            'omitted_objects': 0})
        with self.assertRaises(contract.ContractError):
            contract.parse_proposal_records(None, diagnostics=counts)
        self.assertTrue(all(value == 0 for value in counts.log_fields().values()))

    def test_response_bytes_use_utf8_and_no_object_values_are_stored(self):
        text = json.dumps({'label': 'Blå skål ☕', 'visible_text': SECRET}, ensure_ascii=False) + '\n' + DONE
        counts = contract.ProposalParseDiagnostics()
        contract.parse_proposal_records(text, diagnostics=counts)
        self.assertEqual(counts.response_bytes, len(text.encode('utf-8')))
        self.assertGreater(counts.response_bytes, len(text))
        self.assertTrue(all(type(value) is int for value in vars(counts).values()))
        self.assertNotIn(SECRET, repr(counts))

    def test_record_limit_distinguishes_validated_from_retained(self):
        counts = contract.ProposalParseDiagnostics()
        result, complete = contract.parse_proposal_records(
            '\n'.join([RECORD] * 41), interrupted=True, diagnostics=counts)
        self.assertEqual((len(result), complete), (40, False))
        self.assertEqual((counts.decoded_json_records, counts.validated_objects, counts.omitted_objects),
                         (41, 41, 1))

    def test_log_boundary_clamps_fields_and_ignores_dynamic_keys(self):
        counts = contract.ProposalParseDiagnostics(response_bytes=10 ** 100, line_count=-3,
            line_index=SECRET, decoded_json_records=True, validated_objects=10 ** 100,
            omitted_objects=SECRET)
        counts.untrusted_dynamic_key = SECRET
        self.assertEqual(counts.log_fields(), {'response_bytes': contract.MAX_JSON_BYTES + 1,
            'line_count': 0, 'line_index': 0, 'decoded_json_records': 0,
            'validated_objects': contract.MAX_JSON_BYTES + 1, 'omitted_objects': 0})


class DiagnosticLogTests(unittest.TestCase):
    def logged(self, counts, reason='eos', **kwargs):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            engine.log_overview_parse(counts, reason, **kwargs)
        line = output.getvalue()
        prefix, metadata = line.split(' ', 1)
        self.assertEqual(prefix, 'model_overview_parse')
        with self.assertRaises(json.JSONDecodeError):
            json.loads(line)  # Avoid the observed empty bare-JSON log message.
        self.assertNotRegex(metadata, r'[{}\[\]"]')
        return parsed_metadata(line)

    def test_allowlist_and_unknown_exception_privacy(self):
        codes = ('invalid_model_json_size', 'model_records_after_done',
                 'invalid_model_record', 'incomplete_model_records')
        for code in codes:
            log = self.logged(contract.ProposalParseDiagnostics(), error=contract.ContractError(code))
            self.assertEqual(log['code'], code)
        for failure in (contract.ContractError(SECRET), contract.ContractError(),
                        contract.ContractError({'private_key': SECRET})):
            log = self.logged(contract.ProposalParseDiagnostics(), SECRET, error=failure)
            self.assertEqual(log['code'], 'other_contract_error')
            self.assertEqual(log['finish_reason'], 'unknown')
            self.assertNotIn(SECRET, json.dumps(log))
            self.assertNotIn('private_key', json.dumps(log))

    def test_exception_string_is_never_formatted(self):
        class PrivateError(contract.ContractError):
            def __str__(self):
                raise AssertionError('Must not format raw exception')
        event = self.logged(contract.ProposalParseDiagnostics(), error=PrivateError(SECRET))
        self.assertEqual(event['code'], 'other_contract_error')

    def test_every_fixture_logs_only_fixed_schema_and_bounded_metadata(self):
        fixed_keys = {'event', 'code', 'finish_reason', 'outcome', 'response_bytes', 'line_count',
                      'line_index', 'decoded_json_records', 'validated_objects', 'omitted_objects'}
        for name, text, interrupted, expected in acceptance_fixtures():
            with self.subTest(case=name):
                counts = contract.ProposalParseDiagnostics()
                reason = 'time_limit' if interrupted else 'eos'
                try:
                    _, complete = contract.parse_proposal_records(text, interrupted=interrupted, diagnostics=counts)
                except contract.ContractError as error:
                    event = self.logged(counts, reason, error=error)
                    self.assertEqual(event['outcome'], 'error')
                    self.assertEqual(event['code'], expected)
                else:
                    event = self.logged(counts, reason, complete=complete)
                    self.assertEqual(event['outcome'], 'complete' if complete else 'partial')
                    self.assertEqual(event['code'], 'overview_object_limit' if name == 'too_many' else 'ok')
                self.assertEqual(set(event), fixed_keys)
                self.assertNotIn(SECRET, json.dumps(event))
                for key, value in counts.log_fields().items():
                    self.assertIs(type(event[key]), int)
                    self.assertGreaterEqual(value, 0)
                    self.assertLessEqual(value, contract.MAX_JSON_BYTES + 1)

    def test_child_retains_safe_wire_error_without_response_or_keys(self):
        model = engine.ModelEngine.__new__(engine.ModelEngine)
        model.settings = {'max_new_tokens': 3072, 'verify_crops': 0}
        model.detector = None
        model.describe = Mock(return_value=engine.GenerationResult(
            RECORD + '\n{"' + SECRET + '":"' + SECRET + '"}', 'time_limit'))
        connection = Mock()
        output = io.StringIO()
        with Image.new('RGB', (8, 8)) as image:
            connection.recv.side_effect = [{'image': image, 'image_id': 'synthetic-image', 'seconds': 137}, None]
            with patch('engine.ModelEngine', return_value=model), contextlib.redirect_stdout(output):
                engine.child_main(connection, {})
        connection.send.assert_called_with({'kind': 'error', 'code': 'invalid_model_output'})
        events = [parsed_metadata(line) for line in output.getvalue().splitlines()
                  if line.startswith('model_overview_parse ')]
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]['code'], 'invalid_model_record')
        self.assertEqual(events[0]['decoded_json_records'], 2)
        self.assertEqual(events[0]['validated_objects'], 1)
        self.assertNotIn(SECRET, output.getvalue() + str(connection.send.call_args_list))
        model.describe.assert_called_once()

    def check_logging_failure(self, fault):
        for text, reason, expected in [(RECORD + '\n' + DONE, 'eos', None),
                                       ('', 'time_limit', 'model_output_time_limit')]:
            model = engine.ModelEngine.__new__(engine.ModelEngine)
            model.settings = {'max_new_tokens': 3072, 'verify_crops': 0}
            model.detector = None
            model.describe = Mock(return_value=engine.GenerationResult(text, reason))
            captured = io.StringIO()
            with Image.new('RGB', (8, 8)) as image, contextlib.redirect_stdout(captured), fault():
                if expected:
                    with self.assertRaisesRegex(contract.ContractError, expected):
                        model.run(image, 'synthetic-image', 137, Mock())
                else:
                    result = model.run(image, 'synthetic-image', 137, Mock())
                    self.assertEqual(result['usage']['overview_complete'], 1)
            model.describe.assert_called_once()
            self.assertNotIn(SECRET, captured.getvalue())

    def test_logging_failures_do_not_change_result_or_retry(self):
        for error_type in (OSError, ValueError, RuntimeError):
            with self.subTest(error_type=error_type):
                self.check_logging_failure(lambda: patch('engine.print', create=True,
                    side_effect=[error_type(SECRET), None]))

    def test_diagnostic_construction_and_serialization_failures_are_isolated(self):
        self.check_logging_failure(lambda: patch.object(contract.ProposalParseDiagnostics,
            'log_fields', side_effect=RuntimeError(SECRET)))
        self.check_logging_failure(lambda: patch('engine._metadata_fields', side_effect=RuntimeError(SECRET)))

    def test_process_control_exceptions_are_not_suppressed(self):
        with patch('engine.print', create=True, side_effect=KeyboardInterrupt), self.assertRaises(KeyboardInterrupt):
            engine.log_overview_parse(contract.ProposalParseDiagnostics(), 'eos', complete=True)


if __name__ == '__main__':
    unittest.main()

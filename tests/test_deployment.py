"""CPU checks for the worker/Sakora handoff; no registry or GPU access."""
import base64
import copy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import contract
import deployment
import handler
from scripts.release_manifest import candidate, IMAGE_NAME
from scripts.smoke_fixture import fixture


class DeploymentTests(unittest.TestCase):
    def test_descriptor_matches_actual_pipeline_and_default_settings(self):
        spec = deployment.descriptor()
        self.assertEqual(spec['pipelineVersion'], contract.SCHEMA_VERSION)
        self.assertEqual(spec['workerContractVersion'], contract.SCHEMA_VERSION)
        self.assertEqual(spec['modelRevisions'], [
            {'repository': contract.QWEN_MODEL, 'revision': contract.QWEN_REVISION},
            {'repository': contract.DINO_MODEL, 'revision': contract.DINO_REVISION},
        ])
        with patch.dict(os.environ, spec['runtimeEnvironment'], clear=True):
            settings = handler.settings_from_env()
            self.assertEqual(settings['origin'], contract.DEFAULT_ORIGIN)
            self.assertTrue(settings['grounding'])
            self.assertFalse(settings['tiles'])
            self.assertEqual(settings['run_seconds'], 145)
            self.assertLess(settings['run_seconds'] * 1000 + 20000, spec['recipe']['executionTimeoutMs'])
            self.assertLess(settings['startup_seconds'], spec['recipe']['initTimeoutSeconds'])
            callback = contract.Callback(contract.DEFAULT_ORIGIN + '/api/vision/callback/job-1', 'test-job-token-123456')
            self.assertTrue(handler.CallbackSender(callback, 'job-1', settings['origin']).configured)

    def test_docker_defaults_match_descriptor(self):
        dockerfile = (deployment.ROOT / 'Dockerfile').read_text()
        for key, value in deployment.descriptor()['runtimeEnvironment'].items():
            self.assertIn(f'{key}={value}', dockerfile)
        self.assertIn('--index-url https://download.pytorch.org/whl/cu126', dockerfile)
        self.assertIn('"--rp_log_level", "ERROR"', dockerfile)

    def test_describe_needs_no_sdk_gpu_network_or_secrets(self):
        env = {**os.environ, 'SAKORA_SITE_ACCESS_TOKEN': 'must-never-appear', 'RUNPOD_API_KEY': 'also-secret'}
        result = subprocess.run([sys.executable, 'handler.py', '--describe'], cwd=deployment.ROOT,
                                env=env, check=True, capture_output=True, text=True)
        data = json.loads(result.stdout)
        self.assertEqual(data['recipe']['createWorkers'], {'min': 0, 'max': 0})
        self.assertNotIn('must-never-appear', result.stdout + result.stderr)
        self.assertNotIn('also-secret', result.stdout + result.stderr)
        self.assertNotIn('gpuVerification', data)

    def test_baked_model_cache_is_offline_and_unbaked_is_not_forced(self):
        for baked in (False, True):
            with self.subTest(baked=baked), patch.dict(os.environ, {}, clear=True), patch.object(deployment, 'build_info', return_value={'modelsBaked': baked}):
                deployment.configure_model_cache()
                self.assertEqual(os.getenv('HF_HUB_OFFLINE'), '1' if baked else None)
                self.assertEqual(os.getenv('TRANSFORMERS_OFFLINE'), '1' if baked else None)

    def test_queue_accepts_jobs_only_after_gpu_service_start_and_cleans_up(self):
        events = []
        service = Mock()
        service.start.side_effect = lambda: events.append('models_ready')
        service.stop.side_effect = lambda: events.append('stopped')
        def sdk_start(config):
            self.assertEqual(events, ['models_ready'])
            self.assertIs(config['handler'], handler.handler)
            events.append('accepting_jobs')
        sdk = SimpleNamespace(serverless=SimpleNamespace(start=sdk_start))
        with patch.dict(sys.modules, {'runpod': sdk}), patch.object(handler, 'GpuService', return_value=service), patch.object(handler, 'SETTINGS'), patch.object(handler, 'SERVICE'), patch.object(deployment, 'configure_model_cache'):
            handler.main()
        self.assertEqual(events, ['models_ready', 'accepting_jobs', 'stopped'])

    def test_unsupported_gpu_fails_before_model_initialization(self):
        torch = Mock()
        torch.cuda.is_available.return_value = True
        torch.cuda.device_count.return_value = 1
        for capability in ((8, 0), (8, 6), (8, 9), (9, 0)):
            torch.cuda.get_device_capability.return_value = capability
            deployment.validate_gpu(torch)
        for capability in ((10, 0), (12, 0), (7, 5)):
            torch.cuda.get_device_capability.return_value = capability
            with self.assertRaisesRegex(RuntimeError, 'unsupported_gpu_configuration'):
                deployment.validate_gpu(torch)
        torch.cuda.device_count.return_value = 2
        with self.assertRaises(RuntimeError):
            deployment.validate_gpu(torch)

    def test_smoke_payload_runs_through_real_request_contract_without_callback(self):
        payload = fixture('smoke-job-1', 'smoke-image-1')
        request = contract.validate_request(payload['input'])
        self.addCleanup(request.image.close)
        self.assertEqual(request.image.size, (512, 384))
        self.assertIsNone(request.callback)
        self.assertEqual(request.image_sha256, hashlib.sha256(base64.b64decode(payload['input']['image_base64'])).hexdigest())
        self.assertEqual(payload['policy'], {'executionTimeout': 180000, 'ttl': 3600000})

    def test_managed_callback_and_polling_keep_same_vision_output(self):
        raw = fixture('smoke-job-1', 'smoke-image-1')['input']
        raw['callback'] = {'url': contract.DEFAULT_ORIGIN + '/api/vision/callback/smoke-job-1', 'token': 'test-job-token-123456'}
        output = contract.build_output(raw['image_id'], [], [], {}, contract.QWEN_MODEL)
        service = Mock()
        service.run.return_value = copy.deepcopy(output)
        connection = Mock()
        connection.getresponse.return_value.status = 200
        with patch.dict(os.environ, deployment.descriptor()['runtimeEnvironment'], clear=True), patch.object(handler, 'SERVICE', service), patch('handler.http.client.HTTPSConnection', return_value=connection):
            result = handler.handler({'id': 'provider-smoke', 'input': raw})
        body = json.loads(connection.request.call_args.kwargs['body'])
        self.assertEqual(body['output'], result)
        self.assertEqual(result, output)
        self.assertNotIn('test-job-token', json.dumps(result))
        self.assertNotIn('OAI-Sites-Authorization', connection.request.call_args.kwargs['headers'])


class ReleaseTests(unittest.TestCase):
    def setUp(self):
        self.image = IMAGE_NAME + '@sha256:' + 'a' * 64
        self.commit = 'b' * 40
        self.evidence = 'https://github.com/2ai-no/runpod-worker/actions/runs/123/attempts/1'
        statement = {'predicateType': 'https://slsa.dev/provenance/v1',
                     'subject': [{'name': IMAGE_NAME, 'digest': {'sha256': 'a' * 64}}]}
        # Deliberately unsigned fixture: unit test is NOT provenance verification.
        self.bundle = json.dumps({'dsseEnvelope': {'payload': base64.b64encode(json.dumps(statement).encode()).decode()}}).encode()

    def test_candidate_has_exact_rp01_release_fields_and_no_fake_gpu_evidence(self):
        result = candidate(self.image, self.commit, self.bundle, self.evidence)
        self.assertEqual(result['admission'], 'required')
        self.assertFalse(result['modelsBaked'])
        release = result['release']
        self.assertEqual(set(release), {'releaseId', 'image', 'sourceRepository', 'sourceCommit',
            'provenanceDigest', 'workerContractVersion', 'pipelineVersion', 'modelRevisions',
            'minCudaVersion', 'minimumVramGb', 'minimumDiskGb', 'recipeIds', 'cpuVerification', 'gpuVerification'})
        self.assertIsNone(release['gpuVerification'])
        self.assertEqual(release['provenanceDigest'], 'sha256:' + hashlib.sha256(self.bundle).hexdigest())

    def test_reject_mutable_image_wrong_registry_commit_or_evidence(self):
        for image, commit, evidence in [
            (IMAGE_NAME + ':latest', self.commit, self.evidence),
            (self.image.replace('2ai-no', 'attacker'), self.commit, self.evidence),
            (self.image, 'main', self.evidence),
            (self.image, self.commit, 'https://example.com/untrusted'),
        ]:
            with self.subTest(image=image, commit=commit), self.assertRaises(ValueError):
                candidate(image, commit, self.bundle, evidence)

    def test_attestation_for_another_image_cannot_bind_candidate(self):
        with self.assertRaisesRegex(ValueError, 'attestation_subject_mismatch'):
            candidate(self.image.replace('a' * 64, 'c' * 64), self.commit, self.bundle, self.evidence)


class ModelDeliveryTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.provider = self.root / 'provider'
        self.local = self.root / 'local'
        self.env = patch.dict(os.environ, {'SAKORA_MODEL_DELIVERY': 'runpod',
            'RUNPOD_MODEL_CACHE': str(self.provider), 'HF_HOME': str(self.local)}, clear=True)
        self.env.start()
        self.addCleanup(self.env.stop)
        self.download = Mock()
        modules = patch.dict(sys.modules, {'huggingface_hub': SimpleNamespace(snapshot_download=self.download)})
        modules.start()
        self.addCleanup(modules.stop)

    def snapshot(self, root, repo, revision, complete=True):
        path = root / ('models--' + repo.replace('/', '--')) / 'snapshots' / revision
        path.mkdir(parents=True, exist_ok=True)
        (path / 'config.json').write_text('{}')
        if complete:
            (path / 'model.safetensors').write_bytes(b'fixture-not-real-weights')
        return path

    def test_provider_exact_revision_is_used_without_network_or_copy(self):
        path = self.snapshot(self.provider, contract.QWEN_MODEL, contract.QWEN_REVISION)
        before = sorted(str(p) for p in self.provider.rglob('*'))
        self.assertEqual(deployment.model_source(contract.QWEN_MODEL, contract.QWEN_REVISION), str(path))
        self.assertEqual(sorted(str(p) for p in self.provider.rglob('*')), before)
        self.assertFalse(self.local.exists())
        self.download.assert_not_called()

    def test_missing_wrong_revision_and_partial_qwen_never_download(self):
        self.snapshot(self.provider, contract.QWEN_MODEL, 'f' * 40)
        self.snapshot(self.provider, contract.QWEN_MODEL, contract.QWEN_REVISION, complete=False)
        with self.assertRaisesRegex(RuntimeError, 'required_runpod_model_cache_missing'):
            deployment.model_source(contract.QWEN_MODEL, contract.QWEN_REVISION)
        self.download.assert_not_called()

    def test_sharded_snapshot_requires_every_weight_file(self):
        path = self.snapshot(self.provider, contract.QWEN_MODEL, contract.QWEN_REVISION, complete=False)
        (path / 'model.safetensors.index.json').write_text(json.dumps({'weight_map': {'a': 'part1.safetensors', 'b': 'part2.safetensors'}}))
        (path / 'part1.safetensors').write_bytes(b'one')
        self.assertIsNone(deployment.complete_snapshot(self.provider, contract.QWEN_MODEL, contract.QWEN_REVISION))
        (path / 'part2.safetensors').write_bytes(b'two')
        self.assertEqual(deployment.complete_snapshot(self.provider, contract.QWEN_MODEL, contract.QWEN_REVISION), path)
        (path / 'model.safetensors.index.json').write_text(json.dumps({'weight_map': {'a': '../outside'}}))
        self.assertIsNone(deployment.complete_snapshot(self.provider, contract.QWEN_MODEL, contract.QWEN_REVISION))

    def test_dino_download_is_pinned_local_and_reused_on_restart(self):
        self.download.side_effect = lambda **kwargs: self.snapshot(self.local / 'hub', contract.DINO_MODEL, contract.DINO_REVISION)
        first = deployment.model_source(contract.DINO_MODEL, contract.DINO_REVISION)
        self.assertEqual(deployment.model_source(contract.DINO_MODEL, contract.DINO_REVISION), first)
        self.download.assert_called_once()
        args = self.download.call_args.kwargs
        self.assertEqual(args['repo_id'], contract.DINO_MODEL)
        self.assertEqual(args['revision'], contract.DINO_REVISION)
        self.assertEqual(args['cache_dir'], str(self.local / 'hub'))
        self.assertNotIn('token', args)

    def test_interrupted_download_is_not_accepted_and_can_resume(self):
        self.snapshot(self.local / 'hub', contract.DINO_MODEL, contract.DINO_REVISION, complete=False)
        self.download.side_effect = OSError('secret-token-in-provider-error')
        with self.assertRaisesRegex(RuntimeError, '^model_download_failed$'):
            deployment.model_source(contract.DINO_MODEL, contract.DINO_REVISION)
        self.download.side_effect = lambda **kwargs: self.snapshot(self.local / 'hub', contract.DINO_MODEL, contract.DINO_REVISION)
        deployment.model_source(contract.DINO_MODEL, contract.DINO_REVISION)
        self.assertEqual(self.download.call_count, 2)

    def test_dino_can_reuse_provider_cache_but_never_write_to_it(self):
        self.snapshot(self.provider, contract.DINO_MODEL, contract.DINO_REVISION)
        deployment.model_source(contract.DINO_MODEL, contract.DINO_REVISION)
        self.download.assert_not_called()
        os.environ['HF_HOME'] = str(self.provider.parent)
        os.environ['RUNPOD_MODEL_CACHE'] = str(self.provider.parent / 'hub')
        with self.assertRaisesRegex(RuntimeError, 'model_download_cache_must_be_writable_local_storage'):
            deployment.model_source(contract.DINO_MODEL, contract.DINO_REVISION)

    def test_download_requires_explicit_mode_for_qwen_and_allowlisted_pin(self):
        os.environ['SAKORA_MODEL_DELIVERY'] = 'download'
        self.download.side_effect = lambda **kwargs: self.snapshot(self.local / 'hub', contract.QWEN_MODEL, contract.QWEN_REVISION)
        deployment.model_source(contract.QWEN_MODEL, contract.QWEN_REVISION)
        self.download.assert_called_once()
        with self.assertRaisesRegex(RuntimeError, 'unsupported_model_revision'):
            deployment.model_source(contract.QWEN_MODEL, 'main')

    def test_all_transformers_loaders_use_resolved_paths_offline(self):
        from engine import ModelEngine
        torch = Mock()
        torch.cuda.is_available.return_value = True
        torch.cuda.device_count.return_value = 1
        torch.cuda.get_device_capability.return_value = (8, 6)
        transformers = SimpleNamespace(AutoProcessor=Mock(), Qwen3VLForConditionalGeneration=Mock(), AutoModelForZeroShotObjectDetection=Mock())
        with patch.dict(sys.modules, {'torch': torch, 'transformers': transformers}), patch.object(deployment, 'model_source', side_effect=['qwen-path', 'dino-path']) as source:
            ModelEngine({'grounding': True})
        self.assertEqual(source.call_args_list[0].args, (contract.QWEN_MODEL, contract.QWEN_REVISION))
        calls = transformers.AutoProcessor.from_pretrained.call_args_list + [transformers.Qwen3VLForConditionalGeneration.from_pretrained.call_args, transformers.AutoModelForZeroShotObjectDetection.from_pretrained.call_args]
        self.assertEqual([c.args[0] for c in calls], ['qwen-path', 'dino-path', 'qwen-path', 'dino-path'])
        for call in calls:
            self.assertTrue(call.kwargs['local_files_only'])
            self.assertFalse(call.kwargs['trust_remote_code'])


if __name__ == '__main__':
    unittest.main()

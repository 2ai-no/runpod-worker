# Sakora RunPod worker

Read `deployment/README.md` and `deployment/worker.json` before changing deployment
behavior. This repository is the release source for Sakora-managed worker images.
The app's deployment API, credentials, approval and orchestration live in
`2ai-no/sakora`, project `projects/runpod-admin-deployment/`.

- Preserve `sakora-vision-v1` input/output and exact-origin callback validation.
- Never put deployment credentials, private archive images or environment dumps
  in the image, test fixtures, logs or release metadata.
- A worker description, CPU test or signed image is not GPU inference evidence.
- Match model pins, CUDA support, Docker environment and `worker.json` together.
- Use branches and PRs. Run `python -m unittest discover -s tests -v` and
  `git diff --check`; run the Docker test target when Docker is available.
- A code change does not itself require paid inference or production deployment.
  Respect explicit session authorization; otherwise prepare the exact operation.
- Keep Sakora's vendor/zip sync explicit; do not overwrite it silently.
- Do not delegate unless requested. The Sakora project requests GPT-6.1 Terra
  for its VS Code agents; do not change the user's model settings here.

## Learnings

Managed images contain the framework and worker, not model weights. Configure
Runpod's one cached-model slot for the exact Qwen revision and use the separate
writable HF cache for DINO; FlashBoot alone does not populate either cache.
Never select an arbitrary snapshot or silently download Qwen on a paid worker
when its required provider cache is absent; see deployment/README.md.

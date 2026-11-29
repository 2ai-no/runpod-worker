# Worker-release med Runpod-modellcache

`2ai-no/runpod-worker` er autoritativ releasekilde. Sakoras `runpod-worker/` og ZIP
synkroniseres fra én eksplisitt commit; de publiserer ikke konkurrerende images.
Den nye oppskriften er `sakora-queue-cu126-48gb-hf-v2`. RP-01s gamle v1-oppskrift
blir ikke automatisk oppdatert eller godkjent av denne worker-endringen.

## Container og modelllevering

Imaget bygges for `linux/amd64` med `BAKE_MODELS=0`. Vekter finnes ikke i containeren.
Dockerfile avviser baking. Python 3.11, torch 2.7.1 / torchvision 0.22.1 cu126 og
Transformers 4.57.1 er beholdt fra den fungerende GPU-testen; ingen kvantisering
eller endring av analysens modeller, bildegrenser eller kvalitet er innført.

- **Qwen:** `Qwen/Qwen3-VL-8B-Instruct` ved
  `0c351dd01ed87e9c1b53cbc748cba10e6187ff3b` må finnes i Runpods provider-cache.
  Sett endpointets **Model** til
  `https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct:0c351dd01ed87e9c1b53cbc748cba10e6187ff3b`.
- **Grounding DINO:** `IDEA-Research/grounding-dino-base` ved
  `12bdfa3120f3e7ec7b434d90674b3396eccf88eb` gjenbrukes fra provider-cache hvis den
  finnes. Ellers hentes bare tillatte modell-/processor-filer fra HF til
  `/opt/models/hub`. Ingen nettverksvolume kreves.
- Provider-cache er `/runpod-volume/huggingface-cache/hub`, brukt som lesekilde.
  Eksakt snapshot velges; feil revisjon, manglende shard og ufullstendige
  nedlastinger godtas ikke. Etter eventuell DINO-nedlasting bruker alle
  Transformers-loadere `local_files_only=True`, safetensors og ingen remote code.
- I normal modus `SAKORA_MODEL_DELIVERY=runpod` er det ingen Qwen-download-fallback.
  En manglende cache gir `required_runpod_model_cache_missing`. Bare eksplisitt
  utviklingsmodus `download` tillater begge modeller hentet til lokal cache.
- DINO-nedlasting ligger innenfor modelloppstartens tidsgrense (300 s) og kan
  faktureres. HF-klienten låser og gjenopptar ufullstendige blob-nedlastinger;
  workeren aksepterer ikke halvferdige vekter. Cachet DINO gjenbrukes uten HF-kall.
- Modellkilder kan ikke styres av jobbinput. Feil logger bare faste koder,
  repo/revisjon og tids-/minnemålinger, aldri tokens eller bildeinnhold.

Runpod dokumenterer én cachet modell per endpoint. Modellcache og FlashBoot er
separate funksjoner: modellen forhåndshentes fra HF, mens FlashBoot forsøker å
bevare worker-tilstanden etter nedskalering. Første start på ny vert kan fortsatt
vente. Bevar modellpinnene også når Model-feltet redigeres; en cache på `main` er
ikke bevis for at riktig revisjon er tilgjengelig.

## Konkret driftsoppskrift

| Felt | Verdi |
| --- | --- |
| Type / concurrency | QUEUE / 1 |
| GPU | NVIDIA A40, 48 GB, én GPU |
| Region | EU-SE-1, Sverige |
| Pool / exclusions | AMPERE_48 / NVIDIA RTX A6000 |
| CUDA | min 12.6, ingen separat allowedCudaVersions-liste |
| Min/max workers | 0/1 ved drift, 0/0 ved planlagt pause |
| FlashBoot | FLASHBOOT |
| Idle / queue delay | 5 s / 4 s |
| Init / modelloppstart | 600 s / 300 s |
| Jobb / intern inferens | 180000 ms / 145 s |
| Jobb-TTL | 3600000 ms per request |
| Containerdisk | 20 GB; Qwen leses fra provider-cache |
| Nettverksvolume / porter | ingen |

Live katalog 28. november 2026 viste A40 til 1,22 USD/GPU-time i Sverige og
A5000 24 GB til 0,75 USD/GPU-time. A40 har fullført vår syntetiske analyse med
begge modeller. 24 GB er ikke verifisert for største bilder, tokens og begge
modeller og velges derfor ikke bare ut fra timepris. Kostnad per godkjent analyse
må måles; denne oppskriften er et konservativt utgangspunkt, ikke et bevist globalt
kostnadsminimum. Min 0 hindrer fast GPU-reservasjon, og max 1 begrenser samtidighet.
Dette er ingen absolutt forbruksgrense hos Runpod.

## Publisering og overgang

Genereringsrettingen 29. november endrer det interne oversiktsformatet til korte,
selvstendige objektlinjer. Delresultater ved kjent genereringsgrense får eksplisitt
varsel; ugyldige objektlinjer repareres aldri. Modeller, pinner, cache, bildegrenser,
GPU, antall inferenspass og tidsgrenser er uendret. CPU-testene verifiserer parsing,
feilhåndtering og personvern, ikke Qwens etterlevelse av den nye prompten.
En ny image-digest og en særskilt autorisert GPU-kontroll kreves før denne
rettingen kan regnes som verifisert i drift. Se [worker-veiledningen](../README.md).

1. Kjør CPU-tester og Docker-teststeget. Release-workflowen publiserer bare manuelt
   fra `main` i `worker-release`-environment. Actions er låst til commit-SHA.
2. Rammeverk-builden krever minst 40 GiB ledig etter opprydding på en kortlivet
   GitHub Linux x64-runner. Faktisk disk og image-størrelse registreres i CI.
   Dette er en kapasitetsgrense, ikke en påstand om målt toppforbruk.
3. Publiser GHCR-image, trekk samme digest tilbake, kjør `pip check`, kontroller
   descriptor og at `/opt/models` ikke inneholder safetensors. Attester og verifiser
   image/kandidat. `modelsBaked=false`, `admission=required`, `gpuVerification=null`.
4. Konfigurer cachemodell og eksakt revisjon på eksisterende endpoint før imagebytte.
   **MCP/REST v2-skjemaet undersøkt 28. november mangler Model-feltet.** Bruk console
   Manage → Edit Endpoint → Model, eller autentisert `runpodctl serverless update`
   med `--model-reference` dersom det er tilgjengelig. Ikke send udokumenterte
   JSON-felter eller hent nøkler fra lokale credential-filer for å omgå dette.
5. Bekreft valgt modell/revisjon, planlagt image-digest og alle øvrige grenser.
   Bevar secrets ved sparse PATCH; aldri send tilbake `[redacted]` som en verdi.
6. Bytt image på samme endpoint og kontroller readback/worker-versjon. Ikke slett
   eller tøm køen. Ikke bruk en ny build fra GitHub-import til å overskrive digesten.
7. Før aktivering: kjør én konkret autorisert syntetisk jobb, valider hele output
   med Sakoras parser, mål delay/execution, GPU-minne og faktisk fakturering.
   Behold jobb-ID ved timeout; ingen automatisk ny innsending. Bekreft nedskalering.

`handler.py --describe` viser egenskaper uten GPU eller secrets. Det er ikke en
helsetest. CPU-tester og signert image er heller ikke bevis for provider-cache,
GPU-kjøring, egnethet for 24 GB eller produksjonskvalitet.

## Callback og datakontrakt

`sakora-vision-v1`, modellpinner, callback-validering og isolering er uendret.
Docker setter `SAKORA_CALLBACK_MODE=cloudflare` og origin `https://sakora.no`.
Bare det eksisterende jobbtokenet sendes til eksakt origin/sti. Site- og deploy-
credentials hører ikke hjemme i image, jobbinput eller GPU-prosess. Callback-feil
beholder vanlig output via statuspoll. En annen origin må konfigureres eksplisitt.

## Lokal kontroll og kilder

```text
python -m unittest discover -s tests -v
python handler.py --describe
python scripts/smoke_fixture.py --output dist/smoke-request.json
docker build --target tests --platform linux/amd64 .
```

Ingen av disse kommandoene sender en GPU-jobb.

- [Cached models og begrensninger](https://docs.runpod.io/serverless/endpoints/model-caching)
- [Integrasjon med Transformers](https://docs.runpod.io/serverless/development/huggingface-models)
- [FlashBoot og endpoint-innstillinger](https://docs.runpod.io/serverless/endpoints/endpoint-configurations)
- [Offisielt cache-eksempel](https://github.com/runpod-workers/model-store-cache-example)
- [GitHub-attestasjoner](https://docs.github.com/en/actions/concepts/security/artifact-attestations)

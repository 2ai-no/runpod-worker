# Worker-kontrakt for Sakora-deploy

Dette er worker-siden av [RP-02 i Sakora](https://github.com/2ai-no/sakora/issues/4),
tilpasset `sakora.runpod-deploy.v1` fra Sakora PR #12. Appens deploytjeneste og
admin-UI implementeres i Sakora. Ingen av filene her oppretter et RunPod-endepunkt.

## Det Sakora skal konsumere

- `worker.json`: offentlig beskrivelse av bildekontrakt, modellrevisjoner,
  GPU-kompatibilitet, oppskriftsgrenser og containerens standardmiljø.
- `release-candidate.json`: produseres av release-workflowen etter containerbygg,
  CPU-kontroll og verifisert image-attestasjon. Feltet `release` har samme felter
  som Sakoras `ApprovedRelease`, men er **ikke godkjent ved import**.
- `image-attestation.json`: signert opphavsbevis. `release.provenanceDigest` er
  SHA-256 av akkurat disse filbytene, ikke image-digest eller en garanti om sikkerhet.
- `worker-description.json`: resultat av `python handler.py --describe` fra det
  publiserte imaget. Kommandoen laster ingen GPU/modeller og er ingen helsetest.
- `smoke-request.json`: syntetisk bildejobb til den vanlige `/run`-kontrakten.
  Den inneholder ingen callback eller private arkivbilder og sender ingenting selv.

Sakora må kontrollere signaturen på både kandidatfilen og imaget med forventet repo,
workflow, `refs/heads/main` og kildecommit, og sammenligne kandidatens image, SHA,
modellrevisjoner og oppskrift med den godkjente serverkonfigurasjonen. En JSON-fil
eller et bilde med riktig navn er ikke i seg selv en betrodd release. Signaturene
kan kontrolleres med `gh attestation verify` som i workflowen. Den senere
deploytjenesten kan gjøre tilsvarende kontroll uten å dele nøkler med klienten.

`releaseId` er avledet av hele image-digesten. En ny build av samme commit kan gi
en annen digest og blir da en annen release. Taggen er kun en lesbar peker.
`gpuVerification` er alltid `null` ved bygging. Ekte inferensbevis hører til
Sakoras testoperasjon og må bindes til denne releasen og valgt GPU-oppskrift.

## Opprette, teste og aktivere

1. Sakoras backend tar opp en verifisert kandidat i sin serverstyrte releaseoversikt.
2. Oppskriften fylles ut med GPU-pooler, eksakte katalogtyper, eksklusjoner og
   datasentre fra live katalog og serverpolicy. `worker.json.recipe` er derfor
   oppskriftsgrunnlag, ikke en ferdig `RecipeV1` eller en RunPod request-body.
3. Backend oppretter et `QUEUE`-endepunkt med kandidatens `image@sha256:…`, tomme
   porter/mounts og Docker-imagets standardkommando. De tre `SAKORA_*`-markørene
   settes som i RP-01. De er korrelasjonsdata, ikke legitimasjon.
4. Opprett med min/max 0/0 når dette er verifisert for kontoen. Øk til 0/1 bare
   innenfor en autorisert test eller aktivering. Bekreft provider-readback.
5. Send én syntetisk jobb med `executionTimeout: 180000` og `ttl: 3600000` under
   `policy` på `/run`. Sakora registrerer egne unike jobb-/bilde-ID-er før sending.
   Ved tapt svar: behold uavklart tilstand; ingen automatisk ny `/run`.
6. Valider `COMPLETED`, `output.schema_version`, forventet `image_id` og hele
   VisionOutput med Sakoras eksisterende parser. Et tomt `objects`-resultat med
   advarsel er gyldig for geometrifiguren. Testen måler kjørbarhet, ikke kvalitet.
7. Registrer oppstart/kjøretid/kostnad, skaler ned og bekreft tilstanden. Aktiver
   først når Sakoras kontraktskrav og testbevis er oppfylt.

Recipe-grensene er: én GPU, 48 GB VRAM, minst 50 GB disk, idle 5 s, init 1200 s,
worker-inferens 145 s, provider-jobb 180000 ms, TTL 3600000 ms, køforsinkelse 4 s,
FlashBoot OFF. VRAM/disk er konservative planleggingskrav; de er ikke målt her.
Oppstart, inferens og nedskalering er separate observerbare trinn i UI.

## CUDA, modellcache og callbacks

Imaget bruker PyTorch 2.7.1 / torchvision 0.22.1 cu126. Tillatte compute capabilities
er 8.0, 8.6, 8.9 og 9.0; GPU-antall må være én. Backend må velge kompatible
katalogtyper og ekskludere andre typer innenfor en pool. `minCudaVersion: 12.6`
alene filtrerer ikke bort Blackwell. En GPU som krever CUDA 12.8+ må bruke en ny,
separat testet release. Workeren avviser ustøttet GPU før modellinnlasting.

Den administrerte releasen bygger alltid med `BAKE_MODELS=1`. Vekter og
processor-/tokenizer-filer hentes ved låste HF-commits; processorene kontrolleres
på CPU. Runtime setter offline-modus før modellimport. Manglende cache gir feil,
ikke ny nedlasting på GPU. Ikke monter en tom volume over `/opt/models`.
RunPods modellcache kan vurderes som en senere, målt oppskrift; den er ikke en del
av RP-01s oppskrift uten mounts og modellcache-felter.

Docker-default er `SAKORA_CALLBACK_MODE=cloudflare` med origin `https://sakora.no`.
Det passer RP-01s create-request, som bare tilfører korrelasjonsmarkører. Callback
bruker det eksisterende jobbtokenet, eksakt origin og sti; ingen deploynøkkel eller
Site-token trengs. Fremdrift bruker eksisterende `detecting`/`describing`-hendelser.
Callback-feil beholder vanlig VisionOutput via RunPod-status med advarsel.
Backend/UI skal aldri vise «modeller lastet» basert bare på `--describe` eller
en opprettet endpoint-ID. Image-pull/kaldstart må komme fra faktiske providerdata.

For en annen Sakora-origin må den godkjente serveroppskriften utvides med et
allowlistet runtime-origin og bindes i planhash/readback. Ikke hent origin fra
jobbinput eller nettleseren. Den manuelle legacy Sites-varianten kan fortsatt
velge `SAKORA_CALLBACK_MODE=sites` og konfigurere sin eksisterende runtime-secret.
Kjøring direkte fra Python beholder legacy-standardmodusen `sites`.

## CI og publisering

PR/push kjører CPU-testene både direkte på Python 3.11 og i Docker-teststeget.
Ingen PR har publiseringsrettigheter eller kjører på en privat release-runner.
`Publish Sakora worker candidate` er en manuell workflow som bare publiserer fra
`main`. Actions er låst til commit-SHA; RunPod-nøkkel trengs ikke i GitHub Actions.
Registry-tilgang gis med jobbens `GITHUB_TOKEN`, attestasjon med OIDC.

Før første publisering:

1. Opprett GitHub environment `worker-release` med passende branch-beskyttelse.
2. Standardvalget er en kortlivet `ubuntu-latest`-runner. Workflowen fjerner
   ubrukte Android/.NET/Haskell/Boost/PowerShell-verktøy bare på GitHub-hostede
   Linux-VM-er og krever deretter minst 100 GiB ledig både på workspace og
   Docker-disken. Faktisk ledig/total disk logges; utilstrekkelig kapasitet stopper
   før bygg og publisering. Releasekjøring 46146474575 fullførte med 105,3 GiB
   ledig etter opprydding. Toppforbruket er ikke målt, og kapasitet under 100 GiB
   er ikke validert. Den midlertidige 60-GiB-grensen er derfor strammet inn igjen.
   Et større bygg må fortsatt bruke en større runner dersom standardrunneren feiler.
   Sett da `SAKORA_RELEASE_RUNNER` til en JSON-streng for en større Linux x64-runner
   eller en JSON-liste med isolerte runner-labels, f.eks. `"navn-paa-stor-hosted-runner"`.
   Runneren trenger Docker, gh og nettverk til GHCR/PyPI/Hugging Face. Bruk en ren,
   kortlivet runner; ikke en runner som også håndterer ubetrodde PR-er.
3. Kontroller at organisasjonen tillater GHCR-publisering og attestasjoner.
   Et privat image krever at RunPod har en separat, eksisterende registry-binding
   med kun pull-tilgang. Workflowen endrer ikke pakkens synlighet.
4. Kjør workflowen på `main`. Last ned release-artifaktet fra vellykket kjøring.
   En publisert kandidat er ikke automatisk godkjent i Sakora.

Bygget kjører også `pip check`, importsjekk, processor-cachekontroll og inspeksjon
av den publiserte containeren uten nettverk/GPU. Ingen GPU-jobb kjøres i workflowen.
Xet-nedlastingscache er deaktivert under baking; de låste modellfilene er uendret.
Etter push tømmes denne jobbens egen BuildKit-cache før imaget trekkes tilbake
til Docker for verifisering. Dermed beholdes ikke begge store kopier samtidig.
Oppryddingen i systemverktøy kjøres aldri på self-hosted runners.
Hvis attestasjon feiler etter push, finnes et ubekreftet image, men ingen ferdig
releasekandidat. Ikke adopter imaget via en tag som om resten av jobben lyktes.
Arkiver kandidat og attestasjoner varig ved opptak; Actions-artifaktet beholdes i
90 dager. Base-image og transitive pakker er ikke fullstendig hash-låst; det
ferdige imagets digest og attestasjon identifiserer akkurat den bygde releasen.

## Kilde og synkronisering med Sakora

`2ai-no/runpod-worker` er kilde for de nye administrerte deploy-imagene. Sakoras
`runpod-worker/` og nedlastbare zip er legacy/distribusjonskopier, aldri en alternativ
automatisk releasekilde. Ved synkronisering brukes én eksplisitt worker-commit;
ikke kopier filer tilbake fra zip eller bygg et nytt image under gammel release-ID.

Kontrollert før denne endringen, mot Sakoras merge `cac1a85`: `handler.py`,
`engine.py`, `contract.py`, `download_models.py`, requirements og CPU-test var like.
Dockerfile, README og .dockerignore var forskjellige. Zipens handler/engine/contract
var like; Dockerfile var forskjellig. Sakora-kopiene er ikke overskrevet her.

Sakora-agentens neste integrasjonsarbeid:

- Konsumer den signerte releasekandidaten, og implementer RP-03/RP-04/RP-05 mot
  RP-01. API-tilgang er forutsatt; deploycredential forblir på backend.
- Oppdater Sakoras vendorkopi til den valgte worker-commiten ved neste zip-release.
  Pakkelisten må da også ta med `deployment.py`, `deployment/worker.json`,
  `scripts/*.py`, `tests/test_deployment.py` og `.dockerignore`. Dockerfile og
  testene er avhengige av disse filene. Bevar Sakoras egne evaluation-filer.
- Regenerer zip med `scripts/package-vision-worker.py`, kjør CPU-testene i den
  utpakkede zipen, og registrer valgt worker-commit i Sakoras statuslogg.
- Før live aktivering: mål GPU-kjøring, pull med digest, null-worker-oppsett og
  pause/readback. Dette gjenstår selv om kontoen allerede har nødvendige API-scopes.

## Lokale kontroller

```text
python -m unittest discover -s tests -v
python handler.py --describe
python scripts/smoke_fixture.py --output dist/smoke-request.json
docker build --target tests --platform linux/amd64 .
```

Ingen av disse kommandoene sender en betalt jobb. GPU-pilot og publikasjon
utføres separat fra kode-/CPU-valideringen.

Kilder: [RunPod workers](https://docs.runpod.io/serverless/workers/overview),
[handler og jobbformat](https://docs.runpod.io/serverless/workers/handler-functions),
[GitHub-attestasjoner](https://docs.github.com/en/actions/concepts/security/artifact-attestations),
[gh attestation verify](https://cli.github.com/manual/gh_attestation_verify).

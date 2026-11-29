# Sakora – én bildeanalyse per RunPod-jobb

Denne pakken er worker-koden til [Sakora](https://sakora.no). Den analyserer én kopi av ett bilde og foreslår synlige gjenstander. Resultatet lagres på samme bildejobb via callback, med RunPods status-API som reserve. Ved polling må Bildeanalyse holdes åpen til resultatet er lagret. Forslagene må gjennomgås før de blir registrert som eiendeler.

**Sakora-styrt deploy:** Worker-siden er tilrettelagt for `sakora.runpod-deploy.v1`, med maskinlesbar oppskrift, Cloudflare-callback i containeren, CPU-CI og separat workflow for signert image/releasekandidat. Se [integrasjons- og releaseveiledningen](deployment/README.md). Sakoras deploytjeneste og admin-UI må konsumere denne leveransen; de implementeres i Sakora-repoet.

**Leveransestatus:** Bildekontrakten er fortsatt `sakora-vision-v1`, `SAKORA_*` og `X-Sakora-Job-Token`. CPU-testene bruker syntetiske bilder og simulert nettverk. Et publisert image og en vellykket GPU-test må dokumenteres separat. Kode og metadata alene er ikke en GPU-verifisert release. Sakoras vendorkopi/zip synkroniseres eksplisitt til en valgt worker-commit.

## Hva pipelinen gjør

1. Validerer jobb-ID, bilde-ID, originalens SHA-256-identifikator, modellnavn, base64, format og callback-adresse. Bare JPEG, PNG og WebP med ett bilde, inntil 4 MiB og 20 millioner dekodede piksler, godtas.
2. Lager en arbeidskopi i minnet, korrigerer eventuell EXIF-retning og begrenser lengste side til 2560 piksler. Dette bevarer flere detaljer til utsnitt. Qwens bildeprosessor har et eget budsjett på 2,56 millioner piksler; detektorens enkeltpass begrenses til 1600 piksler langs lengste side. Workeren får analyseversjonen fra appen og har ingen tilgang til å erstatte arkivoriginalen. Originalens hash brukes som identifikator, ikke som kontrollsum for den endrede analysekopien.
3. Bruker **Qwen/Qwen3-VL-8B-Instruct** til korte, strukturerte observasjoner på norsk: generelt navn, kategori, synlig beskrivelse, eventuell lesbar tekst og usikkerhet. Første pass er begrenset til 40 selvstendige JSON-linjer og et tokenbudsjett. Tomme felt utelates, og en egen sluttmarkør viser at modellen har avsluttet oversikten.
4. Bruker som standard **IDEA-Research/grounding-dino-base** til å lokalisere de foreslåtte objekttypene. Maksimalt 24 engelske søkeordgrupper brukes. Rammene normaliseres til `[x, y, bredde, høyde]` mellom 0 og 1. En språkmodell kan ikke selv legge til en antatt ramme eller en prosentverdi.
5. Kontrollerer som standard inntil to små utsnitt med Qwen. Modellen kan avvise en usikker deteksjon, lese tekst og foreslå et mer forsiktig navn. Dette er fortsatt AI-forslag; resultatet er ikke menneskelig verifisert.
6. Returnerer sluttresultatet til RunPod, slik at appen henter og lagrer det gjennom jobbstatus. Med særskilt konfigurert callback kan workeren i tillegg sende fremdrift og resultat direkte til Sakora.

Ved flere like objekter arves ikke merke, modell eller OCR-tekst fra én nabo til alle de andre. Manglende ramme, uklart antall og usikre navn beholdes som usikkerhet. Ingen skjulte gjenstander, eierskap, kjøpspris, erstatningsverdi eller skadeårsak utledes. Det finnes ingen automatisk sammenslåing av forskjellige bilder.

## Koble til appen

Sakoras backend kan opprette et **queue-based Serverless endpoint** via RunPod API med et godkjent image fra dette repoet. GPU, workergrenser og timeout settes i endpoint-requesten; Dockerfile definerer runtime, modeller og startkommando. For den administrerte flyten brukes [releaseveiledningen](deployment/README.md). Under følger den manuelle tilkoblingsveien.

### 1. Bygg og last opp containeren

Dette krever Docker og et containerregister du kontrollerer. Fra mappen `runpod-worker`:

Bygget kjører først CPU-kontrakttestene, installerer PyTorch 2.7.1 og torchvision 0.22.1 med CUDA 12.6, kontrollerer avhengigheter med `pip check` og sjekker at modellklassene kan importeres. Modellene lastes ikke inn på GPU under bygging. `.dockerignore` begrenser byggekonteksten til kildekode, tester og avhengighetsfiler.

```bash
docker build --platform linux/amd64 --build-arg BAKE_MODELS=0 -t DITT_REGISTER/sakora-vision:v1 .
docker push DITT_REGISTER/sakora-vision:v1
```

Erstatt `DITT_REGISTER` med ditt faktiske register. Imaget inneholder Python, CUDA/PyTorch,
Transformers og Sakora-koden, men ingen modellvekter. `BAKE_MODELS=1` avvises.
Konfigurer **Model** på RunPod-endepunktet med
`https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct:0c351dd01ed87e9c1b53cbc748cba10e6187ff3b`.
Workeren krever denne eksakte revisjonen i RunPods cache. Den velger aldri `main`
eller første tilfeldige snapshot, og laster ikke Qwen ned på betalt GPU ved cachefeil.

RunPod støtter foreløpig én cachet modell per endpoint. Grounding DINO hentes fra
Hugging Face ved sin låste revisjon til lokal, skrivbar cache hvis den mangler.
Denne mindre nedlastingen kan faktureres som oppstart og gjentas når verten byttes.
FlashBoot gjenbruker worker-tilstand der den fortsatt finnes. Ingen betalt
nettverksvolume eller ekstra endpoint opprettes. Se [deployveiledningen](deployment/README.md).
Ikke legg API-nøkler, `.env`-filer eller private bilder i build-mappen.

Vektene lastes før workeren begynner å hente jobber. Den første modellinnlastingen har et eget, avgrenset oppstartsbudsjett. En mislykket oppstart er en feil, ikke et ferdig analyseresultat.

### GitHub-import i RunPod

Velg `2ai-no/runpod-worker`, branchen `main`, Dockerfile-stien `/Dockerfile` og typen **Queue**. Dockerfile starter `handler.py`, som kaller `runpod.serverless.start({"handler": handler})` fra `main()`. En advarsel fra kildekodedeteksjonen dokumenterer ikke om containeren kan starte; kontroller byggeloggen og faktisk worker-oppstart.

Containeren setter allerede `SAKORA_CALLBACK_MODE=cloudflare` og `SAKORA_ORIGIN=https://sakora.no`. Appen og workeren må begge bruke `sakora-vision-v1`. En annen origin krever en eksplisitt, servergodkjent runtime-konfigurasjon.

### 2. RunPod-innstillinger

Bruk containeren som image i et vanlig Serverless queue-endepunkt, med standard startkommando fra Dockerfile. Begynn med:

| Innstilling | Startverdi |
| --- | --- |
| GPU | 48 GB VRAM, kompatibel med cu126; se `deployment/worker.json` |
| Active/min workers | **0** |
| Max workers | **1** |
| Samtidige jobber i workeren | **1** |
| Idle timeout | 5 sekunder |
| Container disk | 20 GB for rammeverk og lokal DINO-cache |
| Initialization timeout | 600 sekunder |
| FlashBoot | **FLASHBOOT** i oppskrift v2 |
| Job execution timeout | 180 sekunder |
| Job TTL | 3 600 000 ms / 1 time |
| Worker timeout | 145 sekunder, se miljøvariabler under |

48 GB er et konservativt valg for Qwen 8B og detektoren sammen. Dette er ikke en målt minnegaranti. En 24 GB-GPU kan vurderes etter en konkret minne- og hastighetstest, eventuelt med færre tokens eller uten GroundingDINO. Denne pakken bruker ikke kvantisering. Når workeren er inaktiv, gir min workers 0 anledning til å skalere ned; oppstart, behandling og tiden frem til stopp kan likevel faktureres.

### 3. Miljøvariabler

| Variabel | Standard | Virkning |
| --- | --- | --- |
| `SAKORA_ORIGIN` | `https://sakora.no` | Eneste tillatte mottaker av callback-legitimasjon. Ingen avsluttende skråstrek. |
| `SAKORA_CALLBACK_MODE` | `cloudflare` i Docker; `sites` ved direkte Python-kjøring | `sites` krever Site-token; `cloudflare` bruker kun jobbtoken og krever eksplisitt `SAKORA_ORIGIN`. |
| `SAKORA_SITE_ACCESS_TOKEN` | Ikke satt | Valgfri eksisterende Site-tjenestetilgang, kun som runtime-secret ved særskilt callback-oppsett. Trengs ikke for vanlig polling. |
| `ENABLE_GROUNDING` | `1` | Sett `0` for bare Qwen-beskrivelser, uten rammer eller detektorskårer. |
| `ENABLE_TILES` | `0` | Sett `1` for fire overlappende delbilder i tillegg til hele bildet hos detektoren. |
| `VERIFY_CROPS_MAX` | `2` | Maksimalt antall utsnitt kontrollert med Qwen, tillatt 0–8. |
| `MAX_NEW_TOKENS` | `3072` | Maksimum nye tokens i oversiktspasset, tillatt 512–4096. |
| `BOX_THRESHOLD_PERCENT` | `35` | Nedre detektorskår, tillatt 10–90. Dette er ingen treffsikkerhetsprosent. |
| `WORKER_TIMEOUT_SECONDS` | `145` | Grense for en mottatt bildejobb, tillatt 40–155. Hold RunPods grense høyere. |
| `MODEL_STARTUP_TIMEOUT_SECONDS` | `300` | Separat øvre grense for modelloppstart, tillatt 60–1800. |
| `HF_HOME` | `/opt/models` | Skrivbar lokal DINO-cache; hold adskilt fra provider-cachen. |
| `SAKORA_MODEL_DELIVERY` | `runpod` | Krever Qwen i RunPods cache. `download` tillater eksplisitt vanlig HF-nedlasting for lokal utvikling; kan koste ved GPU-oppstart. |
| `RUNPOD_MODEL_CACHE` | `/runpod-volume/huggingface-cache/hub` | Lesekilde for eksakte HF-snapshots. Ingen nedlasting skriver hit. |

Jobben har en samlet tidsgrense. Utsnitt og ekstra deteksjonspass hoppes over med en advarsel når tiden ikke strekker til. Hvis GPU-prosessen ikke svarer før grensen, blir den terminert og et støttet RunPod `refresh_worker`-signal stopper den defekte workeren etter feilrapporteringen. RunPod kan deretter starte en ny worker for senere jobber. Det gamle bildet kjøres ikke automatisk på nytt. RunPods `executionTimeout` er den ytre grensen.

Oversikten har fortsatt maksimalt 95 sekunder og 3072 nye tokens som standard.
Ved en kjent tids- eller tokengrense beholdes bare ferdige, validerte objektlinjer.
En uferdig siste linje forkastes uten å repareres. Resultatet merkes tydelig som
**ufullstendig**, med `usage.overview_complete=0` og beskjed om manuell kontroll
av hele bildet. Dette er ikke et løfte om at alle gjenstander er funnet, heller
ikke når sluttmarkøren finnes. Ugyldige komplette linjer, manglende sluttmarkør
uten kjent avbrudd eller ingen ferdige forslag gir fortsatt eksplisitt feil.
Ingen objekter opprettes før brukerens gjennomgang, og ingen inferens gjentas
automatisk. Sluttresultatet til Sakora følger fortsatt `sakora-vision-v1`.

Loggen viser bare trinn, avslutningsårsak (`eos`, `time_limit`, `token_limit` eller
`stopped`), tid og tokenantall. Den inneholder ikke bildeinnhold, modelltekst eller
legitimasjon. Samplinginnstillingene fra checkpointet nøytraliseres ved greedy
generering; modellens EOS-ID-er beholdes.

`ENABLE_TILES=1` undersøker delbildene i større relativ skala, flytter rammene tilbake til koordinatene i hele bildet og fjerner overlappende deteksjoner av samme type. Dette kan hjelpe på små gjenstander, men kan også gi flere feil eller bruke mer tid. Det finner først og fremst flere forekomster av objekttypene Qwen allerede foreslo. Det garanterer ikke at alle små ting blir oppdaget.

### 4. Legg inn API i Sakora

Åpne [Sakora](https://sakora.no), gå til **Administrasjon → API og RunPod**, og bruk:

- Leverandør: **RunPod**.
- Endpoint-ID: ID-en til ditt nye Serverless-endepunkt.
- Modell: **`Qwen/Qwen3-VL-8B-Instruct`**, nøyaktig skrevet slik.
- API-nøkkel: din RunPod-nøkkel i appens nøkkelfelt.
- Samtidige bilder: **1**.
- Tidsgrense: **180 sekunder**.
- Planleggingsbudsjett: **54 USD**, eller beløpet du selv ønsker.

Lagre og bruk tilkoblingstesten. Den kontrollerer tilgang, uten å sende et bilde til analyse. Velg deretter ett representativt bilde, opprett bildejobben og start den uttrykkelig. Testen av nøkkel/endepunkt er ikke en bekreftelse på at modellen kan kjøre; første bilde må kontrolleres mot GPU-minne, tidsbruk, fakturering og resultatkvalitet.

API-nøkkelen skal ikke kopieres inn i kildekoden eller i chat. Workeren trenger ikke din RunPod-kontonøkkel som en egen miljøvariabel: RunPod gir worker-prosessen sin driftskonfigurasjon. Appen sender en separat jobbkapabilitet og nøyaktig callback-URL. Den sender **ingen Site-tjenestetilgang** i jobbdata. Vanlig polling fungerer uten denne valgfrie tilgangen.

## Hva skjer når fanen lukkes?

**Docker-oppsettet bruker Cloudflare-callback når appen sender en gyldig callback.** Da kan en startet jobb lagres selv om fanen lukkes. Uten callback, eller ved leveringsfeil, må appen hente resultatet via polling. Hold da Bildeanalyse åpen til resultatet er lagret, eller åpne den igjen mens RunPod-resultatet fortsatt finnes. Nye jobber i appens kø blir ikke automatisk startet av denne workeren; varig orkestrering tilhører Sakoras backend.

RunPod dokumenterer 30 minutters resultatlagring for asynkrone `/run`-jobber etter at de er ferdige; dette er forskjellig fra jobbenes TTL. Resultater som appen allerede har hentet, er lagret i Sakora.

### Valgfri callback

For direkte Cloudflare settes `SAKORA_CALLBACK_MODE=cloudflare` og `SAKORA_ORIGIN` til appens eksakte HTTPS-origin; Dockerfile gjør dette for `https://sakora.no`. Da brukes kun jobbtokenet, og et eventuelt Site-token sendes aldri. I legacy-modusen `sites` er callback kun aktiv når en operatør har konfigurert en gyldig, eksisterende Site-tjenestetilgang som RunPod runtime-secret `SAKORA_SITE_ACCESS_TOKEN`. Denne pakken oppretter, henter eller inneholder ingen slik tilgang. Ikke hent den fra et modellresultat eller legg den i en jobb-body. Workeren avviser `site_access_token` i input.

Med denne konfigurasjonen kan en allerede startet jobb lagres via callback selv om fanen lukkes. Callback prøves maksimalt tre ganger for sluttresultatet, med korte nettverkstidsgrenser. Redirects følges aldri. I Sites-modus foretas ingen callback-nettverkskall uten runtime-secret; et vanlig analyseresultat returneres med en tydelig påminnelse om polling. Leveringsfeil gir også en advarsel, og appen kan fortsatt hente resultatet fra RunPod.

Jobbtoken sendes i `X-Sakora-Job-Token`. Den valgfrie Site-tilgangen sendes kun i `OAI-Sites-Authorization: Bearer …`, bare til nøyaktig konfigurert origin og jobbens callback-sti. Begge holdes utenfor modellprompter, resultater og workerens egen logging. Site-tilgangen arves heller ikke av GPU-underprosessen. Ingen av dem sendes til en URL skrevet i et bilde eller et modellresultat. Tekst i bilder behandles som data. Bilder og forslag kan fortsatt inneholde private opplysninger; selve analysen skjer hos den RunPod-leverandøren du velger.

## Budsjett og kvalitetsmål

De 54 dollarene er et budsjett du har oppgitt, ikke en saldo denne pakken har lest. Appens reservasjon per bilde er en planleggingsregel. Den er ingen hard sperre hos RunPod og dekker ikke nødvendigvis modelloppstart, idle-tid, lagring eller andre jobber på samme konto. Start med ett bilde og sammenlign faktisk forbruk med reservasjonen før en større kø.

Den sannsynlige konkurransemodellen du viste til er [punnerud/ainm-object-detection](https://huggingface.co/punnerud/ainm-object-detection), som oppgir **0,9230** for NorgesGruppen-oppgaven i **NM i AI 2026** med YOLOv8x og flere bildeskalaer. Konkurransen kombinerer deteksjons- og klassifiserings-mAP for et avgrenset sett dagligvarer. Tallet betyr ikke at 92,3 % av alle gjenstander i et hjem blir riktig identifisert. Denne workerens Qwen/GroundingDINO-resultat er foreløpig umålt.

For å måle målet på dine bilder: sett av 30–50 representative bilder av skap, skuffer, bokser, små gjenstander og vanskelige lysforhold. Registrer synlige gjenstander manuelt først. Mål både andel riktige forslag, andel synlige gjenstander som finnes, merke/modell-feil, dubletter og tids-/kostnad per bilde. Sett en egen godkjenningsgrense for automatiske forslag; en høy presisjon alene kan skjule at mange gjenstander mangler.

## Dataformat

RunPods `/run`-body pakker appens data i `input`. Én slik input er én bildejobb:

```json
{
  "input": {
    "pipeline_version": "sakora-vision-v1",
    "job_id": "jobb-id-fra-appen",
    "image_id": "bilde-id-fra-appen",
    "image_sha256": "64-heksadesimale-tegn-for-arkivoriginalen",
    "image_base64": "base64-av-analysekopien-uten-data-url-prefiks",
    "image_mime": "image/jpeg",
    "model": "Qwen/Qwen3-VL-8B-Instruct",
    "callback": {
      "url": "https://sakora.no/api/vision/callback/jobb-id-fra-appen",
      "token": "SERVERGENERERT_JOBBTOKEN"
    }
  },
  "policy": {"executionTimeout": 180000, "ttl": 3600000}
}
```

Eksempelet viser strukturen. Appen fyller inn faktiske identifikatorer, hash, bildebytes og kapabiliteter. Modellnavnet har en tillattliste; jobben kan ikke be workeren hente et vilkårlig repo eller kjøre ekstern modellkode. Modellvekter brukes som safetensors med `trust_remote_code=False` og bestemte revisjoner.

Et vellykket handler-svar har hele denne kontrakten, med maksimalt 80 forslag:

```json
{
  "schema_version": "sakora-vision-v1",
  "image_id": "bilde-id-fra-appen",
  "objects": [{
    "label": "Kopp",
    "category": "Kjøkkenutstyr",
    "description": "Synlig, lys kopp",
    "quantity": 1,
    "brand": "",
    "model": "",
    "visible_text": "",
    "confidence": null,
    "bbox": [0.2, 0.3, 0.15, 0.2],
    "uncertainty": "Illustrasjon av formatet, ikke et analysert brukerbilde."
  }],
  "warnings": ["Illustrasjon av kontrakten."],
  "model": "modellnavn og revisjoner",
  "usage": {"vlm_calls": 1, "detector_calls": 1, "analysis_ms": 1000}
}
```

`bbox` er `null` når plasseringen ikke er lokalisert. `confidence` er `null` når ingen relevant detektorskår finnes. `quantity` er `null` når antallet er uklart. Valideringen forkaster ekstra felter som priser og skadeårsaker. Modellens tekst parses kun som avgrenset JSON, aldri med `eval` eller kodekjøring.

## Testene som følger med

De 25 CPU-kontrakttestene bestod lokalt med Python 3.13.14 og den pinnede Pillow-versjonen 11.3.0.

I VS Code på Windows, kjør fra prosjektmappen i PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-test.txt
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Velg `.venv\Scripts\python.exe` som Python-tolk i VS Code. Aktivering av miljøet er ikke nødvendig med kommandoene over. `.venv`, Python-cache, lokale `.env`-filer og modellvekter ignoreres av Git.

På Linux/macOS, med et aktivert virtuelt miljø:

```bash
python -m pip install -r requirements-test.txt
python -m unittest discover -s tests -v
```

Med Docker kan du også teste i containerens Python 3.11-miljø uten GPU, PyTorch eller modellnedlasting:

```bash
docker build --platform linux/amd64 --target tests -t sakora-vision-tests .
```

Dette kjører med CPU og Pillow. Testene laster ingen modellvekter, starter ingen Docker/GPU-container, kontakter ingen Site og bruker ingen RunPod-kreditt. De kontrollerer blant annet MIME/base64, bildestørrelse, identifikatorer, modellnavn, JSON-parsing, rammekoordinater, overlappende deteksjoner, at OCR fra én forekomst ikke kopieres til andre, callback-adresse, redirect-avslag, begrenset retry, sensitiv feilmeldingsfiltrering og terminering ved tidsgrense.

Før produksjonsbruk gjenstår en faktisk containerbygging, en GPU-kjøring med et godkjent bilde og kontroll av `/status`. Callback må testes separat med den valgte callback-modusen og appens faktiske origin. Den sjekken kan avdekke modellminne, cold-start, biblioteks- eller GPU-problemer som en CPU-kontrakttest ikke kan påvise.

## Primærkilder

- [Qwen3-VL: offisielt repo og API-eksempler](https://github.com/QwenLM/Qwen3-VL)
- [Qwen3-VL-8B-Instruct: modellkort og lisens](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct)
- [GroundingDINO-base: modellkort og lisens](https://huggingface.co/IDEA-Research/grounding-dino-base)
- [Transformers: GroundingDINO API](https://huggingface.co/docs/transformers/model_doc/grounding-dino)
- [PyTorch: offisielle versjonspar og CUDA-hjul](https://pytorch.org/get-started/previous-versions/)
- [RunPod: endepunktoperasjoner og resultatlagring](https://docs.runpod.io/serverless/endpoints/operation-reference)
- [RunPod: forespørsler, timeout og TTL](https://docs.runpod.io/serverless/endpoints/send-requests)
- [RunPod: worker-oppsett og refresh](https://github.com/runpod/runpod-python/blob/main/docs/serverless/worker.md)
- [RunPod: priser og faktureringsprinsipper](https://docs.runpod.io/serverless/pricing)
- [NM i AI: NorgesGruppen-poengberegning](https://2026.ainm.no/docs/norgesgruppen-data/scoring)

Kilder og versjonsmetadata ble kontrollert 27. november 2026, norsk tid. Se `LICENSE_NOTES.md` for modell- og bibliotekslisenser.

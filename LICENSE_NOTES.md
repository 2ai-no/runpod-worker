# Modell- og lisensnotater

Pakken inneholder worker-kode og en byggeoppskrift. Modellvekter er ikke lagt ved i kildepakken. `download_models.py` kan laste dem ned når du selv bygger med `BAKE_MODELS=1`; ellers lastes manglende vekter ved oppstart.

| Del | Kilde og oppgitt lisens | Låst versjon/revisjon |
| --- | --- | --- |
| Qwen3-VL-8B-Instruct | [Offisielt modellkort](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct), Apache-2.0 | `0c351dd01ed87e9c1b53cbc748cba10e6187ff3b` |
| GroundingDINO-base | [Offisielt modellkort](https://huggingface.co/IDEA-Research/grounding-dino-base), Apache-2.0 | `12bdfa3120f3e7ec7b434d90674b3396eccf88eb` |
| Transformers | [Hugging Face Transformers](https://github.com/huggingface/transformers), Apache-2.0 | `4.57.1` |
| Accelerate | [Hugging Face Accelerate](https://github.com/huggingface/accelerate), Apache-2.0 | `1.10.1` |
| Hugging Face Hub | [Hugging Face Hub](https://github.com/huggingface/huggingface_hub), Apache-2.0 | `0.36.0` |
| RunPod Python SDK | [RunPod SDK](https://github.com/runpod/runpod-python), MIT | `1.8.1` |
| PyTorch / torchvision | [PyTorch](https://github.com/pytorch/pytorch/blob/main/LICENSE), [torchvision](https://github.com/pytorch/vision/blob/main/LICENSE), BSD-familien med tredjepartsmerknader | `2.7.1` / `0.22.1`, CUDA 12.6 |
| Pillow | [Pillow](https://github.com/python-pillow/Pillow/blob/main/LICENSE), HPND og tredjepartsmerknader | `11.3.0` |
| NumPy | [NumPy](https://github.com/numpy/numpy/blob/main/LICENSE.txt), BSD-3-Clause og tredjepartsmerknader | `2.2.6` |
| Safetensors / tokenizers | [Safetensors](https://github.com/huggingface/safetensors), [tokenizers](https://github.com/huggingface/tokenizers), Apache-2.0 | `0.6.2` / `0.22.1` |

Bevar lisens- og NOTICE-filer ved videre distribusjon. CUDA-pakkene og system-/Python-avhengighetene har egne vilkår. Denne oversikten erstatter ikke de medfølgende lisensfilene i hver pakke. Kravene i `requirements.txt` låser de viktigste direkte avhengighetene; transitive avhengigheter er ikke et komplett hash-låst miljø. Docker-build kjører `pip check`, men er ikke kjørt i denne leveransen.

YOLOv8x-modellen som sannsynligvis ble omtalt i samtalen, [punnerud/ainm-object-detection](https://huggingface.co/punnerud/ainm-object-detection), er **ikke** inkludert, nedlastet, trent eller brukt av denne workeren. Den gjelder 356 dagligvareklasser. Modellkortets MIT-merke kan ikke uten videre brukes som en konklusjon om alle rettigheter i underliggende kode, treningsdata eller vekter. [Ultralytics har egne lisensvilkår](https://github.com/ultralytics/ultralytics/blob/main/LICENSE). En eventuell integrasjon av den modellen må vurderes separat.

Modellenes publiserte resultater er ikke en garanti for norske navn, OCR, små gjenstander, skadede eiendeler eller komplett inventar. Denne pakken har ingen målt 92-prosent-score på brukerens bilder.

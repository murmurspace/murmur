# Dataset registry

**Version:** v1.1 · **Date:** 2026-12-04 · **Status:** intended sources, not a listing of git blobs
**Russian mirror:** [datasets.ru.md](datasets.ru.md)

`data/` is gitignored except `data/README.md`. Nothing in the tables below is
a file this commit contains, unless the row says the code exists. Paths are
the layout the prep scripts expect.

## Where files are expected

| Path | Role |
| --- | --- |
| `data/corpus/` | Text corpus for fresh1. Named by this registry: `openwebmath.jsonl`, `openwebmath_2.jsonl`, `fineweb_edu.jsonl`. Not in git. |
| `data/corpus-fresh2/` | fresh2 corpus. Named: a copy of the base plus `fineweb_edu_en_2.jsonl` and `web3d_docs.jsonl`. Not in git. |
| `data/scenes-pilot/` | This registry previously called it a validated 3D set (`render_validation.json`, rejected=0). The directory is not in git, so that validation result is not checkable here. |
| `runs/<run>/data/` | `tokens.bin`, `tokenizer.json`, `meta.json` from `si prepare-data`. Not in git. |
| `/tmp/finemath/`, `/tmp/hf_datasets/` | A local cache note from the person who wrote the registry. Not part of the repository. |

Corpus lines are JSON objects with a `text` field. `si prepare-data` reads
`text` (`si-cli/src/commands/prepare_data/`).

## Runs the scripts point at

| Run | Corpus argument | mathgen default in the script |
| --- | --- | --- |
| `runs/fresh1` | `data/corpus` (`fresh1.sh`) | 350000 tasks, seed 2031 |
| `runs/fresh2` | `data/corpus-fresh2` (`fresh2.sh`) | 100000 tasks, seed 4242 |
| fresh3 | `data/corpus-fresh3` was the next plan | not a script in `rust/scripts/` with that name |

## Hugging Face sources named by the registry

Access and license are the registry's record of those datasets. They were not
re-fetched for this doc edit.

| Dataset | Repo | License | Access | Registry status |
| --- | --- | --- | --- | --- |
| OpenWebMath | `open-web-math/open-web-math` | ODC-BY | public | named as already sliced into the corpus (two cuts). Files not in git. |
| FineWeb-Edu (sample-10BT) | `HuggingFaceFW/fineweb-edu` | ODC-BY | public | named as in the corpus, plus `fineweb_edu_en_2`. Files not in git. |
| FineMath-4+ | `HuggingFaceTB/finemath` config `finemath-4plus` | ODC-BY | public | 64 train shards. The registry said 4 shards sat in `/tmp/finemath`. That path is outside git. |
| NuminaMath-CoT | `project-numina/NuminaMath-CoT` | Apache-2.0 | gated | 5 shards. Not in git. |
| OpenMathInstruct-2 | `nvidia/OpenMathInstruct-2` | CC-BY-4.0 | gated | 32 shards. Not in git. |
| FineWeb2-HQ rus_Cyrl | `epfml/FineWeb2-HQ` | ODC-BY plus CC terms | public | **not used**. ADR-0003: training text is English-only. |
| stackv2_edu / peS2o | outside this repo | permissive / open | public | registry: not downloaded |

Web-3D text named for `web3d_docs.jsonl`: MDN WebGL (CC-BY-SA), three.js docs
(MIT), Blender Manual (CC-BY-SA), OpenCV calib3d (Apache-2.0). The jsonl is
not in git.

## Download

Put the token in the environment. The value is not stored in the repo
(`.env.example`, `SECURITY.md`).

```bash
export HF_TOKEN=...
curl -sL -H "Authorization: Bearer $HF_TOKEN" \
  -o shard.parquet \
  "https://huggingface.co/datasets/<org>/<repo>/resolve/main/<path>.parquet"
```

Public datasets do not need the token. The registry's note about `uv` and
pyarrow is a local-machine note, not a project dependency.

CoT fields the registry names: Numina `problem` / `solution`;
OpenMathInstruct-2 `problem` / `generated_solution` / `expected_answer`.

## Decontamination

Do not download or place next to the training corpus: **GSM8K, MATH, AIME,
MATH-500, GSM1k, OlympiadBench**, and derivatives. ADR-0004.

NC licenses stay out of the training corpus: the registry names
`common-pile/stackv2_edu` (CC-BY-NC-SA in part), MathPile (CC-BY-NC-SA),
Scratchapixel (CC-ND).

## Vision datasets (plan, not a download log)

SPEC §7.3 and the v4 plan name these. `si train` does not read images. Eval
will load local JSONL if you have it (`si-eval` `load_benchmark`) and will
error if you do not.

| Dataset | Repo named in the registry | License named | Intended use |
| --- | --- | --- | --- |
| CLEVR / CLEVR-Math | `HuggingFaceM4/clevr`, `laion/clevr-webdataset`, `dali-does/clevr-math` | CC-BY-4.0 | train when a vision stage exists |
| COCO Captions | HF mirrors | CC-BY-4.0 for the content | caption alignment, later |
| Visual Genome | HF mirrors | custom academic | subset 30–60K, later |
| Geometry3K | `hiyouga/geometry3k` (MIT), `xyliu6/geometry3k` (Apache-2.0) | MIT / Apache-2.0 | later |
| GeoQA | `yiqingliang/geoqav-problems-dataset`, `stzhao/MVR-GeoQA` | Apache-2.0 | later |
| MechVQA | `XiaofengAlg/MechVQA` | Apache-2.0 | later; SPEC cites 13 515 QA / 3 371 images |
| Blender scenes | `si gen-data` writes them locally | project code | code exists; scenes are not in git |
| MathVista | `AI4Math/MathVista` | CC-BY-SA-4.0 | eval only (registry: testmini 1000 / test 5141) |
| MMScan | `rbler/MMScan-llava-form`, `3dllm/MMScan-beta` | mixed | eval |
| UniGeo / Geo170K | `Luckyjhg/Geo170K` | not stated | research/eval only |
| IconQA | `lmms-lab-encoder/ICON-QA`, `tasksource/iconqa-text` | none / CC-BY-NC-SA | research/eval only (NC) |
| MathSpatial-Bench, SPAR-Bench, SpatialScore, ViewSpatial, GSU, SPACE | see SPEC §7 | NC/ND or unknown | eval only |

## RL sources (plan)

| Source | License | Intended use |
| --- | --- | --- |
| mathgen + scene generator | project code | verifiable rewards. mathgen's checker is in `si-data`. GRPO has no CLI. |
| NuminaMath-CoT train, dropping `aime` / `amc` | Apache-2.0, gated | prompts. SymPy is not wired in. |
| OpenMathInstruct-2 | CC-BY-4.0, gated | prompts |
| Blender QA | project code | not consumed by `si train` |
| Eval benches | — | not for RL training |

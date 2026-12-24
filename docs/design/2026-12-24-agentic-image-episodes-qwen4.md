# Images in agentic episodes on Qwen4 (base market)

Goal: a customer agentic env (native@1) can show the model images — in its first message and in its tools'
observations — on Qwen4-35B-A3B, for eval orders and later managed agentic LoRA RL. The model's output stays text.
Text envs are untouched: same token ids, same miner engine settings, same audit model.

## Measured (2026-12-23, `rl-engine-choice/lab/results/q4-vision-gate`)

* The miners' vLLM (0.1.dev26393+gf247de72b) takes `multi_modal_data={"image": [PIL]}` with each image's
  placeholder run collapsed to one `<|image_pad|>`; it expands them back and its prompt ids equal the processor's
  (29/29). 512x512 -> 256 tokens. Routed experts come back for every row, image rows included.
* HF `Qwen4MoeForConditionalGeneration` (transformers 5.27.1, vision tower 446 M) with the pixels and the miner's
  routing replayed: forced-draw match 0.9926 (text 0.9924), 0 gaps > 8. Without the pixels: 0.888, 774 gaps > 8.
* Routing deficit on image rows is high (36 % of rows > 0.1); those rows are routed but not counted by the
  window rule (completion rows only), so the rule needs no change.

## Episode path today (all text)

harness renderer -> prompt ids -> `base_market/turns.MarketGenerate` -> `SampleJob.prompt_tokens` -> miner
`tinker_market/miner.pump` -> `VLLMRolloutGenerator.add_group` (`limit_mm_per_prompt=0` for Qwen4) ->
audit items `{tokens, spans, routing}` -> `corpus_audit_executor` (`load_text_only_model`, no vision tower).

## Image format (the env's contract)

A content block `{"type": "image", "data": "data:image/png;base64,..."}` in the env spec's `first_message` or in
a tool's answer blocks (native@1 already reads these: `reliquary_harness.native._block`). PNG/JPEG/WebP, sides
multiples of 32 within the processor's bounds (refused otherwise, so no resize and no drift), at most
`MAX_IMAGES` per episode. Images are part of the signed call records, so the validator rebuilds them from the
transcript, never from a miner.

## Changes

### A. Harness (reliquary-sandbox-client, `harness/`)

1. `qwen4.Qwen4Renderer._message`: an image part emits `<|vision_start|>` + N x `<|image_pad|>` +
   `<|vision_end|>` (Qwen4's encoder layout), N = (h/32)(w/32) from the image's own size; the renderer keeps
   the images in prompt order. Text-only messages render byte-identically.
2. The qwen4 family reads images (`vision=True`), so native@1 shows image blocks as images (today:
   `IMAGE_NOT_READ`). `bridge_to_next_turn` stays incremental with images (no `previous_multi_modal_data` refusal
   for this renderer: ids carry the expansion, images are a list).
3. Tests: ids against `Qwen4VLProcessor.apply_chat_template(tokenize=True)` + `__call__` expansion on fixed
   images; text conversations unchanged byte for byte.

Digest: the qwen4 module digest moves. Catalyst serves one native digest per family (`_served_digests`), so
orders pinned to the old digest would be refused -> add a previous-digest list for native families (B1).

### B. Catalyst

1. Harness pin bump (`pyproject.toml`, `sandbox/__init__.py` `SANDBOX_COMMIT` + compatible list,
   `Dockerfile.order-control`, `agentic/renderers.py` `MODULE_FAMILY_DIGESTS`) and a previous-digest list for
   native families in `agentic_swe._served_digests`.
2. `agentic_swe.NativeRenderers`: image pad id from the Qwen4 renderer.
3. Runner -> turn: each turn's images (rebuilt from the signed records, `native.episode_images`) reach
   `MarketGenerate`, which puts them on the `SampleJob` (`images`: data URIs, prompt order) and in `TurnRecord` /
   unsettled docs.
4. `tinker_market/jobs.SampleJob` + `lease_view` + persistence: `images`; lease sizing counts their bytes.
   A miner leases image jobs only if it announced the `images` capability.
5. Miner (`vllm_generation`): a Qwen4 engine started with `--images` loads the processor (tokenizer-compat dir
   + image processor), `limit_mm_per_prompt={"image": MAX_IMAGES}`; `add_group` passes collapsed pads +
   `multi_modal_data`. Without the flag: today's settings (text engines unchanged).
6. Audit: items carry `images` behind a new protocol tag (old executors never get them); the executor loads the
   full conditional model for a vision base (tower kept) and passes `vision_inputs` (`pixel_values`,
   `image_grid_thw`, `mm_token_type_ids`) for image items, one sequence per forward; `vision_inputs._vision_of`
   reads Qwen4's processor. Audit card image gets the processor.
7. Orders: `admin/service.order_episode` refuses an image env on a base without vision; `training.py`'s
   image refusals stay until D.

### C. envhub / platform

envhub `admin.py` vision refusal follows `family.vision` (no change once the family reads images); platform:
`vision` on the model entry and docs for the image block format.

### D. Managed agentic LoRA RL (after the eval milestone)

* Loop (`lora_rl/agentic_rl`, `lora_rl/image_inputs`): a prompt that shows images is a Tinker `ModelInput` of text
  chunks and one `ImageChunk` per placeholder run (`expected_tokens` = the run's length; WebP goes as PNG of the same
  pixels). Sample coalescing keys on each image's digest.
* Gateway (Miles `feat/qwen4-vision`, on `feat/qwen4-lora` + `feat/tinker-vision`): a vision gateway fills an image
  sample prompt's pad runs, sends its images to the miners (`SampleJob.images`) and registers each sample with the
  sha256 of the images its prompt showed; a datum matches a sample only when its own images there are the same. The
  pad id comes from the config's `image_token_id`.
* Trainer: `get_qwen3_8_next_mm_model_provider` builds Qwen4 with mRoPE (interleaved [11, 11, 10], positions equal
  to HF Qwen4's `get_rope_index`), the PLE hooks (n-grams hash the pad ids, as HF does) and the Qwen3.5 vision
  tower port (HF's Qwen4 and Qwen3.5 vision code is identical). Under mRoPE the QSA indexer reads one rotary row per
  packed token: a query its own, a compressed key its block's first token's, as HF Qwen4 rotates a key group.
* Orders: a managed order on an image env needs a harness family that reads images, a LoRA spec naming a vision
  provider (Qwen4) and `RELIQUARY_LORA_IMAGE_ORDERS=1`; it then asks its gateway for images (`--tinker-vision` and
  the provider). The RL auction (full Miles trainer) still refuses image envs. `renderer_qwen4` (single-turn
  registry envs) stays text only.

## Milestones

1. Harness renderer + tests (A), local.
2. Catalyst B1-B5 + unit tests; GPU gate: one miner + market on a pod, an image episode end to end.
3. B6 audit + GPU gate: honest image episodes pass draws and routing windows; a miner that ignores images fails.
4. Deploy (harness pin bump = fleet update: miners, validators, gateways), eval order on a visual env.
5. D (RL).

## Status (2026-12-24)

Done on branches (local commits, not pushed): A (reliquary-sandbox-client feat/qwen4-images 3490b0b), B1-B6
(feat/image-prompts), the audit env's torchvision, and an image variant of the phase 3 market e2e test.

GPU gate on the branches' code (3-turn image episodes, the miner's engine, the audit executor with the vision tower,
one part per turn with its own reveal): at T=1 every honest image turn passes (36/36, text 18/18) and a verifier
without the images refuses them (4/36 pass); a miner given other images fails 11/12 turns. Under the eval warp
(t 0.7, top_k 20, top_p 0.95) honest turns fail on far misses (the miner's token outside the auditor's top-k/top-p
support): image 11/36, text 3/18. Open before opening image evals:

1. Far misses at the support edge: tolerate a miss whose token sits at the auditor's support boundary, or draw image
   envs without top_k/top_p.
2. Routing: per-turn medians match text, single image turns reach 0.013-0.017 (text 0.006); the group window
   (16 sequences, 0.0030/0.0040) needs a measurement on image episodes.
3. Not done: the platform's vision flag and docs, deployment (harness pin = fleet update; miners start with
   --max-images, image audit cards with RELIQUARY_AUDIT_IMAGES=1, LoRA gateways on the Miles vision build with
   RELIQUARY_LORA_IMAGE_ORDERS=1).

D GPU gate (managed LoRA on Qwen4, the miner sampling image prompts through the market, the vision gateway checking
its tokens): honest image samples 16/16 admitted and paid, pooled match 0.990 (text 0.983); a datum with other image
bytes matches no sample; 3 training steps 48/48 at 0.986; routing window 0.00068, no strike.

<!-- PAI-SG-LINKS:BEGIN -->
## Project Links

- [Project Portal](https://statera-workshop.github.io/#repo-lm_dec_long_titans_mac)
- [Statera Workshop Portal](https://statera-workshop.github.io/)
<!-- PAI-SG-LINKS:END -->

# LM_Dec_Long_Titans_MAC

Titans_MAC - Long family, decoder-only byte-level language model, standardised in the Statera Working Group Language Model library.

## Status

- Verification level: **Runnable**
- Failure class: Implementation Unverified: overfit check not passed

## Provenance

- Source repository: (new) lucidrains/titans-pytorch
- Upstream / license: lucidrains/titans-pytorch (MIT)

## Differences from the source ([Unified] protocol)

- MemoryAsContextTransformer (titans-pytorch 0.4.22, last version for torch 2.5): segments 128, neural memory in layers 2 and 4, 4 persistent + 4 long-term memory tokens

All models share one protocol: 256-byte vocabulary, dim 512, 6 layers, 8 heads x 64, Adam 2e-4 with 200 warm-up steps, gradient clip 0.5, bf16 autocast (automatic fp32 fallback). Numbers rank structures under one budget on one GPU (RTX 3070 Ti 8 GB); they do not reproduce paper results.

## Results

- Parameters: 32.38 M
- Causality check: pass (largest change of earlier outputs 0.0e+00)
- Peak GPU memory at length 2048 (batch 1): train skipped after OOM, inference OOM
- Peak GPU memory at length 8192 (batch 1): train skipped after OOM, inference skipped after OOM

## Tests

- check: data counts, causality (no look-ahead, outputs use the current byte), parameters
- scaling: peak GPU memory and time vs length 512-8192
- overfit: memorise 4 x 256 bytes below 0.5 nats
- LM-02: enwik8 next-byte prediction (bits per byte)
- LM-05: long-horizon key-value recall with key-removed control (v3: distinct queries)
- LM-06: memory update - latest value vs stale value after a key is reassigned

## Run

```bash
pip install torch==2.5.1 einops numpy titans-pytorch==0.4.22
python run.py check titans
python run.py lm02 titans      # enwik8 is downloaded to data/ on first use
```

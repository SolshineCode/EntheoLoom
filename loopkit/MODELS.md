# Import-time AI models (cut-outs and depth)

Checked on 2026-12-06 against each model's official Hugging Face card (through the public API,
`https://huggingface.co/api/models/<repo>`, which returns the card's licence tag, gating, config and files) and
its official GitHub repository. No access token was used. The project may be used at paid shows, so only models
whose licence allows commercial use are allowed. Re-check the licence before adding or updating a model.

Weights are downloaded once, without a token, into `models/hub/` (ignored by git), pinned to the commit below, by
`loopkit/gpu.py`. Nothing is ever uploaded. None of the chosen models needs `trust_remote_code=True`: transformers
loads them with its own built-in classes, so no code from the hub runs.

## Chosen

| Use | Model | Licence (as stated) | Pinned commit | Size | Input | VRAM measured here (GTX 1650 Ti, 4 GB) |
|---|---|---|---|---|---|---|
| Image cut-outs | `facebook/sam2.1-hiera-small` (SAM 2.1) | card: `license: apache-2.0`; GitHub: "The SAM 2 model checkpoints, SAM 2 demo code ... and SAM 2 training code are licensed under Apache 2.0" | `ee5bba1d82bb8749febdf90f45e84b687142ba03` | 46.1M parameters, 184 MB | 1024 x 1024 (the picture is letterboxed into it) | about 0.45 GB peak in fp16 (no NaN seen); about 3 to 4 s per picture |
| Video cut-outs | the same SAM 2.1 checkpoint through transformers' `Sam2VideoModel` (mask propagation through the clip) | as above | as above | as above | 1024 x 1024 | 1.55 GB peak in fp16 (48 frames of 1280 x 720, features kept on the CPU); about 3 s per frame |
| Depth | `depth-anything/Depth-Anything-V2-Small-hf` | card: `license: apache-2.0`; GitHub README: Small is Apache-2.0, Base / Large / Giant are CC-BY-NC-4.0 | `5426e4f0f36572d16453bbda7a8389317b1bef99` | 24.8M parameters, 99 MB | 518 on the short side, multiples of 14 | 0.85 GB peak in fp32 with batches of 4; fp16 gave NaN on video frames on this card, so it falls back to fp32 automatically; about 0.4 s per frame all in |

URLs:
- https://huggingface.co/facebook/sam2.1-hiera-small and https://github.com/facebookresearch/sam2
- https://huggingface.co/depth-anything/Depth-Anything-V2-Small-hf and https://github.com/DepthAnything/Depth-Anything-V2

Why these:
- SAM 2.1 is the only strong, commercially licensed segmentation model that loads natively in the installed
  transformers (5.24) without downloaded code or a new package. It needs a prompt, so `loopkit/cutout.py` prompts
  it with a grid of points and picks the subject from the candidate masks (see that module). It is a segmenter,
  not a matting model: edges are soft (sigmoid of the mask logits) and refined with a guided filter, but very fine
  hair or feather detail is not recovered the way a true matting model would.
- The same checkpoint has a video mode in transformers (`Sam2VideoModel`), so video cut-outs need nothing new.
- Depth Anything V2 Small is Apache-2.0, small enough for a 4 GB card with room to spare, and native in
  transformers (`AutoModelForDepthEstimation`).

## Rejected

| Model | Licence found | Why not |
|---|---|---|
| BiRefNet, BiRefNet_lite, _lite-2K, -matting, _HR (`ZhengPeng7/*`) | MIT (card and GitHub) | Best candidate for image cut-outs, commercially usable, but its hub repo has an `auto_map` to custom code, so loading needs `trust_remote_code=True`, and that code imports `timm`, `kornia` and `einops`, which are not installed. Not enabled. See "To decide" below. |
| BRIA RMBG-1.4 (`briaai/RMBG-1.4`) | `license: other` (bria-rmbg-1.4): "available as a source-available model for non-commercial use"; "Commercial use is subject to a commercial agreement with BRIA" | Non-commercial without a paid licence; also needs `trust_remote_code`. |
| BRIA RMBG-2.0 (`briaai/RMBG-2.0`) | CC BY-NC 4.0, gated | Non-commercial; gated; custom code. |
| U2-Net, IS-Net / DIS (`xuebinqin/U-2-Net`, `xuebinqin/DIS`) | Apache-2.0 | Commercially fine, but not on the hub in a form transformers loads; weights are on Google Drive or as rembg ONNX files, which need `onnxruntime` (not installed) or vendored model code. Older and weaker than SAM 2.1 for general objects. |
| rembg (`danielgatis/rembg`) | MIT; its default model is now `bria-rmbg` (RMBG-2.0, CC BY-NC) | Needs `onnxruntime` and the rembg package; the default weights are non-commercial. |
| MODNet (`ZHKKKe/MODNet`) | Apache-2.0 | Portrait (people) matting only, so useless for a statue or an eagle; needs repo code. |
| InSPyReNet / transparent-background (`plemeri/*`) | MIT | Needs its own package plus `timm` / `kornia` and other dependencies, with weights from outside the hub. |
| Robust Video Matting (`PeterL1n/RobustVideoMatting`) | GPL-3.0 | People only; needs repo code; copyleft. |
| ViTMatte (`hustvl/vitmatte-small-composition-1k`) | card apache-2.0, GitHub MIT | Native in transformers, but trained on Composition-1k, which is built from Adobe's Deep Image Matting data, distributed for non-commercial research (this last point is from memory, not stated on the card). Risky for paid use, so it is not used for edge refinement. |
| SAM 3 (`facebook/sam3`) | custom "SAM License" | Gated behind a form with personal details (no token may be used); 3.4 GB, too big for this card. |
| Depth Anything V2 Base / Large | CC-BY-NC-4.0 | Non-commercial. |
| Video Depth Anything Small (`depth-anything/Video-Depth-Anything-Small`) | Apache-2.0 (Large is CC-BY-NC-4.0) | Commercially fine and made for flicker-free video depth, but no transformers support: needs the GitHub code. A good upgrade later (see below). |
| MiDaS / DPT (`Intel/dpt-hybrid-midas`, `Intel/dpt-large`, `Intel/dpt-swinv2-tiny-256`) | apache-2.0 (swinv2-tiny: mit) | Allowed and native, but older and less accurate than Depth Anything V2 Small; dpt-large (1.3 GB) is heavier. Kept as a fallback. |
| ZoeDepth (`Intel/zoedepth-nyu-kitti`) | MIT | Allowed and native, metric depth tuned for indoor / driving photos, 1.4 GB; no gain for stylised art. |
| Marigold (`prs-eth/marigold-depth-v1-1`) | weights CreativeML Open RAIL++-M, code Apache-2.0 | Diffusion model: needs `diffusers` (not installed), about 1.7 GB in fp16, and seconds per frame. |
| Apple DepthPro (`apple/DepthPro-hf`) | Apple custom licence (`apple-amlr`) | Not an open licence; 1.9 GB at 1536 px is too heavy for this card. |
| Distill-Any-Depth (`xingyang1/Distill-Any-Depth`) | apache-2.0 | Not checked for transformers support; a possible later comparison. |

## To decide (needs the owner)

- **BiRefNet for better image cut-outs.** It would need `pip install timm kornia einops` and either
  `trust_remote_code=True` or a reviewed copy of its MIT model code kept in this project. Neither was done.
- **Video Depth Anything Small for steadier video depth.** It would need its GitHub code (Apache-2.0) kept in the
  project, plus probably `einops`. Not done; the current depth path reduces flicker with temporal filtering instead
  (see `loopkit/depth.py`).

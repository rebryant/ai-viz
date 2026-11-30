#!/usr/bin/env python3
"""
Render the frames for the Diffusion visualization (apps/diffusion.html).

For each prompt this runs Stable Diffusion step by step and saves, for every step,
  noisy_NN.jpg  the image as it currently is (step 0 = pure random noise), and
  pred_NN.jpg   the model's guess at that step of what the finished image will be.
It also writes manifest.json for the prompt and updates apps/diffusion/index.json, which
the web page reads.

Setup (once):
    python3 -m venv ~/venvs/diffusion && source ~/venvs/diffusion/bin/activate
    pip install torch diffusers transformers accelerate pillow

Use (from the repo's top folder):
    python3 render_diffusion.py "a watercolor painting of a lighthouse at sunset"
    python3 render_diffusion.py --seed 7 --steps 40 "an astronaut riding a horse, oil painting"
    python3 render_diffusion.py --prompts-file prompts.txt          # one prompt per line

The first run downloads the model (about 4 GB) into the Hugging Face cache.
On Apple silicon it runs on the GPU (MPS); 30 steps take roughly half a minute to a minute.
"""
import argparse, json, re, sys, time, warnings
from pathlib import Path

import torch
from PIL import Image


def pick_device(name):
    if name != "auto":
        return name
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def slugify(text, seed):
    s = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:48].strip("-")
    return f"{s or 'prompt'}-{seed}"


def to_pil(t, size):
    """[-1, 1] image tensor (1, 3, H, W) -> PIL image, resized to `size` if needed."""
    t = t[0].detach().float().cpu()
    if torch.isnan(t).any():
        raise FloatingPointError("the decoder produced NaN values")
    arr = ((t.clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8).permute(1, 2, 0).numpy()
    im = Image.fromarray(arr)
    return im if im.width == size else im.resize((size, size), Image.LANCZOS)


def build_pipeline(model, device, dtype):
    from diffusers import DDIMScheduler, StableDiffusionPipeline
    # Newer diffusers renamed torch_dtype to dtype; the old name still works, so hide the reminder.
    warnings.filterwarnings("ignore", message=".*torch_dtype.*deprecated", category=FutureWarning)
    pipe = StableDiffusionPipeline.from_pretrained(model, torch_dtype=dtype, safety_checker=None,
                                                   requires_safety_checker=False)
    pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
    pipe = pipe.to(device)
    pipe.set_progress_bar_config(disable=True)
    return pipe


@torch.no_grad()
def render(pipe, prompt, *, seed, steps, guidance, size, out_size, quality, out_dir, negative=None):
    device = pipe.device
    unet, vae, sched = pipe.unet, pipe.vae, pipe.scheduler
    dtype = unet.dtype
    cond, uncond = pipe.encode_prompt(prompt, device, 1, True, negative_prompt=negative)
    embeds = torch.cat([uncond, cond])

    sched.set_timesteps(steps, device=device)
    gen = torch.Generator("cpu").manual_seed(seed)
    latents = torch.randn((1, unet.config.in_channels, size // 8, size // 8), generator=gen, dtype=torch.float32)
    latents = (latents * sched.init_noise_sigma).to(device=device, dtype=dtype)

    def decode(lat):
        return to_pil(vae.decode(lat / vae.config.scaling_factor, return_dict=False)[0], out_size)

    out_dir.mkdir(parents=True, exist_ok=True)
    decode(latents).save(out_dir / "noisy_00.jpg", quality=quality)
    timesteps = []
    for i, t in enumerate(sched.timesteps):
        x = sched.scale_model_input(torch.cat([latents] * 2), t)
        eps = unet(x, t, encoder_hidden_states=embeds, return_dict=False)[0]
        eps_u, eps_c = eps.chunk(2)
        eps = eps_u + guidance * (eps_c - eps_u)
        step = sched.step(eps, t, latents)
        latents = step.prev_sample
        decode(step.pred_original_sample).save(out_dir / f"pred_{i + 1:02d}.jpg", quality=quality)
        decode(latents).save(out_dir / f"noisy_{i + 1:02d}.jpg", quality=quality)
        timesteps.append(int(t))
        print(f"\r  step {i + 1}/{steps}", end="", flush=True)
    print()
    return timesteps


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("prompts", nargs="*", help="text prompts")
    ap.add_argument("--prompts-file", help="file with one prompt per line")
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--guidance", type=float, default=7.5, help="classifier-free guidance scale")
    ap.add_argument("--negative", default=None, help="negative prompt")
    ap.add_argument("--size", type=int, default=512, help="generation size (multiple of 8)")
    ap.add_argument("--out-size", type=int, default=384, help="size of the saved JPEG frames")
    ap.add_argument("--quality", type=int, default=82, help="JPEG quality")
    ap.add_argument("--model", default="stable-diffusion-v1-5/stable-diffusion-v1-5")
    ap.add_argument("--device", default="auto", help="auto, mps, cuda or cpu")
    ap.add_argument("--fp32", action="store_true", help="use 32-bit floats (slower; try this if images come out black)")
    ap.add_argument("--out", default="apps/diffusion", help="output folder (the web page reads apps/diffusion)")
    args = ap.parse_args()

    prompts = list(args.prompts)
    if args.prompts_file:
        prompts += [l.strip() for l in Path(args.prompts_file).read_text().splitlines() if l.strip()]
    if not prompts:
        ap.error("give at least one prompt")

    device = pick_device(args.device)
    dtype = torch.float32 if (args.fp32 or device == "cpu") else torch.float16
    print(f"Loading {args.model} on {device} ({'fp32' if dtype == torch.float32 else 'fp16'})…")
    pipe = build_pipeline(args.model, device, dtype)

    root = Path(args.out)
    index_path = root / "index.json"
    index = json.loads(index_path.read_text()) if index_path.exists() else {"items": []}

    for prompt in prompts:
        slug = slugify(prompt, args.seed)
        print(f"“{prompt}” → {root / slug}")
        t0 = time.time()
        try:
            ts = render(pipe, prompt, seed=args.seed, steps=args.steps, guidance=args.guidance, size=args.size,
                        out_size=args.out_size, quality=args.quality, out_dir=root / slug, negative=args.negative)
        except FloatingPointError as e:
            sys.exit(f"  Failed: {e}. Run again with --fp32.")
        manifest = {"prompt": prompt, "seed": args.seed, "steps": args.steps, "guidance": args.guidance,
                    "model": args.model, "scheduler": "DDIM", "size": args.size, "timesteps": ts,
                    "frames": {"noisy": [f"noisy_{i:02d}.jpg" for i in range(args.steps + 1)],
                               "pred": [None] + [f"pred_{i:02d}.jpg" for i in range(1, args.steps + 1)]}}
        (root / slug / "manifest.json").write_text(json.dumps(manifest, indent=1))
        index["items"] = [it for it in index["items"] if it["dir"] != slug]
        index["items"].append({"dir": slug, "prompt": prompt, "seed": args.seed, "steps": args.steps})
        index_path.write_text(json.dumps(index, indent=1))
        print(f"  done in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()

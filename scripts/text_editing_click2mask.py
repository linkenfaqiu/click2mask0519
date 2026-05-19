import random
from datetime import datetime
import os
import gc
import numpy as np
from PIL import Image
import cv2
from diffusers import DDIMScheduler, StableDiffusionPipeline
from pytorch_lightning import seed_everything
import torch
from scipy.ndimage import gaussian_filter
import sys
sys.path.append("./scripts")
from dyn_mask import DynMask, get_surround
from arguments import parse_args
from clicker import ClickCreate, ClickDraw
from augmentations import ImageAugmentations
from constants import Const, N

from vis_mask_evolution import make_row, stack_rows

def latent_to_uint8(vae, latent):
    """
    latent: torch.Tensor [B,C,H,W] in SD latent scale (0.18215 already applied)
    return: uint8 HWC (take first in batch)
    """
    x = (1.0 / 0.18215) * latent
    img = vae.decode(x).sample  # [-1,1], BCHW
    img = (img / 2 + 0.5).clamp(0, 1)
    img = img[0].detach().cpu().permute(1, 2, 0).numpy()
    return (img * 255).round().astype(np.uint8)

def latentmask_to_512_uint8(latent_mask, size=(512, 512)):
    """
    latent_mask: torch.Tensor, usually [B,1,h,w] or [B,C,h,w]
    return: uint8 mask (H,W) values {0,255}
    """
    m = latent_mask[0].detach().float().cpu()  # take first batch
    if m.ndim == 3:  # [C,h,w]
        m = m[0]     # take first channel
    m = m.numpy()
    m = cv2.resize(m, size, interpolation=cv2.INTER_NEAREST)
    m = (m > 0.5).astype(np.uint8) * 255
    return m

def draw_contour_on_image(img_uint8, mask512_uint8, color=(255, 0, 255), thickness=3):
    """
    img_uint8: HWC RGB
    mask512_uint8: HW {0,255}
    return: HWC RGB with contour
    """
    out = img_uint8.copy()
    cnts, _ = cv2.findContours(mask512_uint8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(out, cnts, -1, color, thickness)
    return out

def _build_evo_cfg(stage, save_pcts, total_all_steps, blending_percentage, enabled=True):
    save_pcts = sorted(set(int(pct) for pct in save_pcts))
    return {
        "enabled": enabled,
        "stage": stage,
        "save_pcts_set": set(save_pcts),
        "saved_pcts": set(),
        "frames": [],
        "total_all_steps": total_all_steps,
        "blend_offset_steps": int(total_all_steps * blending_percentage),
    }


def _to_pil_uint8(img_uint8):
    return Image.fromarray(img_uint8)


def read_image(image: Image.Image, device, dest_size):
    image = image.convert("RGB")
    image = image.resize(dest_size, Image.LANCZOS) if dest_size != image.size else image
    image = np.array(image)
    image = image.astype(np.float32) / 255.0
    image = image[None].transpose(0, 3, 1, 2)
    image = torch.from_numpy(image).to(device)
    image = image * 2.0 - 1.0
    return image


class Click2Mask:
    def __init__(self):
        self.args = parse_args()
        self.device = torch.device(f"cuda:{self.args.gpu_id}")
        self.load_models()

    def load_models(self):
        pipe = StableDiffusionPipeline.from_pretrained(
            self.args.model_path, torch_dtype=torch.float16, local_files_only=True
        )
        self.vae = pipe.vae.to(self.device)
        self.tokenizer = pipe.tokenizer
        self.text_encoder = pipe.text_encoder.to(self.device)
        self.unet = pipe.unet.to(self.device)
        self.scheduler = DDIMScheduler(
            beta_start=0.00085,
            beta_end=0.012,
            beta_schedule="scaled_linear",
            clip_sample=False,
            set_alpha_to_one=False,
        )

    @torch.enable_grad()
    def blended_latent_diffusion(
        self,
        dyn_mask,
        create_dyn_mask,
        seed,
        original_rand_latents,
        scheduler,
        blending_percentage,
        total_steps,
        source_latents,
        text_embeddings,
        guidance_scale,
        dyn_start_step_i=None,
        dyn_cond_stop_step_i=None,
        dyn_final_stop_step_i=None,
        max_area_ratio_for_dilation=None,
        last_step_threshed_latent_mask=None,
        rerun_return_during_step_i=None,
        evo_cfg=None,
    ):

        seed_everything(seed)
        use_plain_dilation_from_latent_mask = not create_dyn_mask
        blending_steps_t = scheduler.timesteps[
            int(len(scheduler.timesteps) * blending_percentage) :
        ]
        latents = original_rand_latents

        if create_dyn_mask:
            update_steps = list(range(dyn_start_step_i, dyn_cond_stop_step_i + 1))
            update_steps = [u for u in update_steps if 0 != u < len(blending_steps_t)]
            first_update_step, orig_last_update_step = update_steps[0], update_steps[-1]
            best_step_i = orig_last_update_step

        if last_step_threshed_latent_mask is not None:
            latent_mask = last_step_threshed_latent_mask

        for step_i, t in enumerate(blending_steps_t):
            # expand the latents if we are doing classifier-free guidance to avoid doing two forward passes.
            latent_model_input = torch.cat([latents] * 2)

            latent_model_input = scheduler.scale_model_input(
                latent_model_input, timestep=t
            )

            # predict the noise residual
            with torch.no_grad():
                noise_pred = self.unet(
                    latent_model_input, t, encoder_hidden_states=text_embeddings
                ).sample

            # perform guidance
            noise_pred_uncond, noise_pred_text = noise_pred.chunk(2)
            noise_pred = noise_pred_uncond + guidance_scale * (
                noise_pred_text - noise_pred_uncond
            )

            # latent_pred_z0 = scheduler.step(noise_pred, t, latents).pred_original_sample
            # compute the previous noisy sample x_t -> x_t-1
            # latents = scheduler.step(noise_pred, t, latents).prev_sample
            
            step_out = scheduler.step(noise_pred, t, latents)
            latent_pred_z0 = step_out.pred_original_sample
            latents = step_out.prev_sample


            if rerun_return_during_step_i == step_i:
                return latents, latent_mask

            # dilation for rerun + final runs
            elif use_plain_dilation_from_latent_mask:
                latent_mask = dyn_mask.get_plain_dilated_latent_mask(
                    last_step_latent_mask=last_step_threshed_latent_mask,
                    step_i=step_i,
                    total_steps=total_steps,
                    max_area_ratio_for_dilation=max_area_ratio_for_dilation,
                    rerun_dyn_start_step_i=None
                    if not rerun_return_during_step_i
                    else dyn_start_step_i,
                )

            # mask evolution
            elif create_dyn_mask:
                if step_i in update_steps:
                    latent_mask = dyn_mask.evolve_mask(
                        step_i=step_i,
                        decoder=self.vae.decode,
                        latent_pred_z0=latent_pred_z0,
                        source_latents=source_latents,
                        return_only=N.LATENT_MASK,
                    )
                    # Rerun
                    latents, _ = self.blended_latent_diffusion(
                        dyn_mask,
                        create_dyn_mask=False,
                        seed=seed,
                        original_rand_latents=original_rand_latents,
                        scheduler=scheduler,
                        blending_percentage=blending_percentage,
                        total_steps=total_steps,
                        source_latents=source_latents,
                        text_embeddings=text_embeddings,
                        guidance_scale=guidance_scale,
                        dyn_start_step_i=dyn_start_step_i,
                        max_area_ratio_for_dilation=Const.RERUN_MAX_AREA_RATIO_FOR_DILATION,
                        last_step_threshed_latent_mask=latent_mask,
                        rerun_return_during_step_i=step_i,
                    )
                elif step_i < first_update_step:  # initial dilation
                    latent_mask = dyn_mask.set_cur_masks(
                        step_i=step_i, return_only=N.LATENT_MASK
                    )


            if evo_cfg is not None and evo_cfg.get("enabled", False):
                total_all = evo_cfg["total_all_steps"]
                offset = evo_cfg["blend_offset_steps"]
                global_i = offset + step_i
                pct = int(round(100 * global_i / max(total_all - 1, 1)))

                if pct in evo_cfg["save_pcts_set"] and pct not in evo_cfg["saved_pcts"]:
                    img_uint8 = latent_to_uint8(self.vae, latent_pred_z0)
                    m512 = latentmask_to_512_uint8(latent_mask, size=(Const.W, Const.H))
                    img_uint8 = draw_contour_on_image(
                        img_uint8, m512, color=(255, 0, 255), thickness=3
                    )

                    area_ratio = float(latent_mask.float().mean().item())
                    subtitle = f"area={area_ratio:.3f}"
                    if create_dyn_mask and (step_i - 1) in dyn_mask.closs_hist:
                        clip_loss = dyn_mask.closs_hist[step_i - 1]
                        if torch.is_tensor(clip_loss):
                            clip_loss = float(clip_loss.detach().float().cpu().item())
                        else:
                            clip_loss = float(clip_loss)
                        subtitle += f" | loss={clip_loss:.4f}"

                    evo_cfg["frames"].append(
                        {
                            "pct": pct,
                            "img": img_uint8,
                            "title": f"{evo_cfg['stage']} {pct}%",
                            "subtitle": subtitle,
                        }
                    )
                    evo_cfg["saved_pcts"].add(pct)

            # Blending
            noise_source_latents = scheduler.add_noise(
                source_latents, torch.randn_like(latents), t
            )
            latents = latents * latent_mask + noise_source_latents * (1 - latent_mask)

            if create_dyn_mask:
                if step_i >= orig_last_update_step:
                    dyn_mask.make_cached_masks_clones(name=step_i)
                    dyn_mask.latents_hist[step_i] = latents
                    dyn_mask.latent_masks_hist[step_i] = latent_mask

                    if step_i >= orig_last_update_step + 2:
                        step_prev1_better = (
                            dyn_mask.closs_hist[step_i - 1]
                            < dyn_mask.closs_hist[step_i - 2]
                        )
                        if step_prev1_better:
                            best_step_i = step_i - 1
                        if (not step_prev1_better) or (step_i > dyn_final_stop_step_i):
                            # we need an extra step to calculate clip loss for last evolved mask
                            latents = dyn_mask.latents_hist[best_step_i]
                            latent_mask = dyn_mask.latent_masks_hist[best_step_i]
                            dyn_mask.set_masks_from_cached_masks_clones(
                                name=best_step_i
                            )
                            break
                    update_steps.append(step_i + 1)

        return latents, latent_mask

    @torch.no_grad()
    def edit_image(
        self,
        image_pil,
        click_pil,
        prompts,
        height,
        width,
        num_inference_steps,
        num_static_inference_steps,
        guidance_scale,
        seed,
        blending_percentage,
        save_tag=None,
    ):
        generator = torch.manual_seed(seed)
        batch_size = len(prompts)

        self.scheduler.set_timesteps(num_inference_steps)

        image_pil = image_pil.resize((height, width), Image.LANCZOS)
        image_np = np.array(image_pil)[:, :, :3]
        source_latents = self._image2latent(image_np)

        init_image_tensor = read_image(
            image=image_pil, device=self.device, dest_size=(height, width)
        )

        total_steps = num_inference_steps - int(
            len(self.scheduler.timesteps) * blending_percentage
        )
        dyn_mask = DynMask(
            click_pil, self.args, init_image_tensor, self.device, total_steps
        )

        text_input = self.tokenizer(
            prompts,
            padding="max_length",
            max_length=self.tokenizer.model_max_length,
            truncation=True,
            return_tensors="pt",
        )
        text_embeddings = self.text_encoder(text_input.input_ids.to(self.device))[0]

        max_length = text_input.input_ids.shape[-1]
        uncond_input = self.tokenizer(
            [""] * batch_size,
            padding="max_length",
            max_length=max_length,
            return_tensors="pt",
        )
        uncond_embeddings = self.text_encoder(uncond_input.input_ids.to(self.device))[0]
        text_embeddings = torch.cat([uncond_embeddings, text_embeddings])

        latents = torch.randn(
            (batch_size, self.unet.config.in_channels, height // 8, width // 8),
            generator=generator,
        )
        latents = latents.to(self.device).half()

        original_rand_latents = latents

        dyn_start_step_i = (
            Const.DYN_START
            if Const.DYN_START > 1
            else round(Const.DYN_START * total_steps)
        )
        dyn_cond_stop_step_i = (
            Const.DYN_COND_STOP
            if Const.DYN_COND_STOP > 1
            else round(Const.DYN_COND_STOP * total_steps)
        )
        dyn_final_stop_step_i = (
            Const.DYN_FINAL_STOP
            if Const.DYN_FINAL_STOP > 1
            else round(Const.DYN_FINAL_STOP * total_steps)
        )
        
        vis_dynamic_pcts = sorted(
            set(Const.VIS_DYNAMIC_PCTS_COARSE + Const.VIS_DYNAMIC_PCTS_FINE)
        )
        vis_final_pcts = sorted(set(Const.VIS_FINAL_PCTS))
        evo_cfg_dyn = _build_evo_cfg(
            stage="Dyn",
            save_pcts=vis_dynamic_pcts,
            total_all_steps=len(self.scheduler.timesteps),
            blending_percentage=blending_percentage,
            enabled=Const.VIS_ENABLE,
        )
        evo_cfg_final = _build_evo_cfg(
            stage="Final",
            save_pcts=vis_final_pcts,
            total_all_steps=len(self.scheduler.timesteps),
            blending_percentage=blending_percentage,
            enabled=Const.VIS_ENABLE,
        )

        input_img_uint8 = np.array(
            image_pil.resize((Const.W, Const.H), Image.LANCZOS)
        )[:, :, :3]
        click_mask_512 = (
            np.array(click_pil.convert("L").resize((Const.W, Const.H), Image.NEAREST))
            > 125
        ).astype(np.uint8) * 255
        click_overlay_uint8 = draw_contour_on_image(
            input_img_uint8, click_mask_512, color=(255, 255, 0), thickness=3
        )

        init_latent_mask = dyn_mask.get_curr_masks(return_only=N.LATENT_MASK)
        init_mask_512 = latentmask_to_512_uint8(init_latent_mask, size=(Const.W, Const.H))
        init_overlay_uint8 = draw_contour_on_image(
            input_img_uint8, init_mask_512, color=(0, 200, 255), thickness=3
        )

        self.blended_latent_diffusion(
            dyn_mask=dyn_mask,
            create_dyn_mask=True,
            seed=seed,
            original_rand_latents=original_rand_latents,
            scheduler=self.scheduler,
            blending_percentage=blending_percentage,
            total_steps=total_steps,
            source_latents=source_latents,
            text_embeddings=text_embeddings,
            guidance_scale=guidance_scale,
            dyn_start_step_i=dyn_start_step_i,
            dyn_cond_stop_step_i=dyn_cond_stop_step_i,
            dyn_final_stop_step_i=dyn_final_stop_step_i,
            evo_cfg=evo_cfg_dyn,
        )

        # Final run
        self.static_scheduler = DDIMScheduler(
            beta_start=0.00085,
            beta_end=0.012,
            beta_schedule="scaled_linear",
            clip_sample=False,
            set_alpha_to_one=False,
        )
        self.static_scheduler.set_timesteps(num_static_inference_steps)
        total_static_steps = num_static_inference_steps - int(
            len(self.static_scheduler.timesteps) * blending_percentage
        )
        latents_list = []
        latent_masks_list = []
        seeds_list = []

        seeds_to_run = random.sample(range(1, Const.MAX_SEED), Const.N_OUTS_FOR_DYN_MASK - 1)
        print(f"running output (from {Const.N_OUTS_FOR_DYN_MASK}): ", end="")
        for out_i in range(Const.N_OUTS_FOR_DYN_MASK):
            print(f"{out_i + 1}", end="... ")
            orig_l = original_rand_latents
            seed_i = seed
            if out_i > 0:
                seed_i = seeds_to_run[out_i - 1]
                orig_l = torch.randn(
                    (batch_size, self.unet.config.in_channels, height // 8, width // 8),
                    generator=torch.manual_seed(seed_i),
                )
                orig_l = orig_l.to(self.device).half()
            run_evo_cfg = evo_cfg_final if out_i == 0 else None
            latents, latent_mask = self.blended_latent_diffusion(
                dyn_mask=dyn_mask,
                create_dyn_mask=False,
                seed=seed_i,
                original_rand_latents=orig_l,
                scheduler=self.static_scheduler if out_i > 0 else self.scheduler,
                blending_percentage=blending_percentage,
                total_steps=total_static_steps if out_i > 0 else total_steps,
                source_latents=source_latents,
                text_embeddings=text_embeddings,
                guidance_scale=guidance_scale,
                max_area_ratio_for_dilation=Const.MAX_AREA_RATIO_FOR_DILATION,
                last_step_threshed_latent_mask=dyn_mask.get_curr_masks(
                    return_only=N.LATENT_MASK
                ),
                evo_cfg=run_evo_cfg,
            )
            latents_list.append(latents)
            latent_masks_list.append(latent_mask)
            seeds_list.append(seed_i)

        print("scoring...")
        results = self.score_and_arrange_results(
            dyn_mask=dyn_mask,
            latents_list=latents_list,
            latent_masks_list=latent_masks_list,
            n_runs=Const.N_RUNS_ON_SCORES,
            aug_num=Const.N_AUGS_ON_SCORES,
            alpha_mask_dilation_on_512=Const.ALPHA_MASK_DILATION_ON_512,
        )
        best = max(results, key=lambda r: r["dist"])
        best_img = best["im"]
        best_img = (best_img / 2 + 0.5).clamp(0, 1)
        best_img = best_img[0].detach().cpu().permute(1, 2, 0).numpy()
        best_img = (best_img * 255).round().astype(np.uint8)

        dyn_frames = sorted(evo_cfg_dyn["frames"], key=lambda x: x["pct"])
        final_frames = sorted(evo_cfg_final["frames"], key=lambda x: x["pct"])

        row1_images = [
            _to_pil_uint8(input_img_uint8),
            _to_pil_uint8(click_overlay_uint8),
            _to_pil_uint8(init_overlay_uint8),
        ] + [_to_pil_uint8(f["img"]) for f in dyn_frames]
        row1_titles = ["Input", "Click cue", "Init mask"] + [f["title"] for f in dyn_frames]
        row1_subtitles = ["", "point prior", "latent@64x64"] + [f["subtitle"] for f in dyn_frames]
        row1 = make_row(row1_images, titles=row1_titles, subtitles=row1_subtitles)

        row2_images = [_to_pil_uint8(f["img"]) for f in final_frames]
        row2_titles = [f["title"] for f in final_frames]
        row2_subtitles = [f["subtitle"] for f in final_frames]

        row2_images.append(_to_pil_uint8(best_img))
        row2_titles.append("Output(best)")
        row2_subtitles.append(f"score={best['dist']:.4f}")

        topk_results = sorted(results, key=lambda k: k["dist"], reverse=True)[
            : max(1, Const.VIS_TOPK_RESULTS)
        ]
        for rank_i, res in enumerate(topk_results[1:], start=2):
            rank_img = (res["im"] / 2 + 0.5).clamp(0, 1)
            rank_img = rank_img[0].detach().cpu().permute(1, 2, 0).numpy()
            rank_img = (rank_img * 255).round().astype(np.uint8)
            row2_images.append(_to_pil_uint8(rank_img))
            row2_titles.append(f"Rank {rank_i}")
            row2_subtitles.append(f"score={res['dist']:.4f}")

        row2 = make_row(row2_images, titles=row2_titles, subtitles=row2_subtitles)

        timeline = stack_rows(
            [row1, row2],
            headers=["Dynamic Mask Evolution", "Final Run And Ranking"],
        )

        os.makedirs(self.args.output_dir, exist_ok=True)
        save_tag = save_tag or datetime.utcnow().strftime("%Y%m%d_%H%M%S_%f")
        save_path = os.path.join(
            self.args.output_dir,
            f"mask_evolution_seed{seed}_{save_tag}.png",
        )
        timeline.save(save_path)
        print(f"[Saved] mask evolution figure: {save_path}")
        return results

    @torch.no_grad()
    def _image2latent(self, image):
        image = torch.from_numpy(image).float() / 127.5 - 1
        image = image.permute(2, 0, 1).unsqueeze(0).to(self.device)
        image = image.half()
        latents = self.vae.encode(image)["latent_dist"].mean
        latents = latents * 0.18215

        return latents

    def back_preserve_with_gauss(self, decoded_img, latent_mask, dyn_mask):
        upsampled_mask = latent_mask.cpu().numpy().squeeze()
        upsampled_mask = cv2.resize(
            upsampled_mask.squeeze().astype(np.float32),
            dyn_mask.decoded_size,
            Image.LANCZOS,
        )
        upsampled_mask = upsampled_mask > 0.5
        g_mask = gaussian_filter(
            upsampled_mask.astype(float), sigma=Const.BACK_PRES_SIGMA
        )
        g_mask = torch.from_numpy(g_mask).half().to(self.device)
        g_mask = (g_mask * Const.BACK_PRES_SCALE).clip(0, 1)
        g_mask[upsampled_mask > 0.5] = 1
        blended = decoded_img * g_mask + dyn_mask.init_image * (1 - g_mask)

        return blended

    def score_and_arrange_results(
        self,
        dyn_mask,
        latents_list,
        latent_masks_list,
        n_runs,
        aug_num,
        alpha_mask_dilation_on_512,
    ):
        results = []
        raw_d_prompt = np.zeros((n_runs, len(latents_list)))

        for i, (latents, latent_mask) in enumerate(
            zip(latents_list, latent_masks_list)
        ):
            latents = 1 / 0.18215 * latents
            with torch.no_grad():
                img = self.vae.decode(latents).sample
            img = self.back_preserve_with_gauss(img, latent_mask, dyn_mask)
            results.append({"im": img, "latent_mask": latent_mask})

            alpha_mask = get_surround(
                latent_mask,
                alpha_mask_dilation_on_512 * (latent_mask.shape[-1] / 512.0),
                self.device,
            )
            if aug_num is not None:
                image_augmentations = ImageAugmentations(
                    self.args.alpha_clip_scale, aug_num
                )
            else:
                image_augmentations = None
            for run_i in range(n_runs):
                raw_d_prompt[run_i][i] = dyn_mask.alpha_clip_loss(
                    img,
                    alpha_mask,
                    dyn_mask.text_features,
                    image_augmentations=image_augmentations,
                    augs_with_orig=(run_i == 0),
                    return_as_similarity=True,
                )

        raw_d_prompt = raw_d_prompt.mean(axis=0)
        for i, res in enumerate(results):
            res["dist"] = float(raw_d_prompt[i])

        return results


def click2mask_app(
    prompt: str,
    image_pil: Image.Image,
    point512: np.ndarray,
    init_potential_size_scale: float = 1.0,
    cache_dir: str = "/tmp/click2mask_gradio_cache",
):
    c2m = Click2Mask()
    c2m.args.prompt = prompt
    c2m.args.init_potential_size_scale = float(init_potential_size_scale)
    results = []
    run_tag = datetime.utcnow().strftime("%Y%m%d_%H%M%S_%f")

    orig_output_dir = c2m.args.output_dir
    c2m.args.output_dir = cache_dir
    os.makedirs(c2m.args.output_dir, exist_ok=True)

    evolution_paths = []

    for mask_i in range(c2m.args.n_masks):
        print(f"\nEvolving mask {mask_i + 1}...")
        seed = (
            c2m.args.seed
            if (c2m.args.seed and mask_i == 0)
            else random.sample(range(1, Const.MAX_SEED), 1)[0]
        )
        seed_everything(seed)

        click_draw = ClickDraw()
        click_pil, _ = click_draw(image_pil, point512=point512)

        save_tag = f"app_{run_tag}_mask{mask_i + 1}"
        mask_i_results = c2m.edit_image(
            image_pil=image_pil,
            click_pil=click_pil,
            prompts=[c2m.args.prompt] * Const.BATCH_SIZE,
            height=Const.H,
            width=Const.W,
            num_inference_steps=Const.NUM_INFERENCE_STEPS,
            num_static_inference_steps=Const.NUM_STATIC_INFERENCE_STEPS,
            guidance_scale=Const.GUIDANCE_SCALE,
            seed=seed,
            blending_percentage=Const.BLENDING_START_PERCENTAGE,
            save_tag=save_tag,
        )

        evo_path = os.path.join(c2m.args.output_dir, f"mask_evolution_seed{seed}_{save_tag}.png")
        if os.path.exists(evo_path):
            evolution_paths.append(evo_path)
        results += mask_i_results

    sorted_results = sorted(results, key=lambda k: k["dist"], reverse=True)
    best_res = sorted_results[0]

    out_img = best_res["im"]
    out_img = (out_img / 2 + 0.5).clamp(0, 1)
    out_img = out_img.detach().cpu().permute(0, 2, 3, 1).numpy().squeeze()
    out_img = (out_img * 255).round().astype(np.uint8)

    out_mask = latentmask_to_512_uint8(best_res["latent_mask"], size=(Const.W, Const.H))

    cache_mask_path = os.path.join(c2m.args.output_dir, f"app_mask_{run_tag}.png")
    Image.fromarray(out_mask).save(cache_mask_path)

    c2m.args.output_dir = orig_output_dir

    artifacts = {
        "run_tag": run_tag,
        "cache_mask_path": cache_mask_path,
        "cache_evolution_paths": evolution_paths,
    }

    torch.cuda.empty_cache()
    gc.collect()
    print(f"\nCompleted.")

    return out_img, out_mask, artifacts


if __name__ == "__main__":
    c2m = Click2Mask()

    img_dir = os.path.dirname(c2m.args.image_path)
    img_name = os.path.basename(os.path.normpath(c2m.args.image_path))
    img_base_name = os.path.splitext(img_name)[0]
    results = []

    for mask_i in range(c2m.args.n_masks):
        print(f"\nEvolving mask {mask_i + 1}...")
        seed = (
            c2m.args.seed
            if (c2m.args.seed and mask_i == 0)
            else random.sample(range(1, Const.MAX_SEED), 1)[0]
        )
        seed_everything(seed)

        click_ext = [
            ext
            for ext in ("jpg", "JPG", "JPEG", "jpeg", "png", "PNG")
            if os.path.exists(os.path.join(img_dir, f"{img_base_name}_click.{ext}"))
        ]
        if (not click_ext) or (mask_i == 0 and c2m.args.refresh_click):
            click_create = ClickCreate()
            c2m.args.click_path = click_create(
                c2m.args.image_path, os.path.join(img_dir, f"{img_base_name}_click.jpg")
            )
        else:
            c2m.args.click_path = os.path.join(
                img_dir, f"{img_base_name}_click.{click_ext[0]}"
            )

        mask_i_results = c2m.edit_image(
            image_pil=Image.open(c2m.args.image_path),
            click_pil=Image.open(c2m.args.click_path),
            prompts=[c2m.args.prompt] * Const.BATCH_SIZE,
            height=Const.H,
            width=Const.W,
            num_inference_steps=Const.NUM_INFERENCE_STEPS,
            num_static_inference_steps=Const.NUM_STATIC_INFERENCE_STEPS,
            guidance_scale=Const.GUIDANCE_SCALE,
            seed=seed,
            blending_percentage=Const.BLENDING_START_PERCENTAGE,
        )

        results += mask_i_results

    os.makedirs(c2m.args.output_dir, exist_ok=True)
    sorted_results = sorted(results, key=lambda k: k["dist"], reverse=True)
    out_img = sorted_results[0]["im"]
    out_img = (out_img / 2 + 0.5).clamp(0, 1)
    out_img = out_img.detach().cpu().permute(0, 2, 3, 1).numpy().squeeze()
    out_img = (out_img * 255).round().astype(np.uint8)
    out_path = os.path.join(c2m.args.output_dir, f"{img_base_name}_out.jpg")
    Image.fromarray(out_img).save(out_path, quality=95)

    print(f"\nCompleted.\nOutput image path:\n{os.path.abspath(out_path)}")

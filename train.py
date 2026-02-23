# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""
A minimal training script for Lumina-T2I using PyTorch FSDP.
"""
import argparse
from collections import OrderedDict
import contextlib
from copy import deepcopy
from datetime import datetime
import functools
import json
import logging
import os
import random
import socket
from time import time
import warnings

from PIL import Image
from diffusers.models import AutoencoderKL
import fairscale.nn.model_parallel.initialize as fs_init
import torch
import torch.distributed as dist
from torch.distributed.fsdp import (
    FullStateDictConfig,
    FullyShardedDataParallel as FSDP,
    MixedPrecision,
    ShardingStrategy,
    StateDictType,
)
from torch.distributed.fsdp.wrap import lambda_auto_wrap_policy
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from torchvision import transforms
from transformers import AutoModelForCausalLM, AutoTokenizer

from data import ItemProcessor, read_general
from grad_norm import calculate_l2_grad_norm, get_model_parallel_dim_dict, scale_grad
from imgproc import generate_crop_size_list, var_center_crop
import models
from parallel import distributed_init, get_intra_node_process_group
from transport import create_transport

import webdataset as wds
from tqdm.auto import tqdm
import glob

#############################################################################
#                            Data item Processor                            #
#############################################################################


class T2IItemProcessor(ItemProcessor):
    def __init__(self, transform, tokenizer_path, text_dropout_prob, max_words=128, system_prompt=""):
        self.image_transform = transform
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, add_bos_token=True, add_eos_token=True)
        self.text_dropout_prob = text_dropout_prob
        self.max_words = max_words
        self.system_prompt = system_prompt

    def process_item(self, data_item, training_mode=False):
        if "conversations" in data_item:
            assert "image" in data_item and len(data_item["conversations"]) == 2
            image = Image.open(read_general(data_item["image"])).convert("RGB")
            text = data_item["conversations"][1]["value"]
        else:
            # WebDataset format usually has keys like 'jpg', 'txt', 'png', 'json'
            # We'll try to find image and text from data_item
            image = data_item.get("jpg") or data_item.get("png")
            text = data_item.get("txt") or data_item.get("text") or data_item.get("prompt", "")
            
            if isinstance(image, bytes):
                from io import BytesIO
                image = Image.open(BytesIO(image)).convert("RGB")
            elif not isinstance(image, Image.Image):
                # Fallback to data_item['path'] if it exists (MyDataset format)
                if "path" in data_item:
                    image_path = data_item["path"]
                    image = Image.open(read_general(image_path)).convert("RGB")
                    text = data_item["prompt"]
                else:
                    raise ValueError(f"Could not find image in data_item: {data_item.keys()}")

        if self.system_prompt:
            text = self.system_prompt + text

        image = self.image_transform(image)
        if random.uniform(0.0, 1.0) < self.text_dropout_prob:
            text = ""
        tokenized_caption = self.tokenizer.encode(str(text), truncation=False)
        token_mask = torch.arange(self.max_words) < len(tokenized_caption)
        if len(tokenized_caption) < self.max_words:
            # padded tokens are masked in model computation
            # so we simply use 0 here no matter what the actual pad_id of the tokenizer is
            tokenized_caption = tokenized_caption + [0] * (self.max_words - len(tokenized_caption))
        else:
            tokenized_caption = tokenized_caption[: self.max_words]
        tokenized_caption = torch.tensor(tokenized_caption, dtype=torch.long)

        return image, tokenized_caption, token_mask
        

#############################################################################
#            Universal Recursive SuperRes Dataset (All Structures)          #
#############################################################################

class UniversalSuperResDataset(torch.utils.data.Dataset):
    def __init__(
        self,
        root_dir,
        transform,
        tokenizer,
        max_words,
        text_dropout_prob=0.0,
        system_prompt="",
    ):
        self.samples = []

        # Recursively scan entire directory
        for dirpath, _, filenames in os.walk(root_dir):
            for file in filenames:
                if file == "sr_1024.png":
                    full_path = os.path.join(dirpath, file)

                    # Build caption from folder structure
                    relative_path = os.path.relpath(dirpath, root_dir)
                    parts = relative_path.split(os.sep)

                    # Remove numeric frame ids like shoulder_00001
                    clean_parts = []
                    for p in parts:
                        if any(char.isdigit() for char in p):
                            continue
                        clean_parts.append(p.replace("_", " "))

                    caption = " ".join(clean_parts)

                    self.samples.append((full_path, caption))

        self.samples.sort()

        if len(self.samples) == 0:
            raise ValueError(f"No sr_1024.png files found in {root_dir}")

        print(f"Found {len(self.samples)} training images.")

        self.transform = transform
        self.tokenizer = tokenizer
        self.max_words = max_words
        self.text_dropout_prob = text_dropout_prob
        self.system_prompt = system_prompt

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        image_path, text = self.samples[idx]

        image = Image.open(image_path).convert("RGB")
        image = self.transform(image)

        if self.system_prompt:
            text = self.system_prompt + text

        if random.uniform(0.0, 1.0) < self.text_dropout_prob:
            text = ""

        tokenized_caption = self.tokenizer.encode(str(text), truncation=False)

        token_mask = torch.arange(self.max_words) < len(tokenized_caption)

        if len(tokenized_caption) < self.max_words:
            tokenized_caption += [0] * (self.max_words - len(tokenized_caption))
        else:
            tokenized_caption = tokenized_caption[: self.max_words]

        tokenized_caption = torch.tensor(tokenized_caption, dtype=torch.long)

        return image, tokenized_caption, token_mask


#############################################################################
#                           Training Helper Functions                       #
#############################################################################


def dataloader_collate_fn(samples):
    image = [x[0] for x in samples]
    tokenized_caption = torch.stack([x[1] for x in samples], dim=0)
    token_mask = torch.stack([x[2] for x in samples], dim=0)
    return image, tokenized_caption, token_mask


def get_train_sampler(dataset, rank, world_size, global_batch_size, max_steps, resume_step, seed):
    sample_indices = torch.empty([max_steps * global_batch_size // world_size], dtype=torch.long)
    epoch_id, fill_ptr, offs = 0, 0, 0
    while fill_ptr < sample_indices.size(0):
        g = torch.Generator()
        g.manual_seed(seed + epoch_id)
        epoch_sample_indices = torch.randperm(len(dataset), generator=g)
        epoch_id += 1
        epoch_sample_indices = epoch_sample_indices[(rank + offs) % world_size :: world_size]
        offs = (offs + world_size - len(dataset) % world_size) % world_size
        epoch_sample_indices = epoch_sample_indices[: sample_indices.size(0) - fill_ptr]
        sample_indices[fill_ptr : fill_ptr + epoch_sample_indices.size(0)] = epoch_sample_indices
        fill_ptr += epoch_sample_indices.size(0)
    return sample_indices[resume_step * global_batch_size // world_size :].tolist()


@torch.no_grad()
def update_ema(ema_model, model, decay=0.9999):
    """
    Step the EMA model towards the current model.
    """
    ema_params = OrderedDict(ema_model.named_parameters())
    model_params = OrderedDict(model.named_parameters())
    assert set(ema_params.keys()) == set(model_params.keys())

    for name, param in model_params.items():
        # TODO: Consider applying only to params that require_grad to avoid small numerical changes of pos_embed
        ema_params[name].mul_(decay).add_(param.data, alpha=1 - decay)


def cleanup():
    """
    End DDP training.
    """
    dist.destroy_process_group()


def create_logger(logging_dir):
    """
    Create a logger that writes to a log file and stdout.
    """
    if dist.get_rank() == 0:  # real logger
        logging.basicConfig(
            level=logging.INFO,
            format="[\033[34m%(asctime)s\033[0m] %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
            handlers=[
                logging.StreamHandler(),
                logging.FileHandler(f"{logging_dir}/log.txt"),
            ],
        )
        logger = logging.getLogger(__name__)
    else:  # dummy logger (does nothing)
        logger = logging.getLogger(__name__)
        logger.addHandler(logging.NullHandler())
    return logger


def setup_lm_fsdp_sync(model: nn.Module) -> FSDP:
    # LM FSDP always use FULL_SHARD among the node.
    model = FSDP(
        model,
        auto_wrap_policy=functools.partial(
            lambda_auto_wrap_policy,
            lambda_fn=lambda m: m in list(model.layers),
        ),
        process_group=get_intra_node_process_group(),
        sharding_strategy=ShardingStrategy.FULL_SHARD,
        mixed_precision=MixedPrecision(
            param_dtype=next(model.parameters()).dtype,
        ),
        device_id=torch.cuda.current_device(),
        sync_module_states=True,
        limit_all_gathers=True,
        use_orig_params=True,
    )
    torch.cuda.synchronize()
    return model


def setup_fsdp_sync(model: nn.Module, args: argparse.Namespace) -> FSDP:
    model = FSDP(
        model,
        auto_wrap_policy=functools.partial(
            lambda_auto_wrap_policy,
            lambda_fn=lambda m: m in model.get_fsdp_wrap_module_list(),
        ),
        process_group=fs_init.get_data_parallel_group(),
        sharding_strategy={
            "fsdp": ShardingStrategy.FULL_SHARD,
            "sdp": ShardingStrategy.SHARD_GRAD_OP,
        }[args.data_parallel],
        mixed_precision=MixedPrecision(
            param_dtype={
                "fp32": torch.float,
                "tf32": torch.float,
                "bf16": torch.bfloat16,
                "fp16": torch.float16,
            }[args.precision],
            reduce_dtype={
                "fp32": torch.float,
                "tf32": torch.float,
                "bf16": torch.bfloat16,
                "fp16": torch.float16,
            }[args.grad_precision or args.precision],
        ),
        device_id=torch.cuda.current_device(),
        sync_module_states=True,
        limit_all_gathers=True,
        use_orig_params=True,
    )
    torch.cuda.synchronize()

    return model


def setup_mixed_precision(args):
    if args.precision == "tf32":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    elif args.precision in ["bf16", "fp16", "fp32"]:
        pass
    else:
        raise NotImplementedError(f"Unknown precision: {args.precision}")


#############################################################################
#                                Training Loop                              #
#############################################################################


def main(args):
    """
    Trains a new DiT model.
    """
    assert torch.cuda.is_available(), "Training currently requires at least one GPU."

    distributed_init(args)

    dp_world_size = fs_init.get_data_parallel_world_size()
    dp_rank = fs_init.get_data_parallel_rank()
    mp_world_size = fs_init.get_model_parallel_world_size()
    mp_rank = fs_init.get_model_parallel_rank()

    assert args.global_batch_size % dp_world_size == 0, "Batch size must be divisible by data parrallel world size."
    local_batch_size = args.global_batch_size // dp_world_size
    rank = dist.get_rank()
    device = rank % torch.cuda.device_count()
    seed = args.global_seed * dist.get_world_size() + rank
    torch.manual_seed(seed)
    torch.cuda.set_device(device)
    setup_mixed_precision(args)
    # print(f"Starting rank={rank}, seed={seed}, "
    #       f"world_size={dist.get_world_size()}.")

    # Setup an experiment folder:
    os.makedirs(args.results_dir, exist_ok=True)
    checkpoint_dir = os.path.join(args.results_dir, "checkpoints")
    os.makedirs(checkpoint_dir, exist_ok=True)
    if rank == 0:
        logger = create_logger(args.results_dir)
        logger.info(f"Experiment directory: {args.results_dir}")
        tb_logger = SummaryWriter(
            os.path.join(
                args.results_dir,
                "tensorboard",
                datetime.now().strftime("%Y%m%d_%H%M%S_") + socket.gethostname(),
            )
        )
    else:
        logger = create_logger(None)
        tb_logger = None

    logger.info("Training arguments: " + json.dumps(args.__dict__, indent=2))

    logger.info(f"Setting-up language model: {args.lm}")

    model_lm = AutoModelForCausalLM.from_pretrained(args.lm).get_decoder()  # e.g. meta-llama/Llama-2-7b-hf
    cap_feat_dim = model_lm.config.hidden_size
    model_lm = setup_lm_fsdp_sync(model_lm)

    # Create model:
    assert args.image_size % 8 == 0, "Image size must be divisible by 8 (for the VAE encoder)."
    model = models.__dict__[args.model](
        qk_norm=args.qk_norm,
        cap_feat_dim=cap_feat_dim,
        rope_scaling_factor=args.rope_scaling_factor,
        ntk_factor=args.ntk_factor,
    )
    logger.info(f"DiT Parameters: {model.parameter_count():,}")
    model_patch_size = model.patch_size

    model_parallel_dim_dict = get_model_parallel_dim_dict(model)

    if args.auto_resume and args.resume is None:
        try:
            existing_checkpoints = os.listdir(checkpoint_dir)
            if len(existing_checkpoints) > 0:
                existing_checkpoints.sort()
                args.resume = os.path.join(checkpoint_dir, existing_checkpoints[-1])
        except Exception:
            pass
        if args.resume is not None:
            logger.info(f"Auto resuming from: {args.resume}")

    # Note that parameter initialization is done within the DiT constructor
    model_ema = deepcopy(model)
    if args.resume:
        if dp_rank == 0:  # other ranks receive weights in setup_fsdp_sync
            logger.info(f"Resuming model weights from: {args.resume}")
            model.load_state_dict(
                torch.load(
                    os.path.join(
                        args.resume,
                        f"consolidated.{mp_rank:02d}-of-{mp_world_size:02d}.pth",
                    ),
                    map_location="cpu",
                ),
                strict=True,
            )
            logger.info(f"Resuming ema weights from: {args.resume}")
            model_ema.load_state_dict(
                torch.load(
                    os.path.join(
                        args.resume,
                        f"consolidated_ema.{mp_rank:02d}-of-{mp_world_size:02d}.pth",
                    ),
                    map_location="cpu",
                ),
                strict=True,
            )
    elif args.init_from:
        if dp_rank == 0:
            logger.info(f"Initializing model weights from: {args.init_from}")
            state_dict = torch.load(
                os.path.join(
                    args.init_from,
                    f"consolidated.{mp_rank:02d}-of-{mp_world_size:02d}.pth",
                ),
                map_location="cpu",
            )
            missing_keys, unexpected_keys = model.load_state_dict(state_dict, strict=False)
            missing_keys_ema, unexpected_keys_ema = model_ema.load_state_dict(state_dict, strict=False)
            del state_dict
            assert set(missing_keys) == set(missing_keys_ema)
            assert set(unexpected_keys) == set(unexpected_keys_ema)
            logger.info("Model initialization result:")
            logger.info(f"  Missing keys: {missing_keys}")
            logger.info(f"  Unexpeected keys: {unexpected_keys}")
    dist.barrier()

    model = setup_fsdp_sync(model, args)
    model_ema = setup_fsdp_sync(model_ema, args)

    # default: 1000 steps, linear noise schedule
    transport = create_transport("Linear", "velocity", None, None, None, snr_type=args.snr_type)  # default: velocity;
    if args.vae != "sdxl":
        vae = AutoencoderKL.from_pretrained(
            f"stabilityai/sd-vae-ft-{args.vae}"
            if args.local_diffusers_model_root is None
            else os.path.join(args.local_diffusers_model_root, f"stabilityai/sd-vae-ft-{args.vae}")
        ).to(device)
    else:
        # vae
        logger.info("use SDXL VAE")
        vae = AutoencoderKL.from_pretrained("stabilityai/sdxl-vae").to(device)

    # Setup optimizer (we used default Adam betas=(0.9, 0.999) and a constant
    # learning rate of 1e-4 in our paper):
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    if args.resume:
        opt_state_world_size = len(
            [x for x in os.listdir(args.resume) if x.startswith("optimizer.") and x.endswith(".pth")]
        )
        assert opt_state_world_size == dist.get_world_size(), (
            f"Resuming from a checkpoint with unmatched world size "
            f"({dist.get_world_size()} vs. {opt_state_world_size}) "
            f"is currently not supported."
        )
        logger.info(f"Resuming optimizer states from: {args.resume}")
        opt.load_state_dict(
            torch.load(
                os.path.join(
                    args.resume,
                    f"optimizer.{dist.get_rank():05d}-of-" f"{dist.get_world_size():05d}.pth",
                ),
                map_location="cpu",
            )
        )
        for param_group in opt.param_groups:
            param_group["lr"] = args.lr
            param_group["weight_decay"] = args.wd

        with open(os.path.join(args.resume, "resume_step.txt")) as f:
            resume_step = int(f.read().strip())
    else:
        resume_step = 0

    # Setup data:
    logger.info("Creating data transform...")
    patch_size = 8 * model_patch_size
    max_num_patches = round((args.image_size / patch_size) ** 2)
    logger.info(f"Limiting number of patches to {max_num_patches}.")
    crop_size_list = generate_crop_size_list(max_num_patches, patch_size)

    logger.info("List of crop sizes:")
    for i in range(0, len(crop_size_list), 6):
        logger.info(" " + "".join([f"{f'{w} x {h}':14s}" for w, h in crop_size_list[i:i+6]]))

    image_transform = transforms.Compose(
        [
            transforms.Lambda(functools.partial(var_center_crop, crop_size_list=crop_size_list)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5], inplace=True),
        ]
    )

    system_prompts = {
        "template_a": "You are an assistant of generating images from text. You should follow the text to generate images. ",
        "template_b": "",
        "none": "",
    }
    system_prompt = system_prompts.get(args.system_prompt_type, "")

    # ============================================================
    # Use Universal Recursive Dataset
    # ============================================================

    image_dir = args.data_path

    tokenizer = AutoTokenizer.from_pretrained(
        args.tokenizer_path,
        add_bos_token=True,
        add_eos_token=True,
    )

    dataset = UniversalSuperResDataset(
        root_dir=image_dir,
        transform=image_transform,
        tokenizer=tokenizer,
        max_words=args.max_text_tokens,
        text_dropout_prob=args.caption_dropout_prob,
        system_prompt=system_prompt,
    )

    loader = DataLoader(
        dataset,
        batch_size=local_batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        collate_fn=dataloader_collate_fn,
    )

    num_samples = len(dataset)
    estimated_len = len(dataset)

    # ----------------------------------------------------------
    # Prepare model
    # ----------------------------------------------------------
    if args.gradient_checkpointing:
        logger.info("Enabling gradient checkpointing.")
        model.enable_gradient_checkpointing()

    model.train()

    # ----------------------------------------------------------
    # Training loop
    # ----------------------------------------------------------
    log_steps = 0
    running_loss = 0
    start_time = time()
    global_step = resume_step
    train_steps_per_epoch = max(1, estimated_len // args.global_batch_size)

    logger.info(f"Training for {args.max_steps:,} steps...")

    for epoch in range(args.max_epochs):

        if rank == 0:
            logger.info(f"Beginning Epoch {epoch}")

        progress_bar = tqdm(
            enumerate(loader),
            desc=f"Epoch {epoch}",
            disable=not rank == 0,
        )

        for step, (x, caps, cap_mask) in progress_bar:

            if global_step >= args.max_steps:
                break

            # Move to device
            x = [img.to(device, non_blocking=True) for img in x]
            caps = caps.to(device)
            cap_mask = cap_mask.to(device)

            # VAE encode
            with torch.no_grad():
                vae_scale = 0.18215 if args.vae != "sdxl" else 0.13025
                x = [
                    vae.encode(img.unsqueeze(0)).latent_dist.sample().mul_(vae_scale)[0]
                    for img in x
                ]

            # Caption features
            with torch.no_grad():
                cap_feats = model_lm(input_ids=caps).last_hidden_state

            loss_item = 0.0
            opt.zero_grad()

            for mb_idx in range((local_batch_size - 1) // args.micro_batch_size + 1):

                mb_st = mb_idx * args.micro_batch_size
                mb_ed = min((mb_idx + 1) * args.micro_batch_size, local_batch_size)
                last_mb = mb_ed == local_batch_size

                x_mb = x[mb_st:mb_ed]
                cap_feats_mb = cap_feats[mb_st:mb_ed]
                cap_mask_mb = cap_mask[mb_st:mb_ed]

                model_kwargs = dict(cap_feats=cap_feats_mb, cap_mask=cap_mask_mb)

                with {
                    "bf16": torch.cuda.amp.autocast(dtype=torch.bfloat16),
                    "fp16": torch.cuda.amp.autocast(dtype=torch.float16),
                    "fp32": contextlib.nullcontext(),
                    "tf32": contextlib.nullcontext(),
                }[args.precision]:

                    loss_dict = transport.training_losses(model, x_mb, model_kwargs)

                loss = loss_dict["loss"].sum() / local_batch_size
                loss_item += loss.item()

                with model.no_sync() if args.data_parallel in ["sdp", "fsdp"] and not last_mb else contextlib.nullcontext():
                    loss.backward()

            grad_norm = calculate_l2_grad_norm(model, model_parallel_dim_dict)

            if grad_norm > args.grad_clip:
                scale_grad(model, args.grad_clip / grad_norm)

            opt.step()
            # ----------------------------------------------------------
            # TensorBoard Image Logging
            # ----------------------------------------------------------
            if tb_logger is not None and global_step % 500 == 0:

                with torch.no_grad():

                    # Decode latents back to images
                    decoded = [
                        vae.decode(latent.unsqueeze(0) / vae_scale).sample[0]
                        for latent in x[:4]
                    ]

                    # Normalize to [0,1]
                    decoded = [(img.clamp(-1,1) + 1) / 2 for img in decoded]

                    grid = make_grid(decoded, nrow=2)

                    tb_logger.add_image(
                        "train/reconstructed_images",
                        grid,
                        global_step
                    )



            
            update_ema(model_ema, model)
            global_step += 1

            if rank == 0:
                progress_bar.set_postfix({"loss": f"{loss_item:.4f}", "step": global_step})

            running_loss += loss_item
            log_steps += 1

            if global_step % args.log_every == 0:
                torch.cuda.synchronize()
                end_time = time()

                secs_per_step = (end_time - start_time) / log_steps
                imgs_per_sec = args.global_batch_size * log_steps / (end_time - start_time)

                avg_loss = torch.tensor(running_loss / log_steps, device=device)
                dist.all_reduce(avg_loss, op=dist.ReduceOp.SUM)
                avg_loss = avg_loss.item() / dist.get_world_size()

                logger.info(
                    f"(step={global_step:07d}) "
                    f"Train Loss: {avg_loss:.4f}, "
                    f"Train Secs/Step: {secs_per_step:.2f}, "
                    f"Train Imgs/Sec: {imgs_per_sec:.2f}"
                )

                running_loss = 0
                log_steps = 0
                start_time = time()

            if global_step % args.ckpt_every == 0 or global_step == args.max_steps:
                checkpoint_path = f"{args.results_dir}/{global_step:07d}"
                save_checkpoint(checkpoint_path)
                logger.info(f"Saved checkpoint to {checkpoint_path}")

        if global_step >= args.max_steps:
            break

    # ----------------------------------------------------------
    # Finish
    # ----------------------------------------------------------
    model.eval()
    logger.info("Done!")
    cleanup()

if __name__ == "__main__":
    # Default args here will train DiT_Llama2_7B_patch2 with the
    # hyperparameters we used in our paper (except training iters).
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_path", type=str, required=True)
    parser.add_argument("--cache_data_on_disk", default=False, action="store_true")
    parser.add_argument("--results_dir", type=str, required=True)
    parser.add_argument("--model", type=str, default="DiT_Llama2_7B_patch2")
    parser.add_argument("--image_size", type=int, choices=[256, 512, 1024], default=256)
    parser.add_argument("--max_steps", type=int, default=100_000, help="Number of training steps.")
    parser.add_argument("--global_batch_size", type=int, default=256)
    parser.add_argument("--micro_batch_size", type=int, default=1)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=1)
    parser.add_argument("--gradient_checkpointing", action="store_true")
    parser.add_argument("--global_seed", type=int, default=0)
    parser.add_argument(
        "--vae", type=str, choices=["ema", "mse", "sdxl"], default="ema"
    )  # Choice doesn't affect training
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--log_every", type=int, default=100)
    parser.add_argument("--ckpt_every", type=int, default=50_000)
    parser.add_argument("--master_port", type=int, default=18181)
    parser.add_argument("--model_parallel_size", type=int, default=1)
    parser.add_argument("--data_parallel", type=str, choices=["sdp", "fsdp"], default="fsdp")
    parser.add_argument("--precision", choices=["fp32", "tf32", "fp16", "bf16"], default="bf16")
    parser.add_argument("--grad_precision", choices=["fp32", "fp16", "bf16"])
    parser.add_argument(
        "--local_diffusers_model_root",
        type=str,
        help="Specify the root directory if diffusers models are to be loaded "
        "from the local filesystem (instead of being automatically "
        "downloaded from the Internet). Useful in environments without "
        "Internet access.",
    )
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate.")
    parser.add_argument(
        "--no_auto_resume",
        action="store_false",
        dest="auto_resume",
        help="Do NOT auto resume from the last checkpoint in --results_dir.",
    )
    parser.add_argument("--resume", type=str, help="Resume training from a checkpoint folder.")
    parser.add_argument(
        "--init_from",
        type=str,
        help="Initialize the model weights from a checkpoint folder. "
        "Compared to --resume, this loads neither the optimizer states "
        "nor the data loader states.",
    )
    parser.add_argument(
        "--grad_clip",
        type=float,
        default=2.0,
        help="Clip the L2 norm of the gradients to the given value.",
    )
    parser.add_argument(
        "--wd",
        type=float,
        default=0.0,
        help="Weight decay for the optimizer.",
    )
    parser.add_argument(
        "--qk_norm",
        action="store_true",
    )
    parser.add_argument("--tokenizer_path", type=str, default="meta-llama/Llama-2-7b-hf")
    parser.add_argument(
        "--lm",
        type=str,
        default="meta-llama/Llama-2-7b-hf",
    )
    parser.add_argument(
        "--caption_dropout_prob",
        type=float,
        default=0.1,
        help="Randomly change the caption of a sample to a blank string with the given probability.",
    )
    parser.add_argument("--max_text_tokens", type=int, default=128, help="max number of text tokens")
    parser.add_argument(
        "--rope_scaling_factor",
        type=float,
        default=1.0,
    )
    parser.add_argument(
        "--ntk_factor",
        type=float,
        default=1.0,
    )
    parser.add_argument("--snr_type", type=str, default="uniform", choices=["uniform", "lognorm"])
    parser.add_argument(
        "--system_prompt_type",
        type=str,
        default="template_b",
        choices=["template_a", "template_b", "none"],
        help="System prompt type to prepend to captions.",
    )
    parser.add_argument("--image_column", type=str, default="jpg", help="Column name for images in WebDataset.")
    parser.add_argument("--caption_column", type=str, default="txt", help="Column name for captions in WebDataset.")
    parser.add_argument("--max_epochs", type=int, default=100, help="Number of training epochs.")
    parser.add_argument("--ckpt_every_n_epochs", type=int, default=1, help="Save a checkpoint every N epochs.")
    args = parser.parse_args()

    if args.image_size == 256:
        args.max_seq_len = 288
    elif args.image_size == 512:
        args.max_seq_len = 1088
    elif args.image_size == 1024:
        args.max_seq_len = 4224

    main(args)

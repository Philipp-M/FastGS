#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use 
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#

import torch
import numpy as np
import os, random, time
import signal
from lpipsPyTorch import lpips
from utils.loss_utils import l1_loss
from fused_ssim import fused_ssim as fast_ssim
from gaussian_renderer import render_fastgs, network_gui_ws
import sys
from scene import Scene, GaussianModel
from utils.general_utils import safe_state
import uuid
from tqdm import tqdm
from utils.image_utils import psnr
from argparse import ArgumentParser, Namespace
from arguments import ModelParams, PipelineParams, OptimizationParams
try:
    from torch.utils.tensorboard import SummaryWriter
    TENSORBOARD_FOUND = True
except ImportError:
    TENSORBOARD_FOUND = False

from utils.fast_utils import compute_gaussian_score_fastgs, sampling_cameras

abort_signal_name = None
save_signal_name = None


def parse_warm_upres_iterations(schedule_specs):
    if not schedule_specs:
        return [(1.0, 0, 1.0)]

    schedule = []
    for spec in schedule_specs:
        try:
            scale_text, iteration_text = spec.split(",", 1)
            image_scale = float(scale_text)
            iteration = int(iteration_text)
        except ValueError as exc:
            raise ValueError(
                "Invalid --warm_upres_iterations entry '{}'. Expected SCALE,ITERATION, e.g. 0.25,500.".format(spec)
            ) from exc

        if image_scale <= 0.0:
            raise ValueError("--warm_upres_iterations image scales must be greater than 0.")
        if iteration < 0:
            raise ValueError("--warm_upres_iterations iterations must be greater than or equal to 0.")

        schedule.append((image_scale, iteration, 1.0 / image_scale))

    schedule.sort(key=lambda entry: entry[1])
    for idx in range(1, len(schedule)):
        if schedule[idx][1] == schedule[idx - 1][1]:
            raise ValueError("--warm_upres_iterations contains duplicate iteration {}.".format(schedule[idx][1]))

    return schedule


def active_warm_upres_scale(schedule, iteration):
    active = schedule[0]
    for entry in schedule:
        if iteration >= entry[1]:
            active = entry
        else:
            break
    return active


def request_abort(signum, frame):
    global abort_signal_name
    abort_signal_name = signal.Signals(signum).name


def request_signal_save(signum, frame):
    global save_signal_name
    save_signal_name = signal.Signals(signum).name


def save_checkpoint(scene, gaussians, opt, iteration, suffix=""):
    checkpoint_path = os.path.join(scene.model_path, f"chkpnt{iteration}{suffix}.pth")
    print(f"\n[ITER {iteration}] Saving Checkpoint: {checkpoint_path}")
    torch.save((gaussians.capture(opt.optimizer_type), iteration), checkpoint_path)


def save_exception_snapshot(scene, gaussians, opt, iteration, exc):
    print(f"\n[ITER {iteration}] Training failed: {exc}")
    print(f"\n[ITER {iteration}] Saving emergency checkpoint and Gaussians before exiting")

    try:
        save_checkpoint(scene, gaussians, opt, iteration, suffix="_exception")
    except Exception as checkpoint_exc:
        print(f"\n[ITER {iteration}] Emergency checkpoint failed: {checkpoint_exc}")

    try:
        scene.save(iteration)
    except Exception as save_exc:
        print(f"\n[ITER {iteration}] Emergency Gaussian PLY save failed: {save_exc}")


def handle_abort(scene, gaussians, opt, iteration, save_on_abort, checkpoint_on_abort):
    print(f"\n[ITER {iteration}] Abort requested by {abort_signal_name}.")
    if not save_on_abort and not checkpoint_on_abort:
        return

    if save_on_abort:
        print(f"\n[ITER {iteration}] Saving Gaussians on abort")
        scene.save(iteration)
    if checkpoint_on_abort:
        save_checkpoint(scene, gaussians, opt, iteration, suffix="_abort")


def handle_signal_save(scene, gaussians, opt, iteration):
    global save_signal_name
    signal_name = save_signal_name
    save_signal_name = None

    print(f"\n[ITER {iteration}] Save requested by {signal_name}.")
    print(f"\n[ITER {iteration}] Saving Gaussians")
    scene.save(iteration)
    save_checkpoint(scene, gaussians, opt, iteration, suffix="_signal")


def training(dataset, opt, pipe, testing_iterations, saving_iterations, checkpoint_iterations, checkpoint, debug_from, websockets, save_on_abort, checkpoint_on_abort, warm_upres_iterations):
    first_iter = 0
    tb_writer = prepare_output_and_logger(dataset)
    gaussians = GaussianModel(dataset.sh_degree, opt.optimizer_type)
    warm_upres_schedule = parse_warm_upres_iterations(warm_upres_iterations)
    resolution_scales = sorted({entry[2] for entry in warm_upres_schedule})
    print(
        "Warm upres schedule: {}".format(
            ", ".join("scale {} at iter {}".format(entry[0], entry[1]) for entry in warm_upres_schedule)
        )
    )
    scene = Scene(dataset, gaussians, resolution_scales=resolution_scales)
    gaussians.training_setup(opt)
    if checkpoint:
        (model_params, first_iter) = torch.load(checkpoint)
        gaussians.restore(model_params, opt)

    bg_color = [1, 1, 1] if dataset.white_background else [0, 0, 0]
    background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")

    iter_start = torch.cuda.Event(enable_timing = True)
    iter_end = torch.cuda.Event(enable_timing = True)

    active_image_scale, active_scale_iter, active_resolution_scale = active_warm_upres_scale(warm_upres_schedule, first_iter + 1)
    print("\n[ITER {}] Active image scale: {} (from schedule iteration {})".format(first_iter + 1, active_image_scale, active_scale_iter))
    train_cameras = scene.setActiveTrainCameraScale(active_resolution_scale)

    # record time
    optim_start = torch.cuda.Event(enable_timing=True)
    optim_end = torch.cuda.Event(enable_timing=True)
    total_time = 0.0

    ema_loss_for_log = 0.0
    progress_bar = tqdm(range(first_iter, opt.iterations), desc="Training progress")
    first_iter += 1
    bg = torch.rand((3), device="cuda") if opt.random_background else background

    viewpoint_cam = None
    render_pkg = None
    image = None
    viewspace_point_tensor = None
    visibility_filter = None
    radii = None
    gt_image = None
    Ll1 = None
    ssim_value = None
    loss = None
    cam = None
    net_image = None
    net_image_bytes = None
    camlist = None
    importance_score = None
    pruning_score = None
    densify_stats = None
    final_prune_stats = None

    current_iteration = max(first_iter - 1, 0)
    try:
        for iteration in range(first_iter, opt.iterations + 1):
            current_iteration = iteration
            image_scale, scale_iter, resolution_scale = active_warm_upres_scale(warm_upres_schedule, iteration)
            if resolution_scale != active_resolution_scale:
                active_image_scale = image_scale
                active_scale_iter = scale_iter
                active_resolution_scale = resolution_scale
                viewpoint_cam = None
                render_pkg = None
                image = None
                viewspace_point_tensor = None
                visibility_filter = None
                radii = None
                gt_image = None
                Ll1 = None
                ssim_value = None
                loss = None
                cam = None
                net_image = None
                net_image_bytes = None
                camlist = None
                importance_score = None
                pruning_score = None
                densify_stats = None
                final_prune_stats = None
                scene.clearCameraCaches()
                torch.cuda.empty_cache()
                train_cameras = scene.setActiveTrainCameraScale(active_resolution_scale)
                print("\n[ITER {}] Warm upres: switched to image scale {} (schedule iteration {}, camera buffers cleared)".format(
                    iteration, active_image_scale, active_scale_iter
                ))

            if abort_signal_name is not None:
                handle_abort(scene, gaussians, opt, max(first_iter - 1, iteration - 1), save_on_abort, checkpoint_on_abort)
                return False
            if save_signal_name is not None:
                handle_signal_save(scene, gaussians, opt, max(first_iter - 1, iteration - 1))

            if websockets:
                if network_gui_ws.curr_id >= 0 and network_gui_ws.curr_id < len(train_cameras):
                    cam = train_cameras[network_gui_ws.curr_id]
                    net_image = render_fastgs(cam, gaussians, pipe, background, opt.mult, 1.0)["render"]
                    network_gui_ws.latest_width = cam.image_width
                    network_gui_ws.latest_height = cam.image_height
                    network_gui_ws.latest_result = net_image_bytes = memoryview((torch.clamp(net_image, min=0, max=1.0) * 255).byte().permute(1, 2, 0).contiguous().cpu().numpy())

            iter_start.record()

            gaussians.update_learning_rate(iteration)

            # Every 1000 its we increase the levels of SH up to a maximum degree
            if iteration % 1000 == 0:
                gaussians.oneupSHdegree()

            # Pick a random Camera
            viewpoint_cam = train_cameras.next_random()

            # Render
            if (iteration - 1) == debug_from:
                pipe.debug = True

            render_pkg = render_fastgs(viewpoint_cam, gaussians, pipe, bg, opt.mult)
            image, viewspace_point_tensor, visibility_filter, radii = render_pkg["render"], render_pkg["viewspace_points"], render_pkg["visibility_filter"], render_pkg["radii"]

            # Loss
            gt_image = viewpoint_cam.original_image.cuda()
            Ll1 = l1_loss(image, gt_image)
            ssim_value = fast_ssim(image.unsqueeze(0), gt_image.unsqueeze(0))
            loss = (1.0 - opt.lambda_dssim) * Ll1 + opt.lambda_dssim * (1.0 - ssim_value)
            loss.backward()

            iter_end.record()

            with torch.no_grad():
                # Progress bar
                ema_loss_for_log = 0.4 * loss.item() + 0.6 * ema_loss_for_log
                if iteration % 10 == 0:
                    progress_bar.set_postfix({"Loss": f"{ema_loss_for_log:.{7}f}"})
                    progress_bar.update(10)
                if iteration == opt.iterations:
                    progress_bar.close()

                iter_time = iter_start.elapsed_time(iter_end)
                # Log and save
                # training_report(tb_writer, iteration, Ll1, loss, l1_loss, iter_time, testing_iterations, scene, render_fastgs, (pipe, background, opt.mult))
                if (iteration in saving_iterations):
                    print("\n[ITER {}] Saving Gaussians".format(iteration))
                    scene.save(iteration)

                if (iteration in checkpoint_iterations):
                    save_checkpoint(scene, gaussians, opt, iteration)

                optim_start.record()

                # Densification
                if iteration < opt.densify_until_iter:
                    # Keep track of max radii in image-space for pruning
                    gaussians.max_radii2D[visibility_filter] = torch.max(gaussians.max_radii2D[visibility_filter], radii[visibility_filter])
                    gaussians.add_densification_stats(viewspace_point_tensor, visibility_filter)

                    if iteration > opt.densify_from_iter and iteration % opt.densification_interval == 0:
                        size_threshold = opt.densify_prune_max_screen_size if iteration > opt.opacity_reset_interval else None
                        camlist = sampling_cameras(train_cameras, opt.fastgs_score_cameras)

                        # The multiview consistent densification of fastgs
                        importance_score, pruning_score = compute_gaussian_score_fastgs(camlist, gaussians, pipe, bg, opt, DENSIFY=True)
                        densify_stats = gaussians.densify_and_prune_fastgs(max_screen_size = size_threshold,
                                                    min_opacity = opt.densify_prune_min_opacity,
                                                    extent = scene.cameras_extent,
                                                    radii=radii,
                                                    args = opt,
                                                    importance_score = importance_score,
                                                    pruning_score = pruning_score)
                        print(
                            "\n[ITER {}] Densify/prune: total {} -> {} (delta {:+d}, +{} -{}) | cloned {} | split {} -> +{} -{} | pruned {} / {} candidates "
                            "(low_opacity {}, big_screen {}, big_world {})".format(
                                iteration,
                                densify_stats["before"],
                                densify_stats["after"],
                                densify_stats["delta"],
                                densify_stats["added"],
                                densify_stats["removed"],
                                densify_stats["cloned"],
                                densify_stats["split"],
                                densify_stats["split_new"],
                                densify_stats["split_removed_originals"],
                                densify_stats["pruned"],
                                densify_stats["prune_candidates"],
                                densify_stats["low_opacity_candidates"],
                                densify_stats["big_screen_candidates"],
                                densify_stats["big_world_candidates"],
                            )
                        )

                    if iteration % opt.opacity_reset_interval == 0 or (dataset.white_background and iteration == opt.densify_from_iter):
                        gaussians.reset_opacity()

                # The multiview consistent pruning of fastgs. We do it every 3k iterations after 15k
                # In this stage, the model converge basically. So we can prune more aggressively without degrading rendering quality.
                # You can check the rendering results of 20K iterations in arxiv version (https://arxiv.org/abs/2511.04283), the rendering quality is already very good.
                if opt.final_prune_interval > 0 and iteration % opt.final_prune_interval == 0 and iteration > opt.final_prune_from_iter and iteration < opt.final_prune_until_iter:
                    camlist = sampling_cameras(train_cameras, opt.fastgs_score_cameras)

                    _, pruning_score = compute_gaussian_score_fastgs(camlist, gaussians, pipe, bg, opt)
                    final_prune_stats = gaussians.final_prune_fastgs(min_opacity = opt.final_prune_min_opacity,
                                                 pruning_score = pruning_score,
                                                 score_thresh = opt.final_prune_score_thresh)
                    print(
                        "\n[ITER {}] Final prune: total {} -> {} | pruned {} "
                        "(low_opacity {}, score {})".format(
                            iteration,
                            final_prune_stats["before"],
                            final_prune_stats["after"],
                            final_prune_stats["pruned"],
                            final_prune_stats["low_opacity"],
                            final_prune_stats["score"],
                        )
                    )

                # Optimization step
                if iteration < opt.iterations:
                    if opt.optimizer_type == "default":
                        gaussians.optimizer_step(iteration)
                    elif opt.optimizer_type == "sparse_adam":
                        visible = radii > 0
                        gaussians.optimizer.step(visible, radii.shape[0])
                        gaussians.optimizer.zero_grad(set_to_none = True)

                # record time
                optim_end.record()
                torch.cuda.synchronize()
                optim_time = optim_start.elapsed_time(optim_end)
                total_time += (iter_time + optim_time) / 1e3

                if abort_signal_name is not None:
                    handle_abort(scene, gaussians, opt, iteration, save_on_abort, checkpoint_on_abort)
                    return False
                if save_signal_name is not None:
                    handle_signal_save(scene, gaussians, opt, iteration)

    except Exception as exc:
        save_exception_snapshot(scene, gaussians, opt, current_iteration, exc)
        raise
    finally:
        scene.clearCameraCaches()
        torch.cuda.empty_cache()

    # scene.save(iteration)
    print(f"Gaussian number: {gaussians._xyz.shape[0]}")
    print(f"Training time: {total_time}")
    return True
    
def prepare_output_and_logger(args):    
    if not args.model_path:
        if os.getenv('OAR_JOB_ID'):
            unique_str=os.getenv('OAR_JOB_ID')
        else:
            unique_str = str(uuid.uuid4())
        args.model_path = os.path.join("./output/", unique_str)
        
    # Set up output folder
    print("Output folder: {}".format(args.model_path))
    os.makedirs(args.model_path, exist_ok = True)
    with open(os.path.join(args.model_path, "cfg_args"), 'w') as cfg_log_f:
        cfg_log_f.write(str(Namespace(**vars(args))))

    # Create Tensorboard writer
    tb_writer = None
    if TENSORBOARD_FOUND:
        tb_writer = SummaryWriter(args.model_path)
    else:
        print("Tensorboard not available: not logging progress")
    return tb_writer

def training_report(tb_writer, iteration, Ll1, loss, l1_loss, elapsed, testing_iterations, scene : Scene, renderFunc, renderArgs):
    if tb_writer:
        tb_writer.add_scalar('train_loss_patches/l1_loss', Ll1.item(), iteration)
        tb_writer.add_scalar('train_loss_patches/total_loss', loss.item(), iteration)
        tb_writer.add_scalar('iter_time', elapsed, iteration)

    # Report test and samples of training set
    if iteration in testing_iterations:
        torch.cuda.empty_cache()
        validation_configs = ({'name': 'test', 'cameras' : scene.getTestCameras()}, 
                              {'name': 'train', 'cameras' : [scene.getTrainCameras()[idx % len(scene.getTrainCameras())] for idx in range(5, 30, 5)]})

        for config in validation_configs:
            if config['cameras'] and len(config['cameras']) > 0:
                l1_test = 0.0
                psnr_test, ssim_test, lpips_test = 0.0, 0.0, 0.0
                for idx, viewpoint in enumerate(config['cameras']):
                    image = torch.clamp(renderFunc(viewpoint, scene.gaussians, *renderArgs)["render"], 0.0, 1.0)
                    gt_image = torch.clamp(viewpoint.original_image.to("cuda"), 0.0, 1.0)
                    if tb_writer and (idx < 5):
                        tb_writer.add_images(config['name'] + "_view_{}/render".format(viewpoint.image_name), image[None], global_step=iteration)
                        if iteration == testing_iterations[0]:
                            tb_writer.add_images(config['name'] + "_view_{}/ground_truth".format(viewpoint.image_name), gt_image[None], global_step=iteration)
                    l1_test += l1_loss(image, gt_image).mean().double()
                    psnr_test += psnr(image, gt_image).mean().double()
                    ssim_test += fast_ssim(image.unsqueeze(0), gt_image.unsqueeze(0)).mean().double()
                    lpips_test += lpips(image, gt_image, net_type='vgg').mean().double()
                psnr_test /= len(config['cameras'])
                ssim_test /= len(config['cameras'])
                lpips_test /= len(config['cameras'])
                l1_test /= len(config['cameras'])          
                print("\n[ITER {}] Evaluating {}: L1 {} PSNR {}".format(iteration, config['name'], l1_test, psnr_test))
                if tb_writer:
                    tb_writer.add_scalar(config['name'] + '/loss_viewpoint - l1_loss', l1_test, iteration)
                    tb_writer.add_scalar(config['name'] + '/loss_viewpoint - psnr', psnr_test, iteration)
                    tb_writer.add_scalar(config['name'] + '/loss_viewpoint - ssim', ssim_test, iteration)
                    tb_writer.add_scalar(config['name'] + '/loss_viewpoint - lpips', lpips_test, iteration)

        if tb_writer:
            tb_writer.add_histogram("scene/opacity_histogram", scene.gaussians.get_opacity, iteration)
            tb_writer.add_scalar('total_points', scene.gaussians.get_xyz.shape[0], iteration)
        torch.cuda.empty_cache()

if __name__ == "__main__":
    # Set up command line argument parser
    parser = ArgumentParser(description="Training script parameters")
    lp = ModelParams(parser)
    op = OptimizationParams(parser)
    pp = PipelineParams(parser)
    parser.add_argument('--ip', type=str, default="127.0.0.1")
    parser.add_argument('--port', type=int, default=6009)
    parser.add_argument('--debug_from', type=int, default=-1)
    parser.add_argument('--detect_anomaly', action='store_true', default=False)
    parser.add_argument("--test_iterations", nargs="+", type=int, default=[30_000])
    parser.add_argument("--save_iterations", nargs="+", type=int, default=[30_000])
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--checkpoint_iterations", nargs="+", type=int, default=[30_000])
    parser.add_argument("--start_checkpoint", type=str, default = None)
    parser.add_argument("--checkpoint_on_abort", "--checkpoint-on-abort", action="store_true", default=False)
    parser.add_argument("--save_on_abort", "--save-on-abort", action="store_true", default=False)
    parser.add_argument("--websockets", action='store_true', default=False)
    parser.add_argument("--benchmark_dir", type=str, default=None)
    parser.add_argument(
        "--warm_upres_iterations",
        "--warm-upres-iterations",
        nargs="+",
        default=None,
        help="Image-scale warm-up schedule as SCALE,ITERATION entries, e.g. 0.25,0 0.5,250 1.0,500.",
    )
    args = parser.parse_args(sys.argv[1:])
    args.save_iterations.append(args.iterations)
    
    print("Optimizing " + args.model_path)

    # Initialize system state (RNG)
    safe_state(args.quiet)

    if(args.websockets):
        network_gui_ws.init(args.ip, args.port)
    signal.signal(signal.SIGINT, request_abort)
    signal.signal(signal.SIGTERM, request_abort)
    signal.signal(signal.SIGABRT, request_abort)
    if hasattr(signal, "SIGUSR1"):
        signal.signal(signal.SIGUSR1, request_signal_save)
    if hasattr(signal, "SIGUSR2"):
        signal.signal(signal.SIGUSR2, request_signal_save)
    torch.autograd.set_detect_anomaly(args.detect_anomaly)
    
    completed = training(
        lp.extract(args), 
        op.extract(args), 
        pp.extract(args), 
        args.test_iterations, 
        args.save_iterations, 
        args.checkpoint_iterations, 
        args.start_checkpoint, 
        args.debug_from, 
        args.websockets,
        args.save_on_abort,
        args.checkpoint_on_abort,
        args.warm_upres_iterations
    )

    # All done
    if completed:
        print("\nTraining complete.")
    else:
        print("\nTraining aborted.")

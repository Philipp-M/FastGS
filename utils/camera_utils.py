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

from scene.cameras import Camera
from collections import deque
import gc
import io
import numpy as np
import random
import threading
import time
import torch
from PIL import Image
from utils.general_utils import PILtoTorch
from utils.graphics_utils import fov2focal

WARNED = False

def parse_cache_size(size):
    if size is None:
        return 0
    if isinstance(size, (int, float)):
        return int(size)

    text = str(size).strip().lower()
    if text in ("", "0", "none", "off", "false"):
        return 0

    multipliers = {
        "kib": 1024,
        "kb": 1000,
        "k": 1000,
        "mib": 1024 ** 2,
        "mb": 1000 ** 2,
        "m": 1000 ** 2,
        "gib": 1024 ** 3,
        "gb": 1000 ** 3,
        "g": 1000 ** 3,
    }
    for suffix, multiplier in multipliers.items():
        if text.endswith(suffix):
            return int(float(text[:-len(suffix)].strip()) * multiplier)
    return int(float(text))

def camera_cache_size(camera):
    size = 0
    for value in vars(camera).values():
        if torch.is_tensor(value):
            size += value.nelement() * value.element_size()
    return size

def _image_bytes_from_file(image_path):
    start_time = time.perf_counter()
    with open(image_path, "rb") as image_file:
        image_data = image_file.read()
    return image_data, time.perf_counter() - start_time

def _loadCam_from_bytes(args, id, cam_info, resolution_scale, image_data, profile=False):
    start_time = time.perf_counter()
    with Image.open(io.BytesIO(image_data)) as image_file:
        image = image_file.copy()
    decode_time = time.perf_counter()

    orig_w, orig_h = image.size

    if args.resolution in [1, 2, 4, 8]:
        resolution = round(orig_w/(resolution_scale * args.resolution)), round(orig_h/(resolution_scale * args.resolution))
    else:  # should be a type that converts to float
        if args.resolution == -1:
            if orig_w > 1600:
                global WARNED
                if not WARNED:
                    print("[ INFO ] Encountered quite large input images (>1.6K pixels width), rescaling to 1.6K.\n "
                        "If this is not desired, please explicitly specify '--resolution/-r' as 1")
                    WARNED = True
                global_down = orig_w / 1600
            else:
                global_down = 1
        else:
            global_down = orig_w / args.resolution

        scale = float(global_down) * float(resolution_scale)
        resolution = (int(orig_w / scale), int(orig_h / scale))

    if getattr(cam_info, "white_background", False) and image.mode == "RGBA":
        im_data = np.array(image)
        bg = np.array([1, 1, 1])
        norm_data = im_data / 255.0
        arr = norm_data[:, :, :3] * norm_data[:, :, 3:4] + bg * (1 - norm_data[:, :, 3:4])
        image = Image.fromarray(np.array(arr * 255.0, dtype=np.byte), "RGB")
    alpha_time = time.perf_counter()

    resized_image_rgb = PILtoTorch(image, resolution)
    tensor_time = time.perf_counter()

    gt_image = resized_image_rgb[:3, ...]
    loaded_mask = None

    if resized_image_rgb.shape[0] == 4:
        loaded_mask = resized_image_rgb[3:4, ...]

    camera = Camera(colmap_id=cam_info.uid, R=cam_info.R, T=cam_info.T,
                    FoVx=cam_info.FovX, FoVy=cam_info.FovY,
                    image=gt_image, gt_alpha_mask=loaded_mask,
                    image_name=cam_info.image_name, uid=id, data_device=args.data_device)
    camera_time = time.perf_counter()

    if not profile:
        return camera

    timings = {
        "decode": decode_time - start_time,
        "alpha": alpha_time - decode_time,
        "tensor": tensor_time - alpha_time,
        "camera": camera_time - tensor_time,
        "total": camera_time - start_time,
    }
    return camera, timings

def loadCam(args, id, cam_info, resolution_scale):
    image_data, _ = _image_bytes_from_file(cam_info.image_path)
    return _loadCam_from_bytes(args, id, cam_info, resolution_scale, image_data)

def cameraList_from_camInfos(cam_infos, resolution_scale, args):
    camera_list = []

    for id, c in enumerate(cam_infos):
        camera_list.append(loadCam(args, id, c, resolution_scale))

    return camera_list

class CameraDataset(torch.utils.data.Dataset):
    def __init__(self, cam_infos, resolution_scale, args, preload=False):
        self.cam_infos = cam_infos
        self.resolution_scale = resolution_scale
        self.args = args
        self.preload_limit = parse_cache_size(getattr(args, "preload_buffer", 0)) if preload else 0
        self.preload_raw_limit = parse_cache_size(getattr(args, "preload_raw_buffer", "1g")) if preload else 0
        self.raw_queue = deque()
        self.raw_size = 0
        self.prepared_cameras = {}
        self.prepared_indices = []
        self.prepared_sizes = {}
        self.preload_size = 0
        self.loading_indices = set()
        self.ready_indices = deque()
        self.ready_counts = {}
        self.ready_rng = random.Random()
        self.preload_condition = threading.Condition()
        self.io_thread = None
        self.decode_threads = []
        self.preload_stop = False
        self.preload_error = None
        self.preload_decode_workers = max(1, int(getattr(args, "preload_decode_workers", 1)))
        self.preload_profile_interval = int(getattr(args, "preload_profile_interval", 100))
        self.preload_profile = self._new_preload_profile()
        if self.preload_limit > 0:
            print(
                f"Camera preload buffer enabled: {self.preload_limit / (1024 ** 3):.2f} GiB prepared, "
                f"{self.preload_raw_limit / (1024 ** 3):.2f} GiB raw, "
                f"{self.preload_decode_workers} decode worker(s)"
            )

    def _new_preload_profile(self):
        return {
            "loads": 0,
            "bytes": 0,
            "raw_reads": 0,
            "raw_bytes": 0,
            "read": 0.0,
            "max_read": 0.0,
            "total": 0.0,
            "decode": 0.0,
            "alpha": 0.0,
            "tensor": 0.0,
            "camera": 0.0,
            "max_total": 0.0,
            "waits": 0,
            "wait_total": 0.0,
            "wait_max": 0.0,
        }

    def _record_raw_read(self, size, read_time):
        profile = self.preload_profile
        profile["raw_reads"] += 1
        profile["raw_bytes"] += size
        profile["read"] += read_time
        profile["max_read"] = max(profile["max_read"], read_time)

    def _record_preload_load(self, size, timings):
        profile = self.preload_profile
        profile["loads"] += 1
        profile["bytes"] += size
        profile["max_total"] = max(profile["max_total"], timings["total"])
        for key in ("total", "decode", "alpha", "tensor", "camera"):
            profile[key] += timings[key]

    def _record_preload_wait(self, wait_time):
        profile = self.preload_profile
        profile["waits"] += 1
        profile["wait_total"] += wait_time
        profile["wait_max"] = max(profile["wait_max"], wait_time)

    def _maybe_report_preload_profile(self, force=False):
        interval = self.preload_profile_interval
        profile = self.preload_profile
        if interval <= 0 or profile["loads"] == 0:
            return
        if not force and profile["loads"] % interval != 0:
            return

        loads = profile["loads"]
        raw_reads = profile["raw_reads"]
        total = profile["total"]
        throughput = (profile["bytes"] / (1024 ** 2) / total) if total > 0.0 else 0.0
        read_throughput = (
            profile["raw_bytes"] / (1024 ** 2) / profile["read"]
            if profile["read"] > 0.0 else 0.0
        )
        print(
            "Camera preload profile scale {} ({} decode worker(s)): "
            "{} reads, {:.1f} ms/read avg, {:.1f} ms read max, {:.1f} MiB/s raw | "
            "{} preps, {:.1f} ms/prep avg, {:.1f} ms prep max, {:.1f} MiB/s prepared | "
            "decode {:.1f} ms, alpha {:.1f} ms, tensor {:.1f} ms, camera {:.1f} ms | "
            "training waits {} times, {:.1f} ms total, {:.1f} ms max | buffer {}".format(
                self.resolution_scale,
                self.preload_decode_workers,
                raw_reads,
                1000.0 * profile["read"] / raw_reads if raw_reads > 0 else 0.0,
                1000.0 * profile["max_read"],
                read_throughput,
                loads,
                1000.0 * total / loads,
                1000.0 * profile["max_total"],
                throughput,
                1000.0 * profile["decode"] / loads,
                1000.0 * profile["alpha"] / loads,
                1000.0 * profile["tensor"] / loads,
                1000.0 * profile["camera"] / loads,
                profile["waits"],
                1000.0 * profile["wait_total"],
                1000.0 * profile["wait_max"],
                self._preload_status(),
            )
        )

    def _preload_status(self):
        return "{} cameras, {:.2f}/{:.2f} GiB prepared; {} ready; {} raw, {:.2f}/{:.2f} GiB raw".format(
            len(self.prepared_cameras),
            self.preload_size / (1024 ** 3),
            self.preload_limit / (1024 ** 3),
            len(self.ready_indices),
            len(self.raw_queue),
            self.raw_size / (1024 ** 3),
            self.preload_raw_limit / (1024 ** 3),
        )

    def clear_buffers(self):
        self.stop_preloading()
        with self.preload_condition:
            self.raw_queue.clear()
            self.raw_size = 0
            self.prepared_cameras.clear()
            self.prepared_indices.clear()
            self.prepared_sizes.clear()
            self.preload_size = 0
            self.loading_indices.clear()
            self.ready_indices.clear()
            self.ready_counts.clear()
            self.preload_error = None
            self.preload_profile = self._new_preload_profile()
        gc.collect()

    def __len__(self):
        return len(self.cam_infos)

    def start_preloading(self):
        if self.preload_limit <= 0 or len(self.cam_infos) == 0:
            return

        with self.preload_condition:
            io_alive = self.io_thread is not None and self.io_thread.is_alive()
            decode_alive = any(thread.is_alive() for thread in self.decode_threads)
            if io_alive or decode_alive:
                return
            self.preload_stop = False
            self.preload_error = None
            self.io_thread = threading.Thread(target=self._io_worker, daemon=True)
            self.decode_threads = [
                threading.Thread(target=self._decode_worker, daemon=True)
                for _ in range(self.preload_decode_workers)
            ]
            self.io_thread.start()
            for thread in self.decode_threads:
                thread.start()

    def stop_preloading(self):
        threads = []
        with self.preload_condition:
            if self.io_thread is None and not self.decode_threads:
                return
            self.preload_stop = True
            self.preload_condition.notify_all()
            threads = ([self.io_thread] if self.io_thread is not None else []) + self.decode_threads

        for thread in threads:
            if thread is not threading.current_thread():
                thread.join()

        with self.preload_condition:
            self.io_thread = None
            self.decode_threads = []
            self.preload_stop = False

    def _io_worker(self):
        rng = random.Random()
        try:
            while True:
                with self.preload_condition:
                    if self.preload_stop:
                        return
                    while (
                        not self.preload_stop
                        and (
                            self._next_missing_index(rng) is None
                            or (
                                self.preload_raw_limit > 0
                                and self.raw_size >= self.preload_raw_limit
                            )
                        )
                    ):
                        self._fill_ready_indices()
                        self.preload_condition.wait(0.05)
                    if self.preload_stop:
                        return
                    index = self._next_missing_index(rng)
                    if index is None:
                        continue
                    self.loading_indices.add(index)

                try:
                    image_data, read_time = _image_bytes_from_file(self.cam_infos[index].image_path)
                except Exception as exc:
                    with self.preload_condition:
                        self.loading_indices.discard(index)
                        self.preload_error = exc
                        self.preload_condition.notify_all()
                    return
                raw_size = len(image_data)

                with self.preload_condition:
                    if self.preload_stop:
                        return
                    self.raw_queue.append((index, image_data, raw_size))
                    self.raw_size += raw_size
                    self._record_raw_read(raw_size, read_time)
                    self.preload_condition.notify_all()
        except Exception as exc:
            with self.preload_condition:
                self.preload_error = exc
                self.preload_condition.notify_all()

    def _fill_ready_indices(self):
        if not self.prepared_indices:
            return

        target = len(self.prepared_indices)
        while len(self.ready_indices) < target:
            index = self.ready_rng.choice(self.prepared_indices)
            self.ready_indices.append(index)
            self.ready_counts[index] = self.ready_counts.get(index, 0) + 1

    def _next_missing_index(self, rng):
        if len(self.prepared_cameras) + len(self.loading_indices) >= len(self.cam_infos):
            return None
        if self.preload_size >= self.preload_limit and self.prepared_cameras and not self._has_evictable_prepared():
            return None

        for _ in range(16):
            index = rng.randrange(len(self.cam_infos))
            if index not in self.prepared_cameras and index not in self.loading_indices:
                return index

        available = [
            index
            for index in range(len(self.cam_infos))
            if index not in self.prepared_cameras and index not in self.loading_indices
        ]
        if not available:
            return None
        return rng.choice(available)

    def _has_evictable_prepared(self):
        return any(self.ready_counts.get(index, 0) == 0 for index in self.prepared_indices)

    def _evict_prepared_until_fits(self, required_size):
        while self.preload_size + required_size > self.preload_limit and self.prepared_indices:
            evict_position = None
            for position, index in enumerate(self.prepared_indices):
                if self.ready_counts.get(index, 0) == 0:
                    evict_position = position
                    break

            if evict_position is None:
                return False

            index = self.prepared_indices.pop(evict_position)
            self.preload_size -= self.prepared_sizes.pop(index)
            del self.prepared_cameras[index]

        return self.preload_size + required_size <= self.preload_limit or not self.prepared_indices

    def _record_prepared_camera(self, index, camera, size):
        if not self._evict_prepared_until_fits(size):
            return False

        self.prepared_cameras[index] = camera
        self.prepared_indices.append(index)
        self.prepared_sizes[index] = size
        self.preload_size += size
        self.loading_indices.discard(index)
        self._fill_ready_indices()
        return True

    def _decode_worker(self):
        current_index = None
        try:
            while True:
                with self.preload_condition:
                    if self.preload_stop:
                        return
                    while not self.raw_queue:
                        if self.preload_stop:
                            return
                        if self.preload_error is not None:
                            return
                        self.preload_condition.wait()

                    index, image_data, raw_size = self.raw_queue.popleft()
                    current_index = index
                    self.raw_size -= raw_size
                    self.preload_condition.notify_all()

                camera, timings = _loadCam_from_bytes(
                    self.args,
                    index,
                    self.cam_infos[index],
                    self.resolution_scale,
                    image_data,
                    profile=True,
                )
                size = camera_cache_size(camera)

                with self.preload_condition:
                    if self.preload_stop:
                        return
                    while not self._record_prepared_camera(index, camera, size):
                        self.preload_condition.wait(0.05)
                        if self.preload_stop:
                            return
                    current_index = None
                    self._record_preload_load(size, timings)
                    self._maybe_report_preload_profile()
                    self.preload_condition.notify_all()
        except Exception as exc:
            with self.preload_condition:
                if current_index is not None:
                    self.loading_indices.discard(current_index)
                self.preload_error = exc
                self.preload_condition.notify_all()

    def next_random(self):
        if self.preload_limit <= 0:
            return self[random.randrange(len(self.cam_infos))]

        self.start_preloading()
        with self.preload_condition:
            wait_start = None
            while not self.ready_indices:
                self._fill_ready_indices()
                if self.ready_indices:
                    break
                if self.preload_error is not None:
                    raise RuntimeError("Camera preload worker failed") from self.preload_error
                if wait_start is None:
                    wait_start = time.perf_counter()
                self.preload_condition.wait()

            if wait_start is not None:
                self._record_preload_wait(time.perf_counter() - wait_start)

            index = self.ready_indices.popleft()
            ready_count = self.ready_counts[index] - 1
            if ready_count > 0:
                self.ready_counts[index] = ready_count
            else:
                del self.ready_counts[index]
            camera = self.prepared_cameras[index]
            self.preload_condition.notify_all()
            return camera

    def sample_random(self, count):
        count = min(count, len(self.cam_infos))
        return [self.next_random() for _ in range(count)]

    def __getitem__(self, index):
        return loadCam(self.args, index, self.cam_infos[index], self.resolution_scale)

def camera_to_JSON(id, camera : Camera):
    Rt = np.zeros((4, 4))
    Rt[:3, :3] = camera.R.transpose()
    Rt[:3, 3] = camera.T
    Rt[3, 3] = 1.0

    W2C = np.linalg.inv(Rt)
    pos = W2C[:3, 3]
    rot = W2C[:3, :3]
    serializable_array_2d = [x.tolist() for x in rot]
    camera_entry = {
        'id' : id,
        'img_name' : camera.image_name,
        'width' : camera.width,
        'height' : camera.height,
        'position': pos.tolist(),
        'rotation': serializable_array_2d,
        'fy' : fov2focal(camera.FovY, camera.height),
        'fx' : fov2focal(camera.FovX, camera.width)
    }
    return camera_entry

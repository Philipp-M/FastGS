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
from collections import OrderedDict
import numpy as np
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

def loadCam(args, id, cam_info, resolution_scale):
    with Image.open(cam_info.image_path) as image_file:
        image = image_file.copy()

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

    resized_image_rgb = PILtoTorch(image, resolution)

    gt_image = resized_image_rgb[:3, ...]
    loaded_mask = None

    if resized_image_rgb.shape[0] == 4:
        loaded_mask = resized_image_rgb[3:4, ...]

    return Camera(colmap_id=cam_info.uid, R=cam_info.R, T=cam_info.T, 
                  FoVx=cam_info.FovX, FoVy=cam_info.FovY, 
                  image=gt_image, gt_alpha_mask=loaded_mask,
                  image_name=cam_info.image_name, uid=id, data_device=args.data_device)

def cameraList_from_camInfos(cam_infos, resolution_scale, args):
    camera_list = []

    for id, c in enumerate(cam_infos):
        camera_list.append(loadCam(args, id, c, resolution_scale))

    return camera_list

class CameraDataset(torch.utils.data.Dataset):
    def __init__(self, cam_infos, resolution_scale, args):
        self.cam_infos = cam_infos
        self.resolution_scale = resolution_scale
        self.args = args
        self.cache_limit = parse_cache_size(getattr(args, "lru_cache", 0))
        self.cache = OrderedDict()
        self.cache_size = 0
        if self.cache_limit > 0:
            print(f"Camera LRU cache enabled: {self.cache_limit / (1024 ** 3):.2f} GiB")

    def clear_cache(self):
        self.cache.clear()
        self.cache_size = 0

    def __len__(self):
        return len(self.cam_infos)

    def __getitem__(self, index):
        if self.cache_limit <= 0:
            return loadCam(self.args, index, self.cam_infos[index], self.resolution_scale)

        if index in self.cache:
            camera, size = self.cache.pop(index)
            self.cache[index] = (camera, size)
            return camera

        camera = loadCam(self.args, index, self.cam_infos[index], self.resolution_scale)
        size = camera_cache_size(camera)

        if size <= self.cache_limit:
            self.cache[index] = (camera, size)
            self.cache_size += size
            while self.cache_size > self.cache_limit and self.cache:
                _, (_, evicted_size) = self.cache.popitem(last=False)
                self.cache_size -= evicted_size

        return camera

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

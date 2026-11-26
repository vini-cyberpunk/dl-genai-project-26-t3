import os
import urllib.request
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import timm

H, W = 128, 800
CLASSES = ["defect_a", "defect_b", "defect_c", "defect_d"]
DEFAULT_MIN_AREA = {"defect_a": 55, "defect_b": 98, "defect_c": 84, "defect_d": 266}


class SCSEModule(nn.Module):
    def __init__(self, ch, reduction=16):
        super().__init__()
        mid = max(ch // reduction, 4)
        self.cSE = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(ch, mid, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid, ch, 1),
            nn.Sigmoid(),
        )
        self.sSE = nn.Sequential(nn.Conv2d(ch, 1, 1), nn.Sigmoid())

    def forward(self, x):
        return x * self.cSE(x) + x * self.sSE(x)


class AnisotropicStripPooling(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        mid = out_ch // 4
        self.b1 = nn.Sequential(
            nn.Conv2d(in_ch, mid, 1, bias=False), nn.BatchNorm2d(mid), nn.ReLU(inplace=True)
        )
        self.b2 = nn.Sequential(
            nn.Conv2d(in_ch, mid, 1, bias=False), nn.BatchNorm2d(mid), nn.ReLU(inplace=True),
            nn.Conv2d(mid, mid, (1, 9), padding=(0, 4), bias=False), nn.BatchNorm2d(mid), nn.ReLU(inplace=True),
        )
        self.b3 = nn.Sequential(
            nn.Conv2d(in_ch, mid, 1, bias=False), nn.BatchNorm2d(mid), nn.ReLU(inplace=True),
            nn.Conv2d(mid, mid, (9, 1), padding=(4, 0), bias=False), nn.BatchNorm2d(mid), nn.ReLU(inplace=True),
        )
        self.b4 = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Conv2d(in_ch, mid, 1, bias=False),
            nn.BatchNorm2d(mid), nn.ReLU(inplace=True)
        )
        self.fuse = nn.Sequential(
            nn.Conv2d(mid * 4, out_ch, 1, bias=False), nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True)
        )

    def forward(self, x):
        h, w = x.shape[2:]
        f1 = self.b1(x)
        f2 = F.interpolate(self.b2(F.adaptive_avg_pool2d(x, (h, max(w // 4, 1)))), size=(h, w), mode="bilinear", align_corners=False)
        f3 = F.interpolate(self.b3(F.adaptive_avg_pool2d(x, (max(h // 2, 1), w))), size=(h, w), mode="bilinear", align_corners=False)
        f4 = F.interpolate(self.b4(x), size=(h, w), mode="bilinear", align_corners=False)
        return self.fuse(torch.cat([f1, f2, f3, f4], dim=1))


class DecoderBlockSCSE(nn.Module):
    def __init__(self, in_ch, skip_ch, out_ch):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch + skip_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )
        self.scse = SCSEModule(out_ch)

    def forward(self, x, skip=None):
        x = F.interpolate(x, scale_factor=2.0, mode="bilinear", align_corners=False)
        if skip is not None:
            if x.shape[2:] != skip.shape[2:]:
                x = F.interpolate(x, size=skip.shape[2:], mode="bilinear", align_corners=False)
            x = torch.cat([x, skip], dim=1)
        return self.scse(self.conv(x))


class StripSCSEPlusUNet(nn.Module):
    def __init__(self, backbone_name="seresnext50_32x4d", pretrained=False):
        super().__init__()
        self.encoder = timm.create_model(backbone_name, pretrained=pretrained, features_only=True, in_chans=1)
        chs = self.encoder.feature_info.channels()
        self.strip = AnisotropicStripPooling(chs[4], 256)
        self.dec4 = DecoderBlockSCSE(256, chs[3], 256)
        self.dec3 = DecoderBlockSCSE(256, chs[2], 128)
        self.dec2 = DecoderBlockSCSE(128, chs[1], 64)
        self.dec1 = DecoderBlockSCSE(64, chs[0], 32)
        self.final_up = nn.Sequential(
            nn.Upsample(scale_factor=2.0, mode="bilinear", align_corners=False),
            nn.Conv2d(32, 32, 3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )
        self.head = nn.Sequential(
            nn.Conv2d(32 + 128 + 256, 64, 3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 4, 1),
        )
        self.aux_d4 = nn.Conv2d(256, 4, 1)
        self.aux_d3 = nn.Conv2d(128, 4, 1)

        in_ref = 1 + 32 + 4
        self.ref_b1 = nn.Sequential(nn.Conv2d(in_ref, 16, 3, padding=1, dilation=1, bias=False), nn.BatchNorm2d(16), nn.SiLU(inplace=True))
        self.ref_b2 = nn.Sequential(nn.Conv2d(in_ref, 16, 3, padding=2, dilation=2, bias=False), nn.BatchNorm2d(16), nn.SiLU(inplace=True))
        self.ref_b4 = nn.Sequential(nn.Conv2d(in_ref, 16, 3, padding=4, dilation=4, bias=False), nn.BatchNorm2d(16), nn.SiLU(inplace=True))
        self.ref_fuse = nn.Sequential(
            nn.Conv2d(48, 32, 3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.SiLU(inplace=True),
            SCSEModule(32, reduction=8),
            nn.Conv2d(32, 4, 1),
        )
        nn.init.zeros_(self.ref_fuse[-1].weight)
        nn.init.zeros_(self.ref_fuse[-1].bias)

    def forward(self, x):
        f0, f1, f2, f3, f4 = self.encoder(x)
        b = self.strip(f4)
        d4 = self.dec4(b, f3)
        d3 = self.dec3(d4, f2)
        d2 = self.dec2(d3, f1)
        d1 = self.dec1(d2, f0)
        u0 = self.final_up(d1)
        if u0.shape[2:] != x.shape[2:]:
            u0 = F.interpolate(u0, size=x.shape[2:], mode="bilinear", align_corners=False)
        h_d3 = F.interpolate(d3, size=x.shape[2:], mode="bilinear", align_corners=False)
        h_d4 = F.interpolate(d4, size=x.shape[2:], mode="bilinear", align_corners=False)
        out_base = self.head(torch.cat([u0, h_d3, h_d4], dim=1))
        r_in = torch.cat([x, u0, out_base], dim=1)
        r_cat = torch.cat([self.ref_b1(r_in), self.ref_b2(r_in), self.ref_b4(r_in)], dim=1)
        return out_base + self.ref_fuse(r_cat)


class EdgeContrastPlusUNet(nn.Module):
    def __init__(self, base_plus):
        super().__init__()
        self.base = base_plus
        self.edge_ref = nn.Sequential(
            nn.Conv2d(10, 32, 3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.SiLU(inplace=True),
            nn.Conv2d(32, 32, 3, padding=2, dilation=2, bias=False),
            nn.BatchNorm2d(32),
            nn.SiLU(inplace=True),
            SCSEModule(32, reduction=8),
            nn.Conv2d(32, 4, 1),
        )
        nn.init.zeros_(self.edge_ref[-1].weight)
        nn.init.zeros_(self.edge_ref[-1].bias)
        sx = torch.tensor([[[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]]).unsqueeze(0) / 8.0
        sy = torch.tensor([[[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]]]).unsqueeze(0) / 8.0
        self.register_buffer("sobel_x", sx)
        self.register_buffer("sobel_y", sy)

    def _edge_features(self, x):
        m31 = F.avg_pool2d(x, kernel_size=31, stride=1, padding=15)
        dev = x - m31
        std = torch.sqrt(torch.clamp(F.avg_pool2d(x * x, 31, 1, 15) - m31 * m31, min=1e-6))
        gx = F.conv2d(x, self.sobel_x.to(x.dtype), padding=1)
        gy = F.conv2d(x, self.sobel_y.to(x.dtype), padding=1)
        gmag = torch.sqrt(gx * gx + gy * gy + 1e-6)
        return torch.cat([x, dev, std, gx.abs(), gy.abs(), gmag], dim=1)

    def forward(self, x):
        out_plus = self.base(x)
        ef = self._edge_features(x)
        return out_plus + self.edge_ref(torch.cat([out_plus, ef], dim=1))


def unwrap_state_dict(ckpt):
    if isinstance(ckpt, dict):
        for key in ("model", "state_dict", "model_state_dict", "net"):
            if key in ckpt and isinstance(ckpt[key], dict):
                ckpt = ckpt[key]
                break
    return {k.replace("module.", "", 1): v for k, v in ckpt.items()}


def infer_arch_and_backbone(state_dict, fallback_backbone="seresnext50_32x4d"):
    keys = list(state_dict.keys())
    is_edge = any(k.startswith("edge_ref.") or k.startswith("base.") for k in keys)
    prefix = "base.encoder." if is_edge else "encoder."
    enc_keys = [k[len(prefix):] for k in keys if k.startswith(prefix)]

    if any("denseblock" in k for k in enc_keys):
        backbone = "densenet201"
    elif any("blocks." in k or "conv_stem" in k for k in enc_keys):
        backbone = "efficientnet_b4"
    elif any(".se." in k for k in enc_keys):
        backbone = "seresnext50_32x4d"
    elif any("layer4." in k for k in enc_keys):
        backbone = "resnet50"
    else:
        backbone = fallback_backbone

    return is_edge, backbone


def download_checkpoint(url, cache_path="/tmp/surfaceguard_best_model.pt"):
    cache_file = Path(cache_path)
    if cache_file.exists() and cache_file.stat().st_size > 1_000_000:
        return str(cache_file)
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(url, str(cache_file))
    return str(cache_file)


def load_best_model(ckpt_path, backbone_override=None, device="cpu"):
    raw = torch.load(ckpt_path, map_location=device)
    sd = unwrap_state_dict(raw)
    is_edge, detected_backbone = infer_arch_and_backbone(sd)
    backbone = backbone_override or detected_backbone

    base = StripSCSEPlusUNet(backbone_name=backbone, pretrained=False)
    model = EdgeContrastPlusUNet(base) if is_edge else base
    missing, unexpected = model.load_state_dict(sd, strict=False)
    model.to(device).eval()

    arch_name = "EdgeContrastPlusUNet" if is_edge else "StripSCSEPlusUNet"
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    return model, {
        "arch": arch_name,
        "backbone": backbone,
        "params_m": round(n_params, 2),
        "missing_keys": len(missing),
        "unexpected_keys": len(unexpected),
    }


@torch.no_grad()
def predict_logits(model, gray_u8, infer_size=(224, 1344), use_tta=True, device="cpu"):
    if gray_u8.ndim == 3:
        gray_u8 = cv2.cvtColor(gray_u8, cv2.COLOR_RGB2GRAY)
    img_std = cv2.resize(gray_u8, (W, H), interpolation=cv2.INTER_LINEAR)
    x = torch.from_numpy(img_std.astype(np.float32) / 255.0).unsqueeze(0).unsqueeze(0).to(device)
    x_up = F.interpolate(x, size=infer_size, mode="bilinear", align_corners=False)

    if use_tta:
        views = [
            x_up,
            torch.flip(x_up, dims=[3]),
            torch.flip(x_up, dims=[2]),
            torch.flip(x_up, dims=[2, 3]),
        ]
        preds = []
        for idx, v in enumerate(views):
            out = model(v)
            if idx == 1:
                out = torch.flip(out, dims=[3])
            elif idx == 2:
                out = torch.flip(out, dims=[2])
            elif idx == 3:
                out = torch.flip(out, dims=[2, 3])
            preds.append(out)
        logits = torch.stack(preds, dim=0).mean(dim=0)
    else:
        logits = model(x_up)

    logits = F.interpolate(logits, size=(H, W), mode="bilinear", align_corners=False)
    return img_std, logits.squeeze(0).cpu().numpy()


def filter_small_components(mask_bool, min_area):
    if min_area <= 1 or not mask_bool.any():
        return mask_bool
    num_l, labels, stats, _ = cv2.connectedComponentsWithStats(mask_bool.astype(np.uint8), connectivity=8)
    if num_l <= 1:
        return mask_bool
    keep = stats[1:, cv2.CC_STAT_AREA] >= min_area
    if not np.any(keep):
        return np.zeros_like(mask_bool, dtype=bool)
    valid_ids = np.where(keep)[0] + 1
    return np.isin(labels, valid_ids)


def rle_encode(mask):
    pixels = mask.T.flatten().astype(np.uint8)
    if not pixels.any():
        return " "
    padded = np.concatenate([[0], pixels, [0]])
    runs = np.where(padded[1:] != padded[:-1])[0] + 1
    runs[1::2] -= runs[::2]
    return " ".join(str(x) for x in runs)


def render_overlay(gray_128x800, masks_4chw, alpha=0.45):
    rgb = cv2.cvtColor(gray_128x800, cv2.COLOR_GRAY2RGB).astype(np.float32)
    palette = [
        (239, 68, 68),   # defect_a: Red
        (250, 204, 21),  # defect_b: Yellow
        (6, 182, 212),   # defect_c: Cyan
        (34, 197, 94),   # defect_d: Green
    ]
    out = rgb.copy()
    for c, color in enumerate(palette):
        m = masks_4chw[c]
        if m.any():
            out[m] = (1.0 - alpha) * out[m] + alpha * np.array(color, dtype=np.float32)
    return np.clip(out, 0, 255).astype(np.uint8)

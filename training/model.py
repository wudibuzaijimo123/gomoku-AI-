"""
GomokuNanoNet: Compact KataGo-inspired AlphaZero Dual-Head Neural Network
- ~46K inference parameters (~92 KB in Float16!)
- 6 symmetry-invariant input planes (my stones, opp stones, last move, turn color, my threat map, opp threat map)
- 5x5 Stem + 5x Depthwise-Separable 5x5 ConvNeXt/SE Residual Blocks (receptive field 25x25 + global SE pooling!)
- Policy Head (225 logits) + Value Head (tanh scalar in [-1, 1])
- Training-only KataGo Auxiliary Heads: Opponent Next-Move Policy + Final Ownership Map (dropped at inference!)
- Exact BatchNorm folding for zero-overhead C++ OpenMP & Browser JS inference!
"""

import struct
import json
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

BOARD_SIZE = 15
NUM_CELLS = BOARD_SIZE * BOARD_SIZE
IN_CHANNELS = 6
BASE_CHANNELS = 40
MID_CHANNELS = 56
SE_HIDDEN = 16
NUM_BLOCKS = 5


class GlobalSEBlock(nn.Module):
    """KataGo-style Global Pooling / Squeeze-and-Excitation gate."""
    def __init__(self, channels: int, hidden: int = SE_HIDDEN):
        super().__init__()
        self.fc1 = nn.Linear(channels, hidden)
        self.fc2 = nn.Linear(hidden, channels)

    def forward(self, x):
        # Global average pool: [B, C]
        s = x.mean(dim=(2, 3))
        s = F.relu(self.fc1(s), inplace=True)
        s = torch.sigmoid(self.fc2(s)).unsqueeze(-1).unsqueeze(-1)
        return x * s


class NanoResBlock(nn.Module):
    """5x5 Depthwise-Separable Residual Block with Global Context Gate."""
    def __init__(self, channels: int = BASE_CHANNELS, mid_channels: int = MID_CHANNELS, se_hidden: int = SE_HIDDEN):
        super().__init__()
        self.dw = nn.Conv2d(channels, channels, kernel_size=5, padding=2, groups=channels, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.pw1 = nn.Conv2d(channels, mid_channels, kernel_size=1, bias=False)
        self.bn2 = nn.BatchNorm2d(mid_channels)
        self.se = GlobalSEBlock(mid_channels, se_hidden)
        self.pw2 = nn.Conv2d(mid_channels, channels, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(channels)

    def forward(self, x):
        h = F.relu(self.bn1(self.dw(x)), inplace=True)
        h = F.relu(self.bn2(self.pw1(h)), inplace=True)
        h = self.se(h)
        h = self.bn3(self.pw2(h))
        return F.relu(x + h, inplace=True)


class GomokuNanoNet(nn.Module):
    def __init__(
        self,
        in_channels: int = IN_CHANNELS,
        channels: int = BASE_CHANNELS,
        mid_channels: int = MID_CHANNELS,
        num_blocks: int = NUM_BLOCKS,
        se_hidden: int = SE_HIDDEN,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.channels = channels
        self.mid_channels = mid_channels
        self.num_blocks = num_blocks
        self.se_hidden = se_hidden

        # 5x5 stem captures 5-in-a-row geometry directly on layer 1
        self.stem_conv = nn.Conv2d(in_channels, channels, kernel_size=5, padding=2, bias=False)
        self.stem_bn = nn.BatchNorm2d(channels)

        self.blocks = nn.ModuleList([
            NanoResBlock(channels, mid_channels, se_hidden) for _ in range(num_blocks)
        ])

        # Policy head: 1x1 -> 3x3 -> 225 logits
        self.pol_conv1 = nn.Conv2d(channels, 16, kernel_size=1, bias=False)
        self.pol_bn1 = nn.BatchNorm2d(16)
        self.pol_conv2 = nn.Conv2d(16, 1, kernel_size=3, padding=1, bias=True)

        # Value head: 1x1 -> Global Avg+Max Pool (32) -> FC(32) -> FC(1) -> tanh
        self.val_conv1 = nn.Conv2d(channels, 16, kernel_size=1, bias=False)
        self.val_bn1 = nn.BatchNorm2d(16)
        self.val_fc1 = nn.Linear(32, 32)
        self.val_fc2 = nn.Linear(32, 1)

        # Training-only KataGo Auxiliary Heads (NOT exported for inference -> 0 runtime cost!)
        self.aux_opp_conv1 = nn.Conv2d(channels, 16, kernel_size=1, bias=False)
        self.aux_opp_bn1 = nn.BatchNorm2d(16)
        self.aux_opp_conv2 = nn.Conv2d(16, 1, kernel_size=3, padding=1, bias=True)
        self.aux_own_conv = nn.Conv2d(channels, 1, kernel_size=1, bias=True)

    def forward(self, x, return_aux: bool = False):
        h = F.relu(self.stem_bn(self.stem_conv(x)), inplace=True)
        for blk in self.blocks:
            h = blk(h)

        # Policy
        p = F.relu(self.pol_bn1(self.pol_conv1(h)), inplace=True)
        policy_logits = self.pol_conv2(p).flatten(1)  # [B, 225]

        # Value
        v = F.relu(self.val_bn1(self.val_conv1(h)), inplace=True)
        v_avg = v.mean(dim=(2, 3))
        v_max = v.amax(dim=(2, 3))
        v_cat = torch.cat([v_avg, v_max], dim=1)  # [B, 32]
        v_hid = F.relu(self.val_fc1(v_cat), inplace=True)
        value = torch.tanh(self.val_fc2(v_hid)).squeeze(-1)  # [B]

        if not return_aux:
            return policy_logits, value

        opp = F.relu(self.aux_opp_bn1(self.aux_opp_conv1(h)), inplace=True)
        aux_opp_logits = self.aux_opp_conv2(opp).flatten(1)  # [B, 225]
        aux_own = torch.tanh(self.aux_own_conv(h)).flatten(1)  # [B, 225]
        return policy_logits, value, aux_opp_logits, aux_own

    def inference_param_count(self) -> int:
        """Exact parameter count after folding BatchNorm and dropping auxiliary heads."""
        total = 0
        # stem: conv + folded bias
        total += self.stem_conv.weight.numel() + self.channels
        for blk in self.blocks:
            total += blk.dw.weight.numel() + self.channels
            total += blk.pw1.weight.numel() + self.mid_channels
            total += blk.se.fc1.weight.numel() + blk.se.fc1.bias.numel()
            total += blk.se.fc2.weight.numel() + blk.se.fc2.bias.numel()
            total += blk.pw2.weight.numel() + self.channels
        total += self.pol_conv1.weight.numel() + 16
        total += self.pol_conv2.weight.numel() + self.pol_conv2.bias.numel()
        total += self.val_conv1.weight.numel() + 16
        total += self.val_fc1.weight.numel() + self.val_fc1.bias.numel()
        total += self.val_fc2.weight.numel() + self.val_fc2.bias.numel()
        return total


def fold_conv_bn(conv: nn.Conv2d, bn: nn.BatchNorm2d):
    """Fold BatchNorm2d into Conv2d weight & bias for zero-overhead inference."""
    w = conv.weight.detach().float()
    b = conv.bias.detach().float() if conv.bias is not None else torch.zeros(w.shape[0], device=w.device)
    mean = bn.running_mean.detach().float()
    var = bn.running_var.detach().float()
    gamma = bn.weight.detach().float()
    beta = bn.bias.detach().float()
    eps = bn.eps
    scale = gamma / torch.sqrt(var + eps)
    w_folded = w * scale.view(-1, 1, 1, 1)
    b_folded = (b - mean) * scale + beta
    return w_folded.cpu().numpy().astype(np.float32), b_folded.cpu().numpy().astype(np.float32)


def export_folded_weights(model: GomokuNanoNet, path_f32: str, path_f16: str = None):
    """
    Export folded weights in exact deterministic binary format read by both C++ and Browser JS!
    Header (8 int32 = 32 bytes):
      magic = 0x474D4B31 ('GMK1')
      version = 1
      dtype = 0 (float32) or 1 (float16)
      in_channels, channels, mid_channels, se_hidden, num_blocks
    Followed by sequential tensors:
      stem_w [C, Cin, 5, 5], stem_b [C]
      for each block b in 0..B-1:
        dw_w [C, 1, 5, 5], dw_b [C]
        pw1_w [M, C], pw1_b [M]
        se1_w [SE, M], se1_b [SE]
        se2_w [M, SE], se2_b [M]
        pw2_w [C, M], pw2_b [C]
      pol1_w [16, C], pol1_b [16]
      pol2_w [1, 16, 3, 3], pol2_b [1]
      val1_w [16, C], val1_b [16]
      val_fc1_w [32, 32], val_fc1_b [32]
      val_fc2_w [1, 32], val_fc2_b [1]
    """
    model.eval()
    tensors = []

    def add(arr):
        tensors.append(np.ascontiguousarray(arr, dtype=np.float32).ravel())

    w, b = fold_conv_bn(model.stem_conv, model.stem_bn)
    add(w); add(b)

    for blk in model.blocks:
        w, b = fold_conv_bn(blk.dw, blk.bn1)
        add(w); add(b)
        w, b = fold_conv_bn(blk.pw1, blk.bn2)
        add(w); add(b)
        add(blk.se.fc1.weight.detach().cpu().numpy())
        add(blk.se.fc1.bias.detach().cpu().numpy())
        add(blk.se.fc2.weight.detach().cpu().numpy())
        add(blk.se.fc2.bias.detach().cpu().numpy())
        w, b = fold_conv_bn(blk.pw2, blk.bn3)
        add(w); add(b)

    w, b = fold_conv_bn(model.pol_conv1, model.pol_bn1)
    add(w); add(b)
    add(model.pol_conv2.weight.detach().cpu().numpy())
    add(model.pol_conv2.bias.detach().cpu().numpy())

    w, b = fold_conv_bn(model.val_conv1, model.val_bn1)
    add(w); add(b)
    add(model.val_fc1.weight.detach().cpu().numpy())
    add(model.val_fc1.bias.detach().cpu().numpy())
    add(model.val_fc2.weight.detach().cpu().numpy())
    add(model.val_fc2.bias.detach().cpu().numpy())

    flat = np.concatenate(tensors).astype(np.float32)
    assert len(flat) == model.inference_param_count(), f"Mismatch: {len(flat)} vs {model.inference_param_count()}"

    se_h = getattr(model, "se_hidden", SE_HIDDEN)
    magic = 0x314B4D47  # 'GMK1' little-endian
    if path_f32:
        header = struct.pack(
            "<8i", magic, 1, 0,
            model.in_channels, model.channels, model.mid_channels, se_h, model.num_blocks
        )
        with open(path_f32, "wb") as f:
            f.write(header)
            f.write(flat.tobytes())

    if path_f16:
        header16 = struct.pack(
            "<8i", magic, 1, 1,
            model.in_channels, model.channels, model.mid_channels, se_h, model.num_blocks
        )
        flat16 = np.clip(flat, -65000.0, 65000.0).astype(np.float16)
        with open(path_f16, "wb") as f:
            f.write(header16)
            f.write(flat16.tobytes())

    return len(flat)


if __name__ == "__main__":
    net = GomokuNanoNet()
    n_inf = net.inference_param_count()
    n_trn = sum(p.numel() for p in net.parameters())
    x = torch.randn(2, IN_CHANNELS, BOARD_SIZE, BOARD_SIZE)
    p, v, ao, aow = net(x, return_aux=True)
    print(f"GomokuNanoNet: inference_params={n_inf:,} (F16={n_inf*2/1024:.1f} KB), train_params={n_trn:,}")
    print(f"Shapes: policy={tuple(p.shape)}, value={tuple(v.shape)}, aux_opp={tuple(ao.shape)}, aux_own={tuple(aow.shape)}")

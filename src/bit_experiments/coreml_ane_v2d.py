"""Fixed-shape iOS 18 export and inference for dual-mode, frame-causal Whisper."""
from __future__ import annotations

import json
import math
import os
import tempfile
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import causal_fettuccine_whisper as cw
from .fettuccine_whisper import LoRAProjection, array_channel_groups


ARCHITECTURES = ("baseline_rank3", "stateful_rank3", "ane_bc1s")
ATTENTIONS = ("sdpa", "matmul4d")
QUANTIZATIONS = ("fp16", "w8", "w6_lut", "w6_mixed", "w4_lut", "w4_linear", "w4_mixed")
ENCODER = "CausalV2dEncoder.mlpackage"
DECODER = "WhisperV2dDecoder.mlpackage"


def _bc(x):
    return x.transpose(1, 2).unsqueeze(2)


def _seq(x):
    return x.squeeze(2).transpose(1, 2)


class LayerNormANE(nn.Module):
    """Per-frame channel normalization. Scaling commutes with centering and variance."""

    def __init__(self, norm):
        super().__init__()
        self.weight = nn.Parameter(norm.weight.detach().reshape(1, -1, 1, 1))
        self.bias = nn.Parameter(norm.bias.detach().reshape(1, -1, 1, 1))
        self.eps = norm.eps

    def forward(self, x):
        # Scaling before centering also avoids overflow in subtracting opposite signs.
        scaled = x * (1 / 16)
        # Subtract a nearby origin first: fp16 cannot represent 10000.125 as
        # the mean of 63 channels at 10000 and one channel at 10008.
        origin = (scaled.amax(1, keepdim=True) + scaled.amin(1, keepdim=True)) * .5
        shifted = scaled - origin
        centered = shifted - shifted.mean(1, keepdim=True)
        # Peak normalization bounds every square even at the finite fp16 limits.
        # The lower bound also keeps eps representable for constant frames.
        peak = centered.abs().amax(1, keepdim=True).clamp_min(1 / 16)
        unit = centered / peak
        inverse_scale = (1 / 16) / peak
        variance = unit.square().mean(1, keepdim=True)
        normalized = unit * torch.rsqrt(variance + self.eps * inverse_scale.square())
        return normalized * self.weight + self.bias


def _folded_weight(source):
    if isinstance(source, LoRAProjection):
        return source.base.weight + source.b.weight @ source.a.weight, source.base.bias
    return source.weight.detach(), source.bias


@torch.no_grad()
def fold_lora_modules(module):
    """Fold every nested projection in an evaluation model in place, preserving dtype and bias."""
    if module.training:
        raise ValueError("Fold LoRA only in evaluation mode")
    for name, child in list(module.named_children()):
        if isinstance(child, LoRAProjection):
            weight, _ = _folded_weight(child)
            linear = child.base
            linear.weight.copy_(weight)
            setattr(module, name, linear)
        else:
            fold_lora_modules(child)
    if hasattr(module, "_invalidate_learned_parameters_cache"):
        module._invalidate_learned_parameters_cache()
    return module


def _dense(source, bc):
    with torch.no_grad():
        weight, bias = _folded_weight(source)
        if bc:
            op = nn.Conv2d(weight.shape[1], weight.shape[0], 1, bias=bias is not None)
            weight = weight[:, :, None, None]
        else:
            op = nn.Linear(weight.shape[1], weight.shape[0], bias=bias is not None)
        op.weight = nn.Parameter(weight.detach(), requires_grad=False)
        if bias is not None:
            op.bias = nn.Parameter(bias.detach(), requires_grad=False)
        return op


def _conv(source, bc):
    kernel = source.kernel_size[0]
    if bc:
        conv = nn.Conv2d(source.in_channels, source.out_channels, (1, kernel), bias=source.bias is not None)
        weight = source.weight.unsqueeze(2)
    else:
        conv = nn.Conv1d(source.in_channels, source.out_channels, kernel, bias=source.bias is not None)
        weight = source.weight
    conv.weight = nn.Parameter(weight.detach(), requires_grad=False)
    if source.bias is not None:
        conv.bias = nn.Parameter(source.bias.detach(), requires_grad=False)
    return conv


def assert_identity_stem(encoder):
    for op in (encoder.conv1, encoder.conv2):
        weight = op.weight.detach()
        if (op.kernel_size != (1,) or op.stride != (1,) or op.padding != (0,)
                or op.groups != 1 or op.bias is not None or op.out_channels != op.in_channels
                or not torch.equal(weight[:, :, 0], torch.eye(op.in_channels, device=weight.device,
                                                               dtype=weight.dtype))):
            raise ValueError("Encoder stem must be a frozen pointwise identity")


def day_affine(model, day_id):
    """Physical-order weight blocks and native-order bias (including unseen-day identity)."""
    groups = array_channel_groups(model.in_channels)
    if model.day_input is None:
        blocks = torch.eye(groups.shape[1]).expand(len(groups), -1, -1).contiguous()
        bias = torch.zeros(model.in_channels)
    else:
        weight, bias = model.day_input.export_effective_affine(day_id)
        blocks = weight[groups[:, :, None], groups[:, None, :]]
    return blocks, bias.reshape(1, -1, 1, 1)


class ConvPair(nn.Module):
    def __init__(self, block, bc):
        super().__init__()
        self.convs = nn.ModuleList(_conv(block[i], bc) for i in (0, 4))
        self.norms = nn.ModuleList(LayerNormANE(block[i]) if bc else block[i] for i in (1, 5))

    def forward(self, x, halos, updated):
        for conv, norm in zip(self.convs, self.norms):
            if halos is None:
                joined = F.pad(x, (2, 0))
            else:
                joined = torch.cat((halos[len(updated)], x), dim=-1)
                updated.append(joined[..., -2:])
            x = F.gelu(norm(conv(joined)))
        return x


class Frontend(nn.Module):
    def __init__(self, model, bc):
        super().__init__()
        self.bc = bc
        self.channels = model.in_channels
        grid = model.augment.grid
        kernel = (-grid.square() / (2 * model.augment.eval_smooth_sd**2)).exp()
        self.register_buffer("smooth", (kernel / kernel.sum()).expand(self.channels, 1, 1, -1).contiguous())
        groups = array_channel_groups(self.channels)
        self.register_buffer("order", groups.flatten())
        self.register_buffer("inverse", groups.flatten().argsort())
        self.nblocks, self.block_size = groups.shape
        adapter = model.adapter
        self.center_tau = model.causal_input_center_tau_bins
        self.smooth_align = 64 if self.channels % 64 == 0 else 32
        self.smooth_frames = 6 + int(bool(self.center_tau))
        self.smooth_state_shape = (1, self.channels // self.smooth_align, self.smooth_frames, self.smooth_align)
        self.multiscale = isinstance(adapter, cw.MultiscaleCausalAdapter)
        if self.multiscale:
            self.adapter = adapter
            self.state_shapes = adapter.state_shapes()
            self.state_sizes = [c * t for c, t in self.state_shapes]
            self.unet_pad = -sum(self.state_sizes) % 32
            self.unet_state_shape = (1, (sum(self.state_sizes) + self.unet_pad) // 32, 1, 32)
            return
        self.down = nn.ModuleList(ConvPair(b, bc) for b in adapter.down)
        self.bottleneck = ConvPair(adapter.bottleneck, bc)
        self.up = nn.ModuleList(_conv(up[1], bc) for up in adapter.up)
        self.refine = nn.ModuleList(ConvPair(b, bc) for b in adapter.refine)
        self.project = _conv(adapter.project, bc)
        self.halo_channels = [conv.in_channels for pair in (*self.down, self.bottleneck, *self.refine)
                              for conv in pair.convs]
        # At the three finest upsampling levels the final pair is two copies of
        # one pointwise-projected coarse frame. Keep both skip samples and one
        # copy of those upsampled channels in each first refinement-conv halo.
        self.repeat_widths = {len(self.down)*2 + 2 + 2*i: up.out_channels
                              for i, up in enumerate(self.up) if i > 0 and up.out_channels % 2 == 0}
        self.packed_widths = [c - self.repeat_widths.get(i, 0)//2 for i, c in enumerate(self.halo_channels)]
        self.packed_total = sum(self.packed_widths)
        # ANE MLState IOSurface requires 64-byte (>=32 fp16) stride on the innermost dim.
        self.unet_pad = (-self.packed_total) % 32
        stored_unet = self.packed_total + self.unet_pad
        self.unet_align = 64 if stored_unet % 64 == 0 else 32
        self.unet_state_shape = (1, stored_unet // self.unet_align, 2, self.unet_align)

    def forward(self, spikes, valid, blocks, bias, smooth_halo=None, unet_halos=None):
        raw = spikes if self.bc else _bc(spikes)
        raw = raw * valid
        if smooth_halo is None:
            signal = F.pad(raw, (6, 0))
        else:
            previous = smooth_halo.transpose(2, 3).reshape(1, self.channels, self.smooth_frames)
            sh = previous[..., :6].unsqueeze(2)
            signal = torch.cat((sh, raw), dim=3)
        smoothed = F.conv2d(signal, self.smooth, groups=self.channels)
        smooth_state = signal[..., -6:].squeeze(2)
        if self.center_tau:
            prior = previous[..., 6:] if smooth_halo is not None else None
            seq, mean = cw.center_causal_inputs(_seq(smoothed * valid), self.center_tau, prior)
            smoothed = _bc(seq)
            smooth_state = torch.cat((smooth_state, mean), dim=2)
        next_smooth = smooth_state.reshape(1, self.channels // self.smooth_align,
                                           self.smooth_align, self.smooth_frames).transpose(2, 3)
        ordered = smoothed.index_select(1, self.order).reshape(self.nblocks, self.block_size, -1)
        h = (blocks @ ordered).reshape_as(smoothed).index_select(1, self.inverse)
        h = (h + bias) * valid
        if self.multiscale:
            state = None
            if unet_halos is not None:
                flat = unet_halos.reshape(1, -1)[:, :sum(self.state_sizes)]
                state = tuple(buf.reshape(1, c, t) for buf, (c, t) in
                              zip(flat.split(self.state_sizes, dim=1), self.state_shapes))
            neural, updated = self.adapter.run_padded(h.squeeze(2), state)
            neural = neural.unsqueeze(2) if self.bc else neural.transpose(1, 2)
            if state is None:
                return neural
            packed = torch.cat([buf.reshape(1, -1) for buf in updated], dim=1)
            return neural, next_smooth, F.pad(packed, (0, self.unet_pad)).reshape(self.unet_state_shape)
        if not self.bc:
            h = h.squeeze(2)
        halos = None
        if unet_halos is not None:
            packed = unet_halos.transpose(2, 3).reshape(1, -1, 1, 2)[:, :self.packed_total]
            if not self.bc:
                packed = packed.squeeze(2)
            halos = list(packed.split(self.packed_widths, dim=1))
            for i, width in self.repeat_widths.items():
                skip, single = halos[i].split((width, width//2), dim=1)
                repeated = single.reshape_as(skip[..., :1]).expand_as(skip)
                halos[i] = torch.cat((skip, repeated), dim=1)
        updated, skips = [], []
        for pair in self.down:
            h = pair(h, halos, updated)
            skips.append(h)
            h = h[..., ::2]
        h = self.bottleneck(h, halos, updated)
        for up, refine, skip in zip(self.up, self.refine, reversed(skips)):
            h = up(F.interpolate(h, scale_factor=(1., 2.) if self.bc else 2., mode="nearest"))
            h = refine(torch.cat((skip, h), dim=1), halos, updated)
        neural = self.project(h)
        if not self.bc:
            neural = neural.transpose(1, 2)
        if halos is None:
            return neural
        for i, width in self.repeat_widths.items():
            skip, repeated = updated[i].split(width, dim=1)
            packed_single = repeated[..., :1].reshape_as(skip[:, :width//2])
            updated[i] = torch.cat((skip, packed_single), dim=1)
        packed = torch.cat(updated, dim=1)
        if not self.bc:
            packed = packed.unsqueeze(2)
        if self.unet_pad:
            packed = F.pad(packed, (0, 0, 0, 0, 0, self.unet_pad))
        next_unet = packed.reshape(1, self.unet_state_shape[1], self.unet_align, 2).transpose(2, 3)
        return neural, next_smooth, next_unet


class Attention(nn.Module):
    def __init__(self, source, bc, impl, *, cross=False):
        super().__init__()
        self.bc, self.impl = bc, impl
        self.heads, self.dim = source.num_heads, source.head_dim
        self.q_proj = _dense(source.q_proj, bc)
        self.out_proj = _dense(source.out_proj, bc)
        if not cross:
            self.k_proj = _dense(source.k_proj, bc)
            self.v_proj = _dense(source.v_proj, bc)

    def split(self, x):
        if self.bc:
            return x.reshape(x.size(0), self.heads, self.dim, -1).transpose(2, 3)
        return x.reshape(x.size(0), -1, self.heads, self.dim).transpose(1, 2)

    def kv(self, x):
        return self.split(self.k_proj(x)), self.split(self.v_proj(x))

    def forward(self, x, k, v, mask, *, beam_packed=False):
        q = self.split(self.q_proj(x))
        if beam_packed:
            # Pack [1, H, B, D] -> [1, H*B, 1, D] so batch=1 holds everywhere on ANE.
            beams = q.shape[2]
            q_in = q.reshape(1, self.heads * beams, 1, self.dim)
            k_in = k.reshape(1, self.heads * beams, -1, self.dim)
            v_in = v.reshape(1, self.heads * beams, -1, self.dim)
        else:
            q_in, k_in, v_in = q, k, v
        if self.impl == "sdpa":
            y = F.scaled_dot_product_attention(q_in, k_in, v_in, attn_mask=mask)
        else:
            scores = (q_in * (self.dim ** -0.5)) @ k_in.transpose(-1, -2)
            y = (scores + mask).softmax(-1) @ v_in
        if beam_packed:
            y = y.reshape(1, self.heads, beams, self.dim)
        if self.bc:
            y = y.transpose(2, 3).reshape_as(x)
        else:
            y = y.transpose(1, 2).reshape_as(x)
        return self.out_proj(y)


class Layer(nn.Module):
    def __init__(self, source, bc, impl):
        super().__init__()
        norm = LayerNormANE if bc else lambda x: x
        self.self_attn = Attention(source.self_attn, bc, impl)
        self.self_norm = norm(source.self_attn_layer_norm)
        self.ff_norm = norm(source.final_layer_norm)
        self.fc1, self.fc2 = _dense(source.fc1, bc), _dense(source.fc2, bc)
        self.activation = source.activation_fn
        if hasattr(source, "encoder_attn"):
            self.cross_attn = Attention(source.encoder_attn, bc, impl, cross=True)
            self.cross_norm = norm(source.encoder_attn_layer_norm)

    def ffn(self, x):
        return x + self.fc2(self.activation(self.fc1(self.ff_norm(x))))


def _push_chunk(cache, chunk):
    """Keep the four sinks and append one fixed 16-frame quantum."""
    return torch.cat((cache[:, :, :4], cache[:, :, 20:], chunk), dim=2)


class Encoder(nn.Module):
    def __init__(self, model, bc, impl):
        super().__init__()
        if (model.unet_causal_mode not in cw.FRAME_CAUSAL_MODES or model.prefix_sink_bins < 1
                or (model.lookahead_bins, model.chunk_bins) != (0, 16)):
            raise ValueError("Expected a zero-lookahead 16-bin frame_ln encoder with prefix sinks")
        self.adapter_ctc = model.ctc_tap == "adapter"
        self.single_gelu = getattr(model, "neural_entry_mode", "double_gelu") == "single_gelu"
        enc = model.whisper.model.encoder
        assert_identity_stem(enc)
        self.bc = bc
        self.frontend = Frontend(model, bc)
        self.layers = nn.ModuleList(Layer(layer, bc, impl) for layer in enc.layers)
        self.norm = LayerNormANE(enc.layer_norm) if bc else enc.layer_norm
        self.ctc_head = nn.Sequential(LayerNormANE(model.ctc_head[0]) if bc else model.ctc_head[0],
                                      _dense(model.ctc_head[1], bc))
        self.register_buffer("embed_positions", enc.embed_positions.weight.detach())
        self.register_buffer("prefix_sink", model.prefix_sink.detach())
        self.register_buffer("mode_embedding", _mode_weights(model).detach())
        decoder = model.whisper.model.decoder
        self.cross_k = nn.ModuleList(_dense(l.encoder_attn.k_proj, bc) for l in decoder.layers)
        self.cross_v = nn.ModuleList(_dense(l.encoder_attn.v_proj, bc) for l in decoder.layers)

    def cross(self, x):
        # Production Base and Small have the same head geometry on both sides.
        split = self.layers[0].self_attn.split
        return tuple(torch.cat([split(proj(x)) for proj in group], 0) for group in (self.cross_k, self.cross_v))

    def positioned(self, x, positions, mode):
        pos = self.embed_positions.index_select(0, positions).unsqueeze(0)
        embedding = self.mode_embedding[mode].view(1, 1, -1)
        return x + (_bc(pos) if self.bc else pos) + (_bc(embedding) if self.bc else embedding)

    def stack(self, x, mask, keys=None, values=None):
        next_k, next_v = [], []
        for i, layer in enumerate(self.layers):
            y = layer.self_norm(x)
            k, v = layer.self_attn.kv(y)
            if keys is not None:
                k = _push_chunk(keys[i:i + 1], k)
                v = _push_chunk(values[i:i + 1], v)
            next_k.append(k)
            next_v.append(v)
            x = layer.ffn(x + layer.self_attn(y, k, v, mask))
        return self.norm(x), torch.cat(next_k, 0), torch.cat(next_v, 0)

    def sinks(self):
        sink = self.prefix_sink
        positions = torch.arange(sink.shape[1], device=sink.device)
        x = self.positioned(_bc(sink) if self.bc else sink, positions, 0)
        hidden, k, v = self.stack(x, sink.new_zeros(1, 1, 1, len(positions)))
        ck, cv = self.cross(hidden)
        return dict(enc_k_cache=k, enc_v_cache=v, cross_k_cache=ck, cross_v_cache=cv)

    def stream(self, spikes, chunk_pos_embed, valid, blocks, bias, mask, smooth, halos, keys, values):
        neural, smooth, halos = self.frontend(spikes, valid, blocks, bias, smooth, halos)
        entry = F.gelu(neural) if self.single_gelu else F.gelu(F.gelu(neural))
        x = entry + chunk_pos_embed
        hidden, keys, values = self.stack(x, mask, keys, values)
        ck, cv = self.cross(hidden)
        logits = self.ctc_head(neural if self.adapter_ctc else hidden)
        blank = (_seq(logits) if self.bc else logits).softmax(-1)[:, :, cw.CTC_BLANK_ID]
        return ck, cv, blank, _seq(hidden) if self.bc else hidden, smooth, halos, keys, values

    def forward(self, spikes, valid_mask, day_blocks, day_bias, attn_mask):
        neural = self.frontend(spikes, valid_mask, day_blocks, day_bias)
        seq = _seq(neural) if self.bc else neural
        entry = F.gelu(seq) if self.single_gelu else F.gelu(F.gelu(seq))
        x = torch.cat((self.prefix_sink, entry), dim=1)
        positions = torch.arange(x.shape[1], device=x.device)
        x = self.positioned(_bc(x) if self.bc else x, positions, 1)
        hidden, _, _ = self.stack(x, attn_mask)
        # Reference encoder zeros invalid hidden rows before cross-V (with bias).
        valid = F.relu(attn_mask + 1.)
        hidden = hidden * (valid if self.bc else valid.reshape(1, -1, 1))
        ck, cv = self.cross(hidden)
        return ck, cv, _seq(hidden) if self.bc else hidden


class TiedVocabulary(nn.Module):
    """Gather from the exact convolution weight tensor used to score each shard."""

    def __init__(self, source, bc):
        super().__init__()
        self.bc = bc
        self.vocab, self.dim = source.shape
        padded_size = math.ceil(self.vocab / 32) * 32
        padded = F.pad(source.detach(), (0, 0, 0, padded_size - self.vocab))
        # Preserve four shards on small fixtures as well as the English Whisper table.
        stride = min(16384, math.ceil(padded_size / 4 / 32) * 32) if self.vocab < 49152 else 16384
        self.proj_out = nn.ModuleList()
        for weight in padded.split(stride):
            if bc:
                proj = nn.Conv2d(self.dim, len(weight), 1, bias=False)
                weight = weight[:, :, None, None]
            else:
                proj = nn.Linear(self.dim, len(weight), bias=False)
            proj.weight = nn.Parameter(weight, requires_grad=False)
            self.proj_out.append(proj)

    def embed(self, ids):
        # The host has checked the vocabulary bounds. At each boundary the
        # next shard replaces the current choice for every ID to its right.
        flat = ids.reshape(-1)
        first = self.proj_out[0].weight
        start = first.shape[0]
        selected = first.index_select(0, flat.clamp_max(start - 1)).reshape(-1, self.dim)
        for proj in self.proj_out[1:]:
            size = proj.weight.shape[0]
            local = flat - start
            candidate = proj.weight.index_select(0, local.clamp(0, size - 1)).reshape(-1, self.dim)
            selected = torch.where((local >= 0).unsqueeze(1), candidate, selected)
            start += size
        return selected.reshape(ids.shape[0], ids.shape[1], self.dim)

    def forward(self, x):
        return torch.cat([_seq(proj(x)) if self.bc else proj(x) for proj in self.proj_out], dim=-1)[..., :self.vocab]


class Decoder(nn.Module):
    def __init__(self, model, bc, impl):
        super().__init__()
        dec = model.whisper.model.decoder
        weight = dec.embed_tokens.weight
        if not torch.equal(weight, model.whisper.proj_out.weight):
            raise ValueError("Decoder token embedding and lexical projection must be tied")
        self.bc = bc
        self.vocabulary = TiedVocabulary(weight, bc)
        self.layers = nn.ModuleList(Layer(layer, bc, impl) for layer in dec.layers)
        self.norm = LayerNormANE(dec.layer_norm) if bc else dec.layer_norm

    def decode(self, tokens, pos_embed, self_mask, cross_mask, parents, ck, cv, sk, sv, *, prefill, beams):
        # Self cache layout [layers*heads, beam, time, head_dim] stays rank four.
        # Keep batch=1 everywhere (packing 3 beams along spatial axis S=3) so ANE
        # executes Conv2d/LayerNormANE/cross_attn with 1x cross-KV memory read.
        ids = tokens.reshape(1, -1)
        embedded = self.vocabulary.embed(ids)
        x = (_bc(embedded) if self.bc else embedded) + pos_embed
        if beams == 3:
            def _permute(cache):
                shifted = cache[:, :, 1:, :]
                b0, b1, b2 = shifted[:, 0:1], shifted[:, 1:2], shifted[:, 2:3]
                return torch.cat([
                    parents[b, 0] * b0 + parents[b, 1] * b1 + parents[b, 2] * b2
                    for b in range(3)
                ], dim=1)
            sk = _permute(sk)
            sv = _permute(sv)
        next_k, next_v = [], []
        for i, layer in enumerate(self.layers):
            y = layer.self_norm(x)
            k, v = layer.self_attn.kv(y)
            h = layer.self_attn.heads
            stored = []
            for history, addition in ((sk, k), (sv, v)):
                slots = history[i*h:(i+1)*h]
                if prefill:
                    addition = addition.transpose(0, 1)
                    active = F.pad(addition, (0, 0, slots.shape[2] - addition.shape[2], 0))
                    slots = active.expand(-1, 3, -1, -1)
                    attn_kv = active.transpose(0, 1)
                elif beams == 1:
                    addition = addition.transpose(0, 1)
                    active = torch.cat((slots[:, :1, 1:], addition), dim=2)
                    slots = torch.cat((active, slots[:, 1:]), dim=1)
                    attn_kv = active.transpose(0, 1)
                else:
                    # addition is [1, H, 3, D] -> [H, 3, 1, D]
                    addition = addition.squeeze(0).unsqueeze(2)
                    slots = torch.cat((slots, addition), dim=2)
                    attn_kv = slots
                stored.append((slots, attn_kv))
            next_k.append(stored[0][0])
            next_v.append(stored[1][0])
            x = x + layer.self_attn(y, stored[0][1], stored[1][1], self_mask, beam_packed=(beams == 3))
            x = x + layer.cross_attn(layer.cross_norm(x), ck[i:i+1], cv[i:i+1], cross_mask)
            x = layer.ffn(x)
        if prefill:
            # Host right-aligns the prompt. Only its last token needs logits.
            x = x[..., -1:] if self.bc else x[:, -1:]
        logits = self.vocabulary(self.norm(x))
        return logits, torch.cat(next_k, 0), torch.cat(next_v, 0)


class Function(nn.Module):
    """One conversion unit. Explicit tensor I/O is the rank-three host-cache control."""

    def __init__(self, name, network, states, stateful, input_names, outputs, updates):
        super().__init__()
        self.name, self.network, self.stateful = name, network, stateful
        self.states = dict(states)
        self.input_names = list(input_names)
        self.outputs = list(outputs)
        self.updates = list(updates)
        if stateful:
            for key, shape in states.items():
                self.register_buffer(key, torch.zeros(shape))

    def forward(self, *args):
        n = len(self.input_names)
        inputs = args[:n]
        state = [getattr(self, key) for key in self.states] if self.stateful else list(args[n:])
        if self.name == "pass2_bidir":
            return self.network(*inputs)
        if self.name == "causal_step":
            result = self.network.stream(*inputs, *state)
            outs, updates = result[:4], result[4:]
        elif self.name == "ingest_cross_chunk":
            ck, cv = inputs
            updates = (_push_chunk(state[0], ck), _push_chunk(state[1], cv))
            # Keep all four shared decoder states in the function ABI.
            outs = (torch.stack((state[2][0, 0, 0, 0], state[3][0, 0, 0, 0])),)
        else:
            prefill = self.name == "prefill"
            beams = 3 if self.name == "decode_step_b3" else 1
            parents = inputs[4] if beams == 3 else None
            logits, sk, sv = self.network.decode(*inputs[:4], parents, *state, prefill=prefill, beams=beams)
            outs, updates = (logits.squeeze(0) if beams == 3 else logits.squeeze(1),), (sk, sv)
        if self.stateful:
            for name, value in zip(self.updates, updates):
                buf = getattr(self, name)
                if name in ("enc_k_cache", "enc_v_cache", "cross_k_cache", "cross_v_cache"):
                    buf[:, :, 4:, :] = value[:, :, 4:, :]
                else:
                    buf[:] = value + buf * 0.0
            return outs[0] if len(outs) == 1 else outs
        return (*outs, *updates)

    @property
    def output_names(self):
        return self.outputs if self.stateful else self.outputs + ["next_" + name for name in self.updates]


def build_functions(model, arch_variant, attn_impl, *, pass2_bins=1536, prefill_len=32, cache_size=128,
                    encoder_only=False):
    if arch_variant not in ARCHITECTURES or attn_impl not in ATTENTIONS:
        raise ValueError("Unknown architecture or attention implementation")
    if model.training or model.condition != "zero_shot":
        raise ValueError("Export requires an evaluation model configured for zero_shot")
    c = model.in_channels
    cfg = model.whisper.config
    d, l, h, length = cfg.d_model, cfg.encoder_layers, cfg.encoder_attention_heads, model.max_source_positions
    if (cfg.decoder_layers, cfg.decoder_attention_heads) != (l, h):
        raise ValueError("Expected matched encoder and decoder geometry")
    # The reference network can evaluate arbitrary sinks. Core ML state
    # functions and their schema-2 masks use a fixed four-sink ABI.
    if model.prefix_sink_bins != 4:
        raise ValueError("Core ML functions require four sinks")
    if not (0 < pass2_bins <= length - 4 and pass2_bins % 16 == 0 and
            0 < prefill_len <= cache_size <= cfg.max_target_positions):
        raise ValueError("Invalid fixed context or prompt geometry")
    bc, stateful = arch_variant == "ane_bc1s", arch_variant != "baseline_rank3"
    encoder = Encoder(model, bc, attn_impl)
    zeros = torch.zeros
    def spikes(t):
        return zeros(1, c, 1, t) if bc else zeros(1, t, c)
    def positions(t):
        return zeros(1, d, 1, t) if bc else zeros(1, t, d)
    blocks, bias = day_affine(model, -1)
    kshape = (l, h, length, d // h)
    selfshape = (l*h, 3, cache_size, d // h)
    enc_states = dict(smooth_halo=encoder.frontend.smooth_state_shape,
                      unet_halos=encoder.frontend.unet_state_shape,
                      enc_k_cache=kshape, enc_v_cache=kshape)
    dec_states = dict(cross_k_cache=kshape, cross_v_cache=kshape, self_k_cache=selfshape, self_v_cache=selfshape)
    common = dict(day_blocks=blocks, day_bias=bias)
    i32 = lambda n: torch.zeros(n, dtype=torch.int32)
    funcs = {}
    def add(name, net, states, example, outputs, updates=()):
        func = Function(name, net, states, stateful and bool(states), example, outputs, updates).eval()
        if not func.stateful:
            example = {**example, **{k: zeros(shape) for k, shape in states.items()}}
        funcs[name] = func, example
    add("causal_step", encoder, enc_states, dict(chunk_spikes=spikes(16), chunk_pos_embed=positions(16),
        valid_mask=torch.ones(1, 1, 1, 16), **common, attn_mask=zeros(1, 1, 16, length)),
        ["chunk_cross_k", "chunk_cross_v", "ctc_blank_prob", "encoder_hidden"], enc_states)
    if model.mode_embedding is not None:
        add("pass2_bidir", encoder, {}, dict(spikes=spikes(pass2_bins), valid_mask=torch.ones(1, 1, 1, pass2_bins),
            **common, attn_mask=zeros(1, 1, 1, pass2_bins+4)), ["pass2_cross_k", "pass2_cross_v", "encoder_hidden"])
    if encoder_only:
        if "pass2_bidir" not in funcs or not bc or attn_impl != "matmul4d":
            raise ValueError("Hybrid export requires a dual-mode BC1S encoder using matmul4d")
        return funcs
    decoder = Decoder(model, bc, attn_impl)
    add("ingest_cross_chunk", None, dec_states, dict(chunk_cross_k=zeros(l, h, 16, d//h),
        chunk_cross_v=zeros(l, h, 16, d//h)), ["beam_cache_probe"], list(dec_states)[:2])
    cross_mask = zeros(1, 1, 1, length)
    add("prefill", decoder, dec_states, dict(tokens=i32(prefill_len), prefill_pos_embed=positions(prefill_len),
        self_mask=zeros(1, 1, prefill_len, cache_size), cross_mask=cross_mask),
        ["logits"], list(dec_states)[2:])
    for beams in (1, 3):
        example = dict(tokens=i32(beams), pos_embed=positions(1), self_mask=zeros(1, 1, 1, cache_size), cross_mask=cross_mask)
        if beams == 3:
            example["parent_matrix"] = torch.eye(3)
        add(f"decode_step_b{beams}", decoder, dec_states, example, ["logits"], list(dec_states)[2:])
    return funcs


@lru_cache(maxsize=1)
def _static_state_writes_check_pass():
    """Verify every emitted slice_update has static constant bounds (ANE-safe; no dynamic slices)."""
    from coremltools.converters.mil.mil.passes.graph_pass import AbstractGraphPass
    from coremltools.converters.mil.mil.passes.pass_registry import register_pass

    @register_pass(namespace="bit_v2d")
    class check_static_state_slices(AbstractGraphPass):
        def apply(self, prog):
            for block in prog.functions.values():
                for op in list(block.operations):
                    if op.op_type != "slice_update":
                        continue
                    if (op.begin.val is None or op.end.val is None
                            or not np.all(op.stride.val == 1) or np.any(op.squeeze_mask.val)):
                        raise ValueError(f"Unexpected dynamic slice_update: {op.name}")

    return "bit_v2d::check_static_state_slices"


def convert_function(func, example):
    """Trace in float32 on CPU; Core ML owns the fp16 state and execution graph."""
    import coremltools as ct
    with torch.no_grad():
        traced = torch.jit.trace(func.eval(), tuple(example.values()), check_trace=False)
    def tensor(name, value):
        return ct.TensorType(name=name, shape=tuple(value.shape),
                             dtype=np.int32 if value.dtype == torch.int32 else np.float16)
    states = [ct.StateType(name=name, wrapped_type=ct.TensorType(shape=tuple(shape), dtype=np.float16))
              for name, shape in func.states.items()] if func.stateful else []
    pipeline = ct.PassPipeline()
    pipeline.insert_pass(0, _static_state_writes_check_pass())
    pipeline.set_options("common::const_deduplication", {"const_threshold": 1})
    # Retain the source projection weights. Folding the norm's 1/16 into its
    # preceding convolution renames the sensitive first stage and changes fp16 rounding.
    pipeline.remove_passes({"common::fuse_conv_scale"})
    # Keep explicitly selected matmul4d graphs distinct from native SDPA.
    if "common::scaled_dot_product_attention_sliced_q" in pipeline.passes:
        pipeline.remove_passes({"common::scaled_dot_product_attention_sliced_q"})
    outputs = [ct.TensorType(name=name, dtype=np.float16)
               for name in func.output_names]
    return ct.convert(traced, inputs=[tensor(k, v) for k, v in example.items()], outputs=outputs,
                      states=states, minimum_deployment_target=ct.target.iOS18, convert_to="mlprogram",
                      compute_precision=ct.precision.FLOAT16, compute_units=ct.ComputeUnit.CPU_ONLY,
                      pass_pipeline=pipeline, skip_model_load=True)


def _scalar_kmeans(weight, bits):
    """Deterministic scalar Lloyd iterations on the histogram of binary16 values."""
    # A 16-bit histogram bounds the working set even for a 16,384 x 768 vocabulary shard.
    half = np.ascontiguousarray(weight, dtype=np.float16)
    codes = half.view(np.uint16).ravel()
    counts = np.bincount(codes, minlength=65536)
    used = np.flatnonzero(counts).astype(np.uint16)
    used = used[np.argsort(used.view(np.float16))]
    values, frequencies = used.view(np.float16).astype(np.float64), counts[used]
    n = 1 << bits
    cdf = frequencies.cumsum()
    centers = values[np.searchsorted(cdf, (np.arange(n) + .5) * cdf[-1] / n)]
    for _ in range(64):
        labels = np.searchsorted((centers[1:] + centers[:-1]) * .5, values)
        mass = np.bincount(labels, weights=frequencies, minlength=n)
        sums = np.bincount(labels, weights=values*frequencies, minlength=n)
        updated = np.divide(sums, mass, out=centers.copy(), where=mass > 0)
        if np.array_equal(updated.astype(np.float16), centers.astype(np.float16)):
            break
        centers = updated
    lut = centers.astype(weight.dtype)
    rounded = lut.astype(np.float64)
    lookup = np.zeros(65536, dtype=np.uint8)
    lookup[used] = np.searchsorted((rounded[1:] + rounded[:-1]) * .5, values)
    return lut, lookup[codes]


def compress_function(model, quant):
    from .coreml_ane_quant import compress_function_v2
    return compress_function_v2(model, quant)


def _describe_features(features):
    from coremltools.proto import FeatureTypes_pb2 as ft
    kinds = {ft.ArrayFeatureType.FLOAT16: "float16", ft.ArrayFeatureType.INT32: "int32"}
    return {f.name: {"shape": list(f.type.multiArrayType.shape),
                     "dtype": kinds[f.type.multiArrayType.dataType]} for f in features}


def _mode_weights(model):
    if model.mode_embedding is not None:
        return model.mode_embedding.weight
    return model.prefix_sink.new_zeros(2, model.whisper.config.d_model)


def position_tables(model):
    """Host-side lookups. Sum encoder position and mode before rounding for Core ML."""
    return {name: weight.detach().cpu().float().numpy() for name, weight in (
        ("enc_embed_positions", model.whisper.model.encoder.embed_positions.weight),
        ("dec_embed_positions", model.whisper.model.decoder.embed_positions.weight),
        ("mode_embedding", _mode_weights(model)))}


@torch.no_grad()
def export_bundle(model, directory, tokenizer_meta, provenance, *, arch_variant="ane_bc1s", attn_impl="matmul4d",
                  quant="fp16", pass2_bins=1536, prefill_len=32, cache_size=128, encoder_only=False):
    """Convert and deduplicate functions. Hybrid packing can omit all decoder conversion."""
    import coremltools as ct
    directory = Path(directory)
    if directory.exists() and any(directory.iterdir()):
        raise FileExistsError(f"Output directory is occupied: {directory}")
    directory.parent.mkdir(parents=True, exist_ok=True)
    cfg = model.whisper.config
    funcs = build_functions(model, arch_variant, attn_impl, pass2_bins=pass2_bins,
                            prefill_len=prefill_len, cache_size=cache_size, encoder_only=encoder_only)
    from .coreml_ane_quant import quant_metadata
    manifest = dict(provenance, schema_version=2, split="val", arch_variant=arch_variant, attn_impl=attn_impl,
                    quant=quant, functions={}, d_model=cfg.d_model, n_layers=cfg.encoder_layers,
                    n_heads=cfg.encoder_attention_heads, in_channels=model.in_channels, chunk_bins=16,
                    prefix_sink_bins=4, max_source_positions=model.max_source_positions,
                    neural_capacity=model.max_source_positions-4, pass2_max_bins=pass2_bins if "pass2_bidir" in funcs else 0,
                    prefill_len=prefill_len, cache_size=cache_size, vocab_size=cfg.vocab_size,
                    coremltools_version=ct.__version__, deployment_target="iOS18",
                    sink_seed_precision="merged PyTorch float32 rounded to float16",
                    quantization=quant_metadata(quant))
    with tempfile.TemporaryDirectory(dir=directory.parent) as tmp:
        tmp = Path(tmp)
        out = tmp / "bundle"
        out.mkdir()
        packages = (ENCODER,) if encoder_only else (ENCODER, DECODER)
        descriptors = {p: ct.utils.MultiFunctionDescriptor() for p in packages}
        for name, (func, example) in funcs.items():
            single = compress_function(convert_function(func, example), quant)
            path = str(tmp / (name + ".mlpackage"))
            single.save(path)
            package = ENCODER if name in ("causal_step", "pass2_bidir") else DECODER
            descriptors[package].add_function(path, "main", name)
            desc = single.get_spec().description
            manifest["functions"][name] = dict(package=package, function_name=name,
                inputs=_describe_features(desc.input), outputs=_describe_features(desc.output),
                states=({k: dict(shape=list(v), dtype="float16") for k, v in func.states.items()}
                        if func.stateful else {}))
            del single
        for package, descriptor in descriptors.items():
            descriptor.default_function_name = "causal_step" if package == ENCODER else "prefill"
            ct.utils.save_multifunction(descriptor, str(out/package))
        encoder = funcs["causal_step"][0].network
        np.savez(out/"sink_states.npz", **position_tables(model), **{key: value.detach().numpy().astype(np.float16)
                                           for key, value in encoder.sinks().items()})
        days = list(model.day_input.day_ids) if model.day_input is not None else []
        with (out/"day_affines.bin").open("wb") as stream:
            for day in days:
                for tensor in day_affine(model, day):
                    tensor.detach().numpy().astype("<f2").tofile(stream)
        manifest["day_affines"] = dict(day_ids=days, dtype="<f2", layout="day-major blocks then native bias",
                                       channel_order=encoder.frontend.order.tolist())
        (out/"tokenizer_meta.json").write_text(json.dumps(tokenizer_meta))
        (out/"bundle_manifest.json").write_text(json.dumps(manifest, indent=2))
        os.replace(out, directory)
    return manifest


def _explicit_state_package(source, destination):
    """Expose final state writes as tensor I/O for CPU-only validation of the emitted MIL.

    This uses the public model specification and copies its existing weight archive.
    Every numerical op is retained unchanged.
    """
    import coremltools as ct
    spec = ct.utils.load_spec(str(source))
    for desc in spec.description.functions:
        func = spec.mlProgram.functions[desc.name]
        metadata = {}
        for state in desc.state:
            feature = desc.input.add(name=state.name)
            feature.type.multiArrayType.CopyFrom(state.type.stateType.arrayType)
            metadata[state.name] = feature
        del desc.state[:]
        for arg in func.inputs:
            if arg.name in metadata:
                arg.type.CopyFrom(arg.type.stateType.wrappedType)
        for block in func.block_specializations.values():
            written = {}
            for op in block.operations:
                if op.type not in ("read_state", "write_state"):
                    continue
                state = op.inputs["input"].arguments[0].name
                if op.type == "read_state":
                    value = written.get(state, state)
                else:
                    value = op.inputs["data"].arguments[0].name
                    # Export functions write each state once at the end.
                    if state in written:
                        raise ValueError("Unexpected repeated state write")
                    result = op.outputs.add(name="next_" + state)
                    result.type.CopyFrom(next(a.type for a in func.inputs if a.name == state))
                    output = desc.output.add()
                    output.CopyFrom(metadata[state])
                    output.name = result.name
                    block.outputs.append(result.name)
                    written[state] = result.name
                op.type = "identity"
                op.inputs.clear()
                op.inputs["x"].arguments.add(name=value)
    weights = ct.models.MLModel(str(source), skip_model_load=True).weights_dir
    ct.utils.save_spec(spec, str(destination), weights_dir=weights)


class CoreMLV2dRuntime:
    """One recording at a time. A partial quantum closes Pass 1 until reset.

    In v2 each write reserves all 16 tail slots, including padding on the last
    arrival. At most max_source_positions - 20 earlier neural frames survive
    that write. Absolute encoder positions continue when the FIFO is full.
    """

    input_dtype = np.float16

    def __init__(self, bundle_dir, compute_units="ALL", *, cpu_state_io=False):
        import coremltools as ct
        self.directory = Path(bundle_dir)
        self.manifest = m = json.loads((self.directory/"bundle_manifest.json").read_text())
        if m["split"] != "val" or m["schema_version"] not in (1, 2):
            raise ValueError("Expected a schema-v1 or v2 validation bundle")
        self.fifo = m["schema_version"] == 2
        units = ct.ComputeUnit[compute_units] if isinstance(compute_units, str) else compute_units
        if cpu_state_io and units != ct.ComputeUnit.CPU_ONLY:
            raise ValueError("Explicit state verification requires CPU_ONLY")
        self.stateful = m["arch_variant"] != "baseline_rank3" and not cpu_state_io
        self.state_backend = "MLState" if self.stateful else "explicit"
        self.functions = {}
        # Reuse the same compiled package for each function, and keep it alive
        # for as long as Core ML may memory-map its weights.
        self._compiled = tempfile.TemporaryDirectory()
        for package in (ENCODER, DECODER):
            compiled = str(Path(self._compiled.name) / (Path(package).stem + ".mlmodelc"))
            source = self.directory/package
            if cpu_state_io and m["arch_variant"] != "baseline_rank3":
                source = Path(self._compiled.name)/package
                _explicit_state_package(self.directory/package, source)
            ct.utils.compile_model(str(source), destination_path=compiled)
            for name, meta in m["functions"].items():
                if meta["package"] == package:
                    self.functions[name] = ct.models.CompiledMLModel(
                        compiled, compute_units=units, function_name=meta["function_name"])
        self.bc = m["arch_variant"] == "ane_bc1s"
        with np.load(self.directory/"sink_states.npz") as archive:
            self.sinks = {k: archive[k] for k in archive if k.endswith("_cache")}
            if self.fifo:
                self.enc_positions = archive["enc_embed_positions"]
                self.dec_positions = archive["dec_embed_positions"]
                self.mode_embedding = archive["mode_embedding"]
        self.days = m["day_affines"]["day_ids"]
        c = m["in_channels"]
        self.affines = np.fromfile(self.directory/"day_affines.bin", dtype="<f2").reshape(len(self.days), c*129)
        self.reset(-1)

    def _new_state(self, name):
        if self.stateful:
            return self.functions[name].make_state()
        schema = self.manifest["functions"][name]
        inputs = schema["states"] or schema["inputs"]
        return {k: np.zeros(v["shape"], self.input_dtype) for k, v in inputs.items()
                if k.endswith(("cache", "halo", "halos"))}

    def _set_prefix(self, state, name, prefix):
        if self.stateful:
            value = state.read_state(name)
            value[:, :, :prefix.shape[2], :] = prefix
            state.write_state(name, value)
        else:
            state[name][:, :, :prefix.shape[2], :] = prefix

    def reset(self, day_id=-1, *, day_blocks=None, day_bias=None):
        c = self.manifest["in_channels"]
        if (day_blocks is None) != (day_bias is None):
            raise ValueError("Supply both day affine overrides")
        if day_blocks is None:
            if day_id in self.days:
                row = self.affines[self.days.index(day_id)]
                day_blocks, day_bias = row[:-c], row[-c:]
            else:
                day_blocks = np.tile(np.eye(128, dtype=np.float16), (c//128, 1, 1))
                day_bias = np.zeros(c, np.float16)
        self.day = dict(day_blocks=np.asarray(day_blocks, self.input_dtype).reshape(c//128, 128, 128),
                        day_bias=np.asarray(day_bias, self.input_dtype).reshape(1, c, 1, 1))
        self.encoder_state = self._new_state("causal_step")
        self.live_decoder_state = self._new_state("prefill")
        for name, prefix in self.sinks.items():
            state = self.encoder_state if name.startswith("enc_") else self.live_decoder_state
            self._set_prefix(state, name, prefix)
        self.decoder_state = self.live_decoder_state
        self.offset = self.cross_len = self.live_cross_len = self.manifest["prefix_sink_bins"]
        self.live_neural_slots = slice(0, 0)
        self.partial = False
        self.next_position = None

    def _run(self, name, inputs, state=None):
        fn = self.functions[name]
        if state is None or self.stateful:
            return fn.predict(inputs, state=state)
        values = fn.predict({**inputs, **state})
        for key in state:
            if "next_" + key in values:
                state[key] = values.pop("next_" + key)
        return values

    def _spikes(self, spikes, width):
        raw = np.asarray(spikes)
        if raw.ndim != 2 or raw.shape[1] != self.manifest["in_channels"] or not 0 < len(raw) <= width:
            raise ValueError(f"Expected 1..{width} frames in native channel order")
        padded = np.zeros((1, width, raw.shape[1]), self.input_dtype)
        padded[0, :len(raw)] = raw
        valid = (np.arange(width) < len(raw)).astype(np.float16).reshape(1, 1, 1, width)
        valid[..., :len(raw)] = ~np.all(raw == -100, axis=1)
        return (np.ascontiguousarray(padded.transpose(0, 2, 1)[:, :, None]) if self.bc else padded), valid

    def _position_input(self, rows):
        return np.ascontiguousarray(rows.T[None, :, None] if self.bc else rows[None], dtype=self.input_dtype)

    def _chunk_positions(self):
        rows = self.enc_positions[self.offset:self.offset + 16]
        if len(rows) < 16:
            # Continue the reference encoder's analytic Whisper sinusoids at
            # absolute time after its saved table, with bounded per-chunk work.
            half = self.enc_positions.shape[1] // 2
            inv = np.exp(np.arange(half, dtype=np.float32) * (-math.log(10000.) / max(1, half - 1)))
            times = np.arange(self.offset + len(rows), self.offset + 16, dtype=np.float32)
            angles = times[:, None] * inv
            rows = np.concatenate((rows, np.concatenate((np.sin(angles), np.cos(angles)), axis=1)))
        return self._position_input(rows + self.mode_embedding[0])

    def causal_step(self, chunk, ingest=True):
        if self.partial or (not self.fifo and self.offset + len(chunk) > self.manifest["max_source_positions"]):
            raise ValueError("Streaming chunk exceeds capacity or follows a final partial chunk")
        if ingest and self.live_cross_len != self.offset:
            raise ValueError("Decoder cross-cache has a gap; reset before coupled replay")
        data, valid = self._spikes(chunk, 16)
        length = self.manifest["max_source_positions"]
        k = np.arange(length)
        if self.fifo:
            sink = self.manifest["prefix_sink_bins"]
            first_new = length - 16
            first_past = max(sink, first_new - (self.offset - sink))
            neural_slots = slice(first_past, first_new + len(chunk))
            allowed = (k < sink) | ((k >= first_past) & (k < neural_slots.stop) &
                                    (k <= first_new + np.arange(16)[:, None]))
            position = dict(chunk_pos_embed=self._chunk_positions())
            ingest_position = {}
        else:
            allowed = (k <= (self.offset + np.arange(16))[:, None]) & (k < self.offset + len(chunk))
            position = ingest_position = dict(write_offset=np.array([self.offset], np.int32))
        result = self._run("causal_step", dict(chunk_spikes=data, valid_mask=valid, **position,
            **self.day, attn_mask=np.where(allowed, 0., -10000.).astype(np.float16)[None, None]), self.encoder_state)
        if ingest:
            self._run("ingest_cross_chunk", dict(chunk_cross_k=result["chunk_cross_k"],
                chunk_cross_v=result["chunk_cross_v"], **ingest_position), self.live_decoder_state)
            self.live_cross_len = self.offset + len(chunk)
            if self.fifo:
                self.live_neural_slots = neural_slots
        self.decoder_state, self.cross_len = self.live_decoder_state, self.live_cross_len
        self.offset += len(chunk)
        self.partial = len(chunk) != 16
        self.next_position = None
        return dict(chunk_cross_k=result["chunk_cross_k"][:, :, :len(chunk)],
                    chunk_cross_v=result["chunk_cross_v"][:, :, :len(chunk)],
                    ctc_blank_prob=result["ctc_blank_prob"][:, :len(chunk)],
                    encoder_hidden=result["encoder_hidden"][:, :len(chunk)])

    def pass2_bidir(self, spikes):
        if "pass2_bidir" not in self.manifest["functions"]:
            raise ValueError("Bidirectional revision requires a dual-mask checkpoint")
        width = self.manifest["pass2_max_bins"]
        data, valid = self._spikes(spikes, width)
        length = len(spikes) + self.manifest["prefix_sink_bins"]
        mask = np.where(np.arange(width+4) < length, 0., -10000.).astype(np.float16)[None, None, None]
        result = self._run("pass2_bidir", dict(spikes=data, valid_mask=valid, **self.day, attn_mask=mask))
        state = self._new_state("prefill")
        for axis in ("k", "v"):
            key = "pass2_cross_" + axis
            result[key] = result[key][:, :, :length]
            self._set_prefix(state, f"cross_{axis}_cache", result[key])
        result["encoder_hidden"] = result["encoder_hidden"][:, :length]
        self.decoder_state, self.cross_len, self.next_position = state, length, None
        return result

    def _cross_mask(self):
        slots = np.arange(self.manifest["max_source_positions"])
        if self.fifo and self.decoder_state is self.live_decoder_state:
            valid = slots < self.manifest["prefix_sink_bins"]
            valid[self.live_neural_slots] = True
        else:
            valid = slots < self.cross_len
        return np.where(valid, 0., -10000.).astype(np.float16)[None, None, None]

    def _ids(self, tokens):
        tokens = np.asarray(tokens)
        if (tokens.ndim != 1 or not np.issubdtype(tokens.dtype, np.integer) or
                np.any(tokens < 0) or np.any(tokens >= self.manifest["vocab_size"])):
            raise ValueError("Expected a vector of valid token IDs")
        return tokens.astype(np.int32)

    def prefill(self, token_ids):
        ids = self._ids(token_ids)
        width = self.manifest["prefill_len"]
        if not 0 < len(ids) <= self.manifest["cache_size"]:
            raise ValueError("Prompt exceeds decoder context or is empty")
        n = min(width, len(ids))
        prompt = np.zeros(width, np.int32)
        if self.fifo:
            prompt[-n:] = ids[:n]
            rows = np.zeros_like(self.dec_positions[:width])
            rows[-n:] = self.dec_positions[:n]
            capacity = self.manifest["cache_size"]
            slots = np.arange(capacity)
            allowed = (slots >= capacity - n) & (slots <= (capacity - width + np.arange(width))[:, None])
            inputs = dict(prefill_pos_embed=self._position_input(rows),
                          self_mask=np.where(allowed, 0., -10000.).astype(np.float16)[None, None])
        else:
            prompt[:n] = ids[:n]
            inputs = dict(prompt_len=np.array([n], np.int32))
        result = self._run("prefill", dict(tokens=prompt, **inputs, cross_mask=self._cross_mask()), self.decoder_state)
        logits = result["logits"][0]
        self.next_position = n
        for i in range(n, len(ids)):
            logits = self.decode_step_b3(np.repeat(ids[i], 3), [0, 0, 0], i)[0]
        return logits

    def _decode(self, name, tokens, position, parents=None):
        if position != self.next_position or not 0 <= position < self.manifest["cache_size"]:
            raise ValueError("Decoder position must follow its prefill and fit the cache")
        inputs = dict(tokens=self._ids(tokens), cross_mask=self._cross_mask())
        if self.fifo:
            inputs["pos_embed"] = self._position_input(self.dec_positions[position:position+1])
            mask = np.full((1, 1, 1, self.manifest["cache_size"]), -10000., np.float16)
            mask[..., -(position+1):] = 0.
            inputs["self_mask"] = mask
        else:
            inputs["position"] = np.array([position], np.int32)
        if parents is not None:
            parents = np.asarray(parents)
            if (parents.shape != (3,) or inputs["tokens"].shape != (3,) or
                    not np.issubdtype(parents.dtype, np.integer) or np.any((parents < 0) | (parents >= 3))):
                raise ValueError("Expected three tokens and three valid parent slots")
            if self.fifo:
                inputs["parent_matrix"] = np.eye(3, dtype=np.float16)[parents]
            else:
                inputs["parent_indices"] = parents.astype(np.int32)
        logits = self._run(name, inputs, self.decoder_state)["logits"]
        self.next_position = position + 1
        return logits

    def decode_step_b1(self, token, position):
        return self._decode("decode_step_b1", [token], position)[0]

    def decode_step_b3(self, tokens, parent_indices, position):
        return self._decode("decode_step_b3", tokens, position, parent_indices)

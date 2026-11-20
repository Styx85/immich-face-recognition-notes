"""Kleiner ONNX-Ausführer auf PyTorch (ROCm/HIP) für Immichs CLIP- und Gesichtsgraphen (Opset 19/23).

onnx2torch kennt die Opset-23-Fassungen (Attention, Gelu, Cast, Pad …) nicht. Dieser Ausführer arbeitet die Knoten
eines ONNX-Graphen der Reihe nach mit torch-Operationen ab – nur die Operatoren, die Immichs Modelle
(XLM-Roberta-Large-Vit-B-16Plus textual + visual, antelopev2 Erkennung SCRFD + Merkmale ResNet100) benutzen. Gleiche Gewichte, gleicher Graph wie onnxruntime auf
der CPU, daher gleiche Vektoren (bis auf Rundung).
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import onnx
import torch
import torch.nn.functional as F
from onnx import numpy_helper

_DTYPES = {
    1: torch.float32, 2: torch.uint8, 3: torch.int8, 5: torch.int16, 6: torch.int32, 7: torch.int64,
    9: torch.bool, 10: torch.float16, 11: torch.float64, 16: torch.bfloat16,
}


def _attrs(node: onnx.NodeProto) -> dict[str, Any]:
    out = {}
    for a in node.attribute:
        v = onnx.helper.get_attribute_value(a)
        out[a.name] = v.decode() if isinstance(v, bytes) else v
    return out


def _ints(t: torch.Tensor | None) -> list[int] | None:
    return None if t is None else [int(x) for x in t.reshape(-1).tolist()]


class GraphRunner:
    """Führt einen ONNX-Graphen mit torch aus. float_dtype: Rechengenauigkeit für Gleitkomma-Gewichte."""

    def __init__(self, path: str, device: str = "cuda", float_dtype: torch.dtype = torch.float32):
        model = onnx.load(path, load_external_data=True)
        self.graph = model.graph
        self.device = torch.device(device)
        self.float_dtype = float_dtype
        self.consts: dict[str, torch.Tensor] = {}
        # Resize-roi/scales bleiben fp32 (sonst rundet fp16 nicht-binäre Faktoren und ändert die Zielgröße)
        fest = {n.input[j] for n in self.graph.node if n.op_type == "Resize" for j in (1, 2) if j < len(n.input)}
        for init in self.graph.initializer:
            arr = numpy_helper.to_array(init)
            t = torch.from_numpy(np.ascontiguousarray(arr))
            if t.is_floating_point() and init.name not in fest:
                t = t.to(float_dtype)
            self.consts[init.name] = t.to(self.device)
        self.nodes = [(n, _attrs(n)) for n in self.graph.node]
        self.input_names = [i.name for i in self.graph.input if i.name not in self.consts]
        self.output_names = [o.name for o in self.graph.output]
        unbekannt = sorted({n.op_type for n, _ in self.nodes} - set(_OPS))
        if unbekannt:
            raise NotImplementedError(f"Operatoren nicht implementiert: {unbekannt}")

    @torch.inference_mode()
    def run(self, feeds: dict[str, np.ndarray]) -> list[np.ndarray]:
        env: dict[str, torch.Tensor | None] = dict(self.consts)
        env[""] = None
        for name, arr in feeds.items():
            env[name] = torch.from_numpy(np.ascontiguousarray(arr)).to(self.device)
        for node, attrs in self.nodes:
            ins = [env[i] if i else None for i in node.input]
            outs = _OPS[node.op_type](self, ins, attrs)
            if not isinstance(outs, (list, tuple)):
                outs = [outs]
            for name, val in zip(node.output, outs):
                env[name] = val
        return [env[n].float().cpu().numpy() if env[n].is_floating_point() else env[n].cpu().numpy()
                for n in self.output_names]


# --- Operatoren ------------------------------------------------------------------------------------------------
def _cast(r: GraphRunner, i, a):
    dt = _DTYPES[a["to"]]
    if dt == torch.float32:   # Rechengenauigkeit des Graphen (fp32 oder fp16), auch für uint8 → float
        dt = r.float_dtype
    return i[0].to(dt)


def _binary(fn):
    def op(r, i, a):
        x, y = i[0], i[1]
        if x.is_floating_point() and y.is_floating_point() and x.dtype != y.dtype:
            y = y.to(x.dtype)
        return fn(x, y)
    return op


def _reduce(fn):
    def op(r, i, a):
        axes = _ints(i[1]) if len(i) > 1 else a.get("axes")
        keep = bool(a.get("keepdims", 1))
        if not axes:
            if a.get("noop_with_empty_axes", 0):
                return i[0]
            axes = list(range(i[0].dim()))
        return fn(i[0], axes, keep)
    return op


def _attention(r: GraphRunner, i, a):
    q, k, v = i[0], i[1], i[2]
    mask = i[3] if len(i) > 3 else None
    if len(i) > 4 and any(x is not None for x in i[4:]):
        raise NotImplementedError("Attention mit past_key/past_value")
    if a.get("softcap", 0.0) or a.get("qk_matmul_output_mode", 0):
        raise NotImplementedError("Attention softcap/qk_matmul_output_mode")
    drei_d = q.dim() == 3
    if drei_d:
        b, sq, _ = q.shape
        hq, hk = a["q_num_heads"], a["kv_num_heads"]
        q = q.reshape(b, sq, hq, -1).transpose(1, 2)
        k = k.reshape(b, k.shape[1], hk, -1).transpose(1, 2)
        v = v.reshape(b, v.shape[1], hk, -1).transpose(1, 2)
    if k.shape[1] != q.shape[1]:  # GQA
        rep = q.shape[1] // k.shape[1]
        k, v = k.repeat_interleave(rep, 1), v.repeat_interleave(rep, 1)
    scale = a.get("scale", 1.0 / math.sqrt(q.shape[-1]))
    if mask is not None and mask.dtype != torch.bool:
        mask = mask.to(q.dtype)
    y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=bool(a.get("is_causal", 0)), scale=scale)
    if drei_d:
        y = y.transpose(1, 2).reshape(y.shape[0], y.shape[2], -1)
    return y


def _conv(r: GraphRunner, i, a):
    x, w = i[0], i[1]
    b = i[2] if len(i) > 2 else None
    pads = a.get("pads", [0] * (2 * (w.dim() - 2)))
    n = len(pads) // 2
    if pads[:n] != pads[n:]:
        raise NotImplementedError("Conv mit asymmetrischem Padding")
    strides = a.get("strides", [1] * n)
    kh, kw = w.shape[-2], w.shape[-1]
    if (x.dim() == 4 and a.get("group", 1) == 1 and not any(pads) and list(strides) == [kh, kw]
            and all(d == 1 for d in a.get("dilations", [1, 1])) and x.shape[2] % kh == 0 and x.shape[3] % kw == 0):
        # Kachel-Faltung (Kern = Schrittweite, kein Rand, z. B. ViT-Patch-Einbettung): exakt Kacheln + Matmul über
        # rocBLAS. MIOpen wählt auf gfx90c je nach Batchgröße sonst Kernel ohne gfx90c-Code („kernel image invalid“).
        nb, c, h, wd = x.shape
        hh, ww = h // kh, wd // kw
        kacheln = x.reshape(nb, c, hh, kh, ww, kw).permute(0, 2, 4, 1, 3, 5).reshape(nb, hh * ww, c * kh * kw)
        y = kacheln @ w.reshape(w.shape[0], -1).t()
        if b is not None:
            y = y + b
        return y.reshape(nb, hh, ww, w.shape[0]).permute(0, 3, 1, 2)
    return F.conv2d(x, w, b, stride=a.get("strides", 1), padding=pads[:n], dilation=a.get("dilations", 1),
                    groups=a.get("group", 1))


def _gather(r: GraphRunner, i, a):
    data, idx = i[0], i[1].long()
    axis = a.get("axis", 0) % data.dim()
    idx = torch.where(idx < 0, idx + data.shape[axis], idx)
    out = torch.index_select(data, axis, idx.reshape(-1))
    return out.reshape(data.shape[:axis] + idx.shape + data.shape[axis + 1:])


def _gemm(r: GraphRunner, i, a):
    x, w = i[0], i[1]
    if a.get("transA", 0):
        x = x.transpose(-1, -2)
    if a.get("transB", 0):
        w = w.transpose(-1, -2)
    y = a.get("alpha", 1.0) * (x @ w)
    if len(i) > 2 and i[2] is not None:
        y = y + a.get("beta", 1.0) * i[2]
    return y


def _layernorm(r: GraphRunner, i, a):
    x, w = i[0], i[1]
    b = i[2] if len(i) > 2 else None
    axis = a.get("axis", -1) % x.dim()
    return F.layer_norm(x, x.shape[axis:], w, b, a.get("epsilon", 1e-5))


def _pad(r: GraphRunner, i, a):
    x, pads = i[0], _ints(i[1])
    value = float(i[2].item()) if len(i) > 2 and i[2] is not None else 0.0
    axes = _ints(i[3]) if len(i) > 3 and i[3] is not None else list(range(x.dim()))
    if a.get("mode", "constant") != "constant":
        raise NotImplementedError("Pad nur mode=constant")
    n = len(axes)
    per_axis = {ax % x.dim(): (pads[j], pads[j + n]) for j, ax in enumerate(axes)}
    torch_pads: list[int] = []
    for ax in reversed(range(x.dim())):
        torch_pads += list(per_axis.get(ax, (0, 0)))
    return F.pad(x, torch_pads, value=value)


def _reshape(r: GraphRunner, i, a):
    x, shape = i[0], _ints(i[1])
    if not a.get("allowzero", 0):
        shape = [x.shape[j] if s == 0 else s for j, s in enumerate(shape)]
    return x.reshape(shape)


def _slice(r: GraphRunner, i, a):
    x = i[0]
    starts, ends = _ints(i[1]), _ints(i[2])
    axes = _ints(i[3]) if len(i) > 3 and i[3] is not None else list(range(len(starts)))
    steps = _ints(i[4]) if len(i) > 4 and i[4] is not None else [1] * len(starts)
    idx = [slice(None)] * x.dim()
    for s, e, ax, st in zip(starts, ends, axes, steps):
        if st < 0:
            raise NotImplementedError("Slice mit negativem Schritt")
        dim = x.shape[ax]
        s = max(0, min(dim, s + dim if s < 0 else s))
        e = max(0, min(dim, e + dim if e < 0 else e))
        idx[ax] = slice(s, e, st)
    return x[tuple(idx)]


def _split(r: GraphRunner, i, a):
    x = i[0]
    axis = a.get("axis", 0)
    sizes = _ints(i[1]) if len(i) > 1 and i[1] is not None else None
    if sizes is None:
        n = a["num_outputs"]
        size = math.ceil(x.shape[axis] / n)
        sizes = [size] * (n - 1) + [x.shape[axis] - size * (n - 1)]
    return list(torch.split(x, sizes, dim=axis))


def _squeeze(r: GraphRunner, i, a):
    axes = _ints(i[1]) if len(i) > 1 and i[1] is not None else None
    if axes is None:
        return i[0].squeeze()
    for ax in sorted((ax % i[0].dim() for ax in axes), reverse=True):
        i[0] = i[0].squeeze(ax)
    return i[0]


def _unsqueeze(r: GraphRunner, i, a):
    x, axes = i[0], _ints(i[1])
    out_rank = x.dim() + len(axes)
    for ax in sorted(ax % out_rank for ax in axes):
        x = x.unsqueeze(ax)
    return x


def _pool(fn):
    def op(r, i, a):
        k = a["kernel_shape"]
        pads = a.get("pads", [0] * (2 * len(k)))
        n = len(k)
        if pads[:n] != pads[n:] or a.get("auto_pad", "NOTSET") not in ("NOTSET", "VALID"):
            raise NotImplementedError("Pool mit asymmetrischem Padding/auto_pad")
        if any(d != 1 for d in a.get("dilations", [1] * n)):
            raise NotImplementedError("Pool mit Dilatation")
        return fn(i[0], k, a.get("strides", [1] * n), pads[:n], bool(a.get("ceil_mode", 0)), a)
    return op


def _avgpool(x, k, s, p, ceil, a):
    # ONNX count_include_pad=0 (Standard): Rand-/ceil-Fenster durch die gültigen Elemente teilen
    return F.avg_pool2d(x, k, s, p, ceil_mode=ceil, count_include_pad=bool(a.get("count_include_pad", 0)))


def _resize(r: GraphRunner, i, a):
    x = i[0]
    if (a.get("mode", "nearest") != "nearest" or a.get("coordinate_transformation_mode", "half_pixel") != "asymmetric"
            or a.get("nearest_mode", "round_prefer_floor") != "floor" or "axes" in a
            or a.get("keep_aspect_ratio_policy", "stretch") != "stretch"):
        raise NotImplementedError(f"Resize nur nearest/asymmetric/floor, nicht {a}")
    sizes = _ints(i[3]) if len(i) > 3 and i[3] is not None and i[3].numel() else None
    if sizes is not None:
        return F.interpolate(x, size=sizes[2:], mode="nearest")   # torch-"nearest" = asymmetric + floor
    scales = [float(v) for v in i[2].reshape(-1).tolist()]
    if scales[:2] != [1.0, 1.0]:
        raise NotImplementedError("Resize über Batch/Kanal")
    return F.interpolate(x, scale_factor=scales[2:], mode="nearest")


def _batchnorm(r: GraphRunner, i, a):
    x, w, b, mean, var = i[:5]
    return F.batch_norm(x, mean, var, w, b, False, 0.0, a.get("epsilon", 1e-5))


def _prelu(r: GraphRunner, i, a):
    x, slope = i[0], i[1].to(i[0].dtype)
    return torch.where(x >= 0, x, x * slope)


def _clip(r: GraphRunner, i, a):
    lo = i[1] if len(i) > 1 else None
    hi = i[2] if len(i) > 2 else None
    return torch.clamp(i[0], min=None if lo is None else lo.item(), max=None if hi is None else hi.item())


_OPS = {
    "Add": _binary(torch.add), "Sub": _binary(torch.sub), "Mul": _binary(torch.mul), "Div": _binary(torch.div),
    "MatMul": _binary(torch.matmul),
    "AveragePool": _pool(_avgpool), "BatchNormalization": _batchnorm,
    "MaxPool": _pool(lambda x, k, s, p, ceil, a: F.max_pool2d(x, k, s, p, ceil_mode=ceil)),
    "PRelu": _prelu, "Relu": lambda r, i, a: F.relu(i[0]), "Resize": _resize,
    "Sigmoid": lambda r, i, a: torch.sigmoid(i[0]),
    "Attention": _attention, "Cast": _cast, "Clip": _clip, "Conv": _conv, "Gather": _gather, "Gemm": _gemm,
    "Gelu": lambda r, i, a: F.gelu(i[0], approximate="tanh" if a.get("approximate", "none") == "tanh" else "none"),
    "LayerNormalization": _layernorm, "Pad": _pad,
    "ReduceL2": _reduce(lambda x, ax, k: torch.linalg.vector_norm(x, 2, dim=ax, keepdim=k)),
    "ReduceSum": _reduce(lambda x, ax, k: torch.sum(x, dim=ax, keepdim=k)),
    "Reshape": _reshape, "Slice": _slice, "Split": _split, "Squeeze": _squeeze,
    "Transpose": lambda r, i, a: i[0].permute(a["perm"]) if "perm" in a else i[0].permute(*reversed(range(i[0].dim()))),
    "Unsqueeze": _unsqueeze,
}

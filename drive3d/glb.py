"""Tiny glTF 2.0 binary (.glb) writer: triangle meshes with vertex colours, no textures.

Each "part" becomes one primitive with its own material, so Unity (glTFast) can draw a whole tile in a
handful of draw calls. Positions are given in metres: x east, y up, z north (Unity's axes). glTF is right-handed and
glTFast mirrors the x axis on import (x -> -x, winding reversed), so we store x = -east with reversed
winding here; Unity then gets x = east, z = north with faces pointing the right way.
"""
from __future__ import annotations
import json, struct
import numpy as np


class Part:
    """Accumulates triangles for one material."""

    def __init__(self, name: str, *, unlit: bool = False, double_sided: bool = False, roughness: float = 0.95):
        self.name, self.unlit, self.double_sided, self.roughness = name, unlit, double_sided, roughness
        self.pos: list[np.ndarray] = []
        self.nrm: list[np.ndarray] = []
        self.col: list[np.ndarray] = []
        self.idx: list[np.ndarray] = []
        self.count = 0
        self.uv = [[], []]

    def add(self, pos, idx, color, normals=None, *, uv0=None, uv1=None):
        """pos (N,3) float, idx (M,3) int (counter-clockwise seen from outside), color (3,) or (N,3) 0..1."""
        pos = np.asarray(pos, dtype=np.float32)
        idx = np.asarray(idx, dtype=np.int64).reshape(-1, 3)
        if len(pos) == 0 or len(idx) == 0:
            return
        col = np.asarray(color, dtype=np.float32)
        if col.ndim == 1:
            col = np.broadcast_to(col, (len(pos), 3))
        if normals is None:
            normals = vertex_normals(pos, idx)
        # Unity UVs are bottom-up. glTFast flips both V channels on import.
        for channel, data in zip(self.uv, (uv0, uv1)):
            if self.count and bool(channel) != (data is not None):
                raise ValueError("UV layout changed within a primitive")
            if data is not None:
                uv = np.array(data, dtype=np.float32, copy=True)
                if uv.shape != (len(pos), 2):
                    raise ValueError("expected one UV pair per vertex")
                uv[:, 1] = 1 - uv[:, 1]
                channel.append(uv)
        self.pos.append(pos)
        self.nrm.append(np.asarray(normals, dtype=np.float32))
        self.col.append(col.astype(np.float32))
        self.idx.append(idx + self.count)
        self.count += len(pos)

    def empty(self):
        return self.count == 0


def vertex_normals(pos, idx):
    p = np.asarray(pos, dtype=np.float64)
    tri = p[idx]
    fn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n = np.zeros_like(p)
    for k in range(3):
        np.add.at(n, idx[:, k], fn)
    ln = np.linalg.norm(n, axis=1, keepdims=True)
    ln[ln == 0] = 1
    return (n / ln).astype(np.float32)


def write_glb(path, parts: list[Part], extras: dict | None = None, quantize: bool = True):
    """One node holding one mesh (a map tile). Quantized (KHR_mesh_quantization) to keep tiles small:
    positions as 16-bit integers (2-6 cm steps), normals as 8-bit."""
    return write_glb_nodes(path, [("tile", (0.0, 0.0, 0.0), parts)], extras, quantize)


def write_glb_nodes(path, nodes, extras: dict | None = None, quantize: bool = False):
    """nodes: list of (name, (x, y, z) offset in Unity axes, parts). Used for vehicles with wheels."""
    bin_chunks: list[bytes] = []
    views, accessors, materials, meshes, gnodes = [], [], [], [], []
    offset = 0

    def add_view(data: bytes, target=None, stride=None):
        nonlocal offset
        pad = (-len(data)) % 4
        bin_chunks.append(data + b"\0" * pad)
        v = {"buffer": 0, "byteOffset": offset, "byteLength": len(data)}
        if target:
            v["target"] = target
        if stride:
            v["byteStride"] = stride
        views.append(v)
        offset += len(data) + pad
        return len(views) - 1

    any_unlit = False
    for name, t, parts in nodes:
        parts = [p for p in parts if not p.empty()]
        node = {"name": name}
        if any(t):
            node["translation"] = [-float(t[0]), float(t[1]), float(t[2])]
        if not parts:
            gnodes.append(node)
            continue
        prims = []
        q_center = q_step = None
        if quantize:
            allp = np.concatenate([np.concatenate(p.pos) for p in parts]).astype(np.float64)
            allp[:, 0] *= -1
            lo, hi = allp.min(0), allp.max(0)
            q_center = (lo + hi) / 2
            span = float((hi - lo).max()) / 2
            q_step = 1 / 64
            while span / q_step > 32000:
                q_step *= 2
            node["translation"] = [float(v) for v in (q_center + np.array(node.get("translation", [0, 0, 0])))]
            node["scale"] = [q_step] * 3
        for p in parts:
            pos = np.concatenate(p.pos)
            nrm = np.concatenate(p.nrm)
            col = np.concatenate(p.col)
            idx = np.concatenate(p.idx)
            # Mirror x for glTF (glTFast mirrors it back) and reverse winding so faces stay outward.
            pos = pos.copy(); pos[:, 0] *= -1
            nrm = nrm.copy(); nrm[:, 0] *= -1
            idx = idx[:, ::-1]
            big = len(pos) > 65535
            it = np.uint32 if big else np.uint16
            a_pos = len(accessors)
            if quantize:
                qp = np.round((pos - q_center) / q_step).astype(np.int16)
                buf = np.zeros((len(qp), 4), np.int16); buf[:, :3] = qp
                accessors.append({"bufferView": add_view(buf.tobytes(), 34962, 8), "componentType": 5122,
                                  "count": len(qp), "type": "VEC3",
                                  "min": qp.min(0).tolist(), "max": qp.max(0).tolist()})
                qn = np.clip(np.round(nrm * 127), -127, 127).astype(np.int8)
                nb = np.zeros((len(qn), 4), np.int8); nb[:, :3] = qn
                accessors.append({"bufferView": add_view(nb.tobytes(), 34962, 4), "componentType": 5120,
                                  "normalized": True, "count": len(qn), "type": "VEC3"})
            else:
                accessors.append({"bufferView": add_view(pos.astype(np.float32).tobytes(), 34962),
                                  "componentType": 5126, "count": len(pos), "type": "VEC3",
                                  "min": pos.min(0).tolist(), "max": pos.max(0).tolist()})
                accessors.append({"bufferView": add_view(nrm.astype(np.float32).tobytes(), 34962),
                                  "componentType": 5126, "count": len(nrm), "type": "VEC3"})
            # Colours as normalised unsigned bytes keep tiles small.
            c8 = np.clip(np.round(col * 255), 0, 255).astype(np.uint8)
            c8 = np.concatenate([c8, np.full((len(c8), 1), 255, np.uint8)], axis=1)
            accessors.append({"bufferView": add_view(c8.tobytes(), 34962), "componentType": 5121, "normalized": True,
                              "count": len(c8), "type": "VEC4"})
            accessors.append({"bufferView": add_view(idx.astype(it).ravel().tobytes(), 34963),
                              "componentType": 5125 if big else 5123, "count": int(idx.size), "type": "SCALAR"})
            m = {"name": p.name, "pbrMetallicRoughness": {"baseColorFactor": [1, 1, 1, 1], "metallicFactor": 0.0,
                                                        "roughnessFactor": p.roughness},
                 "doubleSided": p.double_sided}
            if p.unlit:
                m["extensions"] = {"KHR_materials_unlit": {}}
                any_unlit = True
            materials.append(m)
            prims.append({"attributes": {"POSITION": a_pos, "NORMAL": a_pos + 1, "COLOR_0": a_pos + 2},
                          "indices": a_pos + 3, "material": len(materials) - 1})
            for k, channel in enumerate(p.uv):
                if channel:
                    prims[-1]["attributes"][f"TEXCOORD_{k}"] = len(accessors)
                    accessors.append({"bufferView": add_view(np.concatenate(channel).tobytes(), 34962),
                                      "componentType": 5126, "type": "VEC2", "count": len(pos)})
        meshes.append({"name": name, "primitives": prims})
        node["mesh"] = len(meshes) - 1
        gnodes.append(node)

    gltf = {"asset": {"version": "2.0", "generator": "posterity-drive3d"},
            "scene": 0, "scenes": [{"nodes": list(range(len(gnodes)))}],
            "nodes": gnodes or [{"name": "empty"}], "materials": materials}
    if not gnodes:
        gltf["scenes"][0]["nodes"] = [0]
    if offset:
        gltf["buffers"] = [{"byteLength": offset}]
        gltf["bufferViews"] = views
        gltf["accessors"] = accessors
    if meshes:
        gltf["meshes"] = meshes
    if extras:
        gltf["scenes"][0]["extras"] = extras
    used = (["KHR_materials_unlit"] if any_unlit else []) + (["KHR_mesh_quantization"] if quantize and meshes else [])
    if used:
        gltf["extensionsUsed"] = used
    if quantize and meshes:
        gltf["extensionsRequired"] = ["KHR_mesh_quantization"]
    js = json.dumps(gltf, separators=(",", ":")).encode()
    js += b" " * ((-len(js)) % 4)
    binary = b"".join(bin_chunks)
    total = 12 + 8 + len(js) + (8 + len(binary) if binary else 0)
    with open(path, "wb") as f:
        f.write(struct.pack("<III", 0x46546C67, 2, total))
        f.write(struct.pack("<II", len(js), 0x4E4F534A)); f.write(js)
        if binary:
            f.write(struct.pack("<II", len(binary), 0x004E4942)); f.write(binary)
    return total

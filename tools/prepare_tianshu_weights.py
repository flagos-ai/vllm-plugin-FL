#!/usr/bin/env python3
"""Rebuild the adopted W4 weight buffers from the official BF16 checkpoint.

Only NumPy and Python's standard library are used. No activations, benchmark
examples, previous experiment outputs, torch, or GPU initialization are needed.
The arithmetic and packed word order match the adopted implementation exactly.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import struct
import tempfile
import numpy as np

SOURCE_ROOT = Path(__file__).resolve().parents[1]
SPEC = SOURCE_ROOT / 'vllm_fl/tianshu/quantization/buffers.json'

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8*1024*1024), b''): h.update(block)
    return h.hexdigest()

def array_sha(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()

def bf16(x):
    bits = np.asarray(x, np.float32).view(np.uint32)
    return ((bits + np.uint32(32767) + ((bits >> 16) & 1)) >> 16).astype(np.uint16)

def f32(bits):
    return (np.asarray(bits, np.uint16).astype(np.uint32) << 16).view(np.float32)

def pack(q):
    words = q.reshape(q.shape[0], -1, 8).astype(np.uint32)
    return np.sum(words << (4*np.arange(8, dtype=np.uint32)), axis=-1,
                  dtype=np.uint32).view(np.int32)

def quantize(words):
    n, k = words.shape
    grouped = f32(words).reshape(n, k//128, 128)
    scales = bf16(np.maximum(abs(grouped).max(2), np.float32(1e-8)) / np.float32(7))
    q = (np.clip(np.rint(grouped / f32(scales)[:, :, None]), -8, 7)
         .astype(np.int8) + 8).astype(np.uint8).reshape(n, k).T.copy()
    scales = scales.T.copy()
    return pack(q), scales, bf16(-8*f32(scales))

def tensor(path, name, shape):
    with path.open('rb') as f:
        length = struct.unpack('<Q', f.read(8))[0]
        entry = json.loads(f.read(length))[name]
    if entry['dtype'] != 'BF16' or entry['shape'] != list(shape):
        raise ValueError(f'unexpected checkpoint tensor: {name}')
    return np.memmap(path, mode='r', dtype='<u2', offset=8+length+entry['data_offsets'][0], shape=shape)

def destination(root, filename):
    return root / Path(filename).relative_to('/')

def ready(path, expected):
    if path.exists():
        if sha(path) != expected:
            raise ValueError(f'existing buffer differs; preserve it before retrying: {path}')
        return True
    return False

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, required=True, help='official MiniCPM5-2B directory or safetensors file')
    parser.add_argument('--output-root', type=Path, required=True, help='root under which fixed buffer paths are recreated; / for deployment')
    parser.add_argument('--only', choices=['all', 'down', 'lm'], default='all')
    args = parser.parse_args()
    if np.__version__ != '1.26.4':
        raise RuntimeError('Use competition NumPy 1.26.4 for byte-for-byte reproducibility')
    spec = json.loads(SPEC.read_text())
    model = args.model / spec['model_file'] if args.model.is_dir() else args.model
    if sha(model) != spec['model_sha256']:
        raise ValueError('official checkpoint SHA256 mismatch')
    root = args.output_root.resolve()
    if args.only in ('all','down'):
        for bank in spec['down']:
            target = destination(root, bank['file'])
            if ready(target, bank['file_sha256']): continue
            w = tensor(model, f"model.layers.{bank['layer']}.mlp.down_proj.weight", (2048,6144))
            if array_sha(w) != bank['original_sha256']: raise ValueError('Down BF16 tensor mismatch')
            packed, scales, zeros = quantize(w)
            zeros = np.asfortranarray(zeros)  # preserve the adopted NPZ storage order
            for value, key in [(packed,'pack_sha256'),(scales,'scale_sha256'),(zeros,'zero_sha256')]:
                if array_sha(value) != bank[key]: raise ValueError(f'Down generation mismatch: {key}')
            target.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as f:
                temp = Path(f.name)
                np.savez(f, W=packed, S=scales, Z=zeros)
            if sha(temp) != bank['file_sha256']:
                temp.unlink(); raise ValueError('Down NPZ serialization mismatch')
            temp.replace(target)
            print(json.dumps({'role':'down','layer':bank['layer'],'file_sha256_exact':True}),flush=True)
    if args.only in ('all','lm'):
        buffers = spec['lm']['buffers']
        targets = {name:destination(root,item['file']) for name,item in buffers.items()}
        complete = [ready(targets[name],item['file_sha256']) for name,item in buffers.items()]
        if not all(complete):
            w = tensor(model, 'lm_head.weight', (130560,2048))
            if array_sha(w) != spec['lm']['original_sha256']: raise ValueError('LM BF16 tensor mismatch')
            # Chunk only the vocabulary dimension. Each quantization group and
            # each 8-value packed word stays intact, so rounding is unchanged.
            directory = targets['w'].parent; directory.mkdir(parents=True,exist_ok=True)
            with tempfile.TemporaryDirectory(dir=directory) as tmp:
                tmp = Path(tmp)
                arrays = {name:np.lib.format.open_memmap(tmp/Path(item['file']).name,mode='w+',dtype=item['dtype'],shape=tuple(item['shape'])) for name,item in buffers.items()}
                for start in range(0,130560,1024):
                    end = min(start+1024,130560)
                    packed, scales, zeros = quantize(w[start:end])
                    arrays['w'][:,start//8:end//8] = packed
                    arrays['s'][:,start:end] = scales
                    arrays['z'][:,start:end] = zeros
                for a in arrays.values(): a.flush()
                arrays.clear()
                for name,item in buffers.items():
                    path = tmp/Path(item['file']).name
                    if sha(path) != item['file_sha256']: raise ValueError(f'LM NPY serialization mismatch: {name}')
                    if not complete[list(buffers).index(name)]: path.replace(targets[name])
                print(json.dumps({'role':'lm','all_three_file_sha256_exact':True}),flush=True)
    print(json.dumps({'complete':True,'checkpoint_sha256_exact':True,'weights_source':'official safetensors only','GPU_used':False}),flush=True)

if __name__ == '__main__':
    main()

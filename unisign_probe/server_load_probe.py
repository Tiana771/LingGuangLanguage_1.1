from __future__ import annotations

import argparse
import gc
import importlib
import importlib.machinery
import json
import os
import pickle
import resource
import sys
import time
import types
import zipfile
from pathlib import Path
from types import SimpleNamespace


ROOT = Path('/tmp/unisign_probe')
CODE_ZIP = ROOT / 'Uni-Sign-main.zip'
CODE_ROOT = ROOT / 'Uni-Sign-main'
MT5_DIR = ROOT / 'mt5'
CHECKPOINT = ROOT / 'csl_daily_pose_only_slt.pth'
POSE_SAMPLE = ROOT / 'sample_pose.pkl'


def prepare_source() -> None:
    if not (CODE_ROOT / 'models.py').is_file():
        with zipfile.ZipFile(CODE_ZIP) as archive:
            archive.extractall(ROOT)

    model_file = CODE_ROOT / 'models.py'
    source = model_file.read_text(encoding='utf-8')
    source = source.replace(
        'from transformers import MT5ForConditionalGeneration, T5Tokenizer',
        'from transformers import MT5Config, MT5ForConditionalGeneration, T5Tokenizer',
    )
    source = source.replace(
        'self.mt5_model = MT5ForConditionalGeneration.from_pretrained(mt5_path)',
        'self.mt5_model = MT5ForConditionalGeneration(MT5Config.from_pretrained(mt5_path))',
    )
    source = source.replace(
        'T5Tokenizer.from_pretrained(mt5_path, legacy=False)',
        'T5Tokenizer.from_pretrained(mt5_path, legacy=True)',
    )
    gcn_file = CODE_ROOT / 'stgcn_layers' / 'stgcn_block.py'
    gcn_source = gcn_file.read_text(encoding='utf-8')
    gcn_source = gcn_source.replace(
        "torch.einsum('nkctv,kvw->nctw', (x, self.A))",
        "torch.einsum('nkctv,kvw->nctw', (x, self.A.to(x.dtype)))",
    )
    model_file.write_text(source, encoding='utf-8')
    gcn_file.write_text(gcn_source, encoding='utf-8')


def import_project():
    sys.path.insert(0, str(CODE_ROOT))
    sys.path.insert(0, str(CODE_ROOT / 'demo' / 'rtmlib-main'))
    os.chdir(CODE_ROOT)
    importlib.invalidate_caches()

    config = importlib.import_module('config')
    config.mt5_path = str(MT5_DIR)
    models = importlib.import_module('models')
    return models


def print_memory(label: str) -> None:
    peak_rss_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    available_kb = 0
    with open('/proc/meminfo', encoding='ascii') as memory_file:
        for line in memory_file:
            if line.startswith('MemAvailable:'):
                available_kb = int(line.split()[1])
                break
    print(json.dumps({
        'stage': label,
        'process_peak_rss_mb': round(peak_rss_kb / 1024, 1),
        'system_available_mb': round(available_kb / 1024, 1),
    }), flush=True)


def load_model(torch):
    prepare_source()
    models = import_project()
    args = SimpleNamespace(
        hidden_dim=256,
        dataset='CSL_Daily',
        rgb_support=False,
        label_smoothing=0.0,
        max_length=256,
        task='SLT',
    )

    original_dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    model = models.Uni_Sign(args)
    torch.set_default_dtype(original_dtype)

    checkpoint = torch.load(
        str(CHECKPOINT),
        map_location='cpu',
        mmap=True,
        weights_only=False,
    )
    state_dict = checkpoint['model'] if isinstance(checkpoint, dict) and 'model' in checkpoint else checkpoint
    model.load_state_dict(state_dict, strict=True)
    del state_dict, checkpoint
    gc.collect()
    model.eval()
    print_memory('weights_loaded')
    print(json.dumps({
        'torch': torch.__version__,
        'device': 'CPU',
        'dtype': str(next(model.parameters()).dtype),
        'parameters': sum(parameter.numel() for parameter in model.parameters()),
    }), flush=True)
    return model


def run_pose_sample(model, torch) -> str:
    utils_stub = types.ModuleType('utils')
    sys.modules.setdefault('utils', utils_stub)
    decord_stub = types.ModuleType('decord')
    decord_stub.__spec__ = importlib.machinery.ModuleSpec('decord', loader=None)
    decord_stub.VideoReader = None
    decord_stub.cpu = None
    sys.modules.setdefault('decord', decord_stub)

    datasets = importlib.import_module('datasets')
    dataset = datasets.S2T_Dataset_online(SimpleNamespace(rgb_support=False, max_length=256))
    with POSE_SAMPLE.open('rb') as sample_file:
        dataset.pose_data = pickle.load(sample_file)
    src_input, tgt_input = dataset.collate_fn([dataset[0]])
    model_dtype = next(model.parameters()).dtype
    for key, value in src_input.items():
        if torch.is_tensor(value) and value.is_floating_point():
            src_input[key] = value.to(dtype=model_dtype)

    started = time.perf_counter()
    with torch.inference_mode():
        encoded = model(src_input, tgt_input)
        output = model.generate(encoded, max_new_tokens=100, num_beams=4)
    result = model.mt5_tokenizer.batch_decode(output, skip_special_tokens=True)[0].strip()
    print_memory('inference_complete')
    print(json.dumps({'translation': result, 'seconds': round(time.perf_counter() - started, 2)}, ensure_ascii=True), flush=True)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--infer-sample', action='store_true')
    options = parser.parse_args()

    import torch

    torch.set_num_threads(2)
    torch.set_num_interop_threads(2)
    model = load_model(torch)
    if options.infer_sample:
        run_pose_sample(model, torch)


if __name__ == '__main__':
    main()




#!/usr/bin/env python3
"""Convert a HuggingFace checkpoint (e.g. a training snapshot) to GGUF.

Runs on the host, not inside the training container: the host-built llama.cpp
binaries fail there with a GLIBC mismatch. Q8_0, F16, BF16 and F32 are written
directly by ``convert_hf_to_gguf.py``; other quant types additionally need a
built ``llama-quantize``.

The llama.cpp checkout must be recent enough to know the Gemma 4 architecture
(``Gemma4UnifiedForConditionalGeneration``). Default: ``$DEEPRED_ROOT/llama.cpp``.

    python3 scripts/export_gguf.py \\
        --model-dir /mnt/data/training_output/deepred/snapshots/075pct-step-2318 \\
        --outfile /mnt/data/evaluations/deepred/deepred-075-q8_0.gguf --quant Q8_0
"""

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

CONVERTER_OUTTYPES = {'f32', 'f16', 'bf16', 'q8_0', 'tq1_0', 'tq2_0', 'auto'}


def find_quantizer(llama_cpp):
    for candidate in (llama_cpp / 'build' / 'bin' / 'llama-quantize',
                      llama_cpp / 'build' / 'tools' / 'quantize' / 'llama-quantize'):
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return str(candidate)
    return shutil.which('llama-quantize')


def export_gguf(model_dir, outfile, llama_cpp, quant):
    convert = llama_cpp / 'convert_hf_to_gguf.py'
    if not convert.is_file():
        raise SystemExit(
            f'convert_hf_to_gguf.py not found in {llama_cpp}. Clone it with:\n'
            f'  git clone --depth 1 https://github.com/ggml-org/llama.cpp {llama_cpp}')
    outfile.parent.mkdir(parents=True, exist_ok=True)
    quant = quant.lower()
    temp = None
    if quant in CONVERTER_OUTTYPES:
        convert_out, outtype, quantize = outfile, quant, None
    else:
        quantizer = find_quantizer(llama_cpp)
        if not quantizer:
            raise SystemExit(f'{quant.upper()} needs llama-quantize; build it with: '
                             f'cmake -S {llama_cpp} -B {llama_cpp}/build && '
                             f'cmake --build {llama_cpp}/build --target llama-quantize')
        fd, temp = tempfile.mkstemp(suffix='.f16.gguf', dir=outfile.parent)
        os.close(fd)
        convert_out, outtype = Path(temp), 'f16'
        quantize = [quantizer, temp, str(outfile), quant.upper()]
    try:
        print(f'Converting {model_dir} -> {outfile} ({quant.upper()})', flush=True)
        subprocess.run([sys.executable, str(convert), str(model_dir),
                        '--outfile', str(convert_out), '--outtype', outtype],
                       check=True)
        if quantize:
            subprocess.run(quantize, check=True)
    finally:
        if temp and os.path.exists(temp):
            os.remove(temp)
    print(f'GGUF written: {outfile} ({outfile.stat().st_size / 2**30:.2f} GiB)')


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--model-dir', required=True, type=Path,
                        help='HuggingFace model directory')
    parser.add_argument('--outfile', required=True, type=Path,
                        help='target GGUF path')
    parser.add_argument('--quant', default='Q8_0', help='GGUF type (default Q8_0)')
    parser.add_argument('--llama-cpp-path', type=Path,
                        default=Path(os.environ.get('DEEPRED_ROOT', '/mnt/data')) / 'llama.cpp')
    args = parser.parse_args(argv)
    if not args.model_dir.is_dir():
        raise SystemExit(f'model dir not found: {args.model_dir}')
    export_gguf(args.model_dir, args.outfile, args.llama_cpp_path, args.quant)


if __name__ == '__main__':
    main()

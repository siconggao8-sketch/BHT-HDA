#!/usr/bin/env python
# coding:utf8
"""
BHT-HDA — Bidirectional Hypergraph Transformer for Herb-Disease Association prediction.

Usage:
    cd src
    python main.py                          # uses ../config/crossattentioncp.conf
    python main.py ../config/crossattentioncp.conf
    python main.py /path/to/your.conf
"""

import sys
import os

# Ensure the src/ directory is on the Python path so that
# `from base.herbRecommender import ...` and similar absolute
# imports resolve correctly regardless of the working directory.
_src_dir = os.path.dirname(os.path.abspath(__file__))
if _src_dir not in sys.path:
    sys.path.insert(0, _src_dir)

from HDR import HDR
from util.config import ModelConf

os.environ["CUDA_VISIBLE_DEVICES"] = ""

if __name__ == '__main__':
    import time

    # ----- config file resolution -----
    if len(sys.argv) > 1:
        conf_path = sys.argv[1]
    else:
        # default: look next to main.py or one level up in config/
        default_candidates = [
            os.path.join(_src_dir, '..', 'config', 'crossattentioncp.conf'),
            os.path.join(_src_dir, 'crossattentioncp.conf'),
        ]
        conf_path = None
        for cand in default_candidates:
            if os.path.exists(os.path.abspath(cand)):
                conf_path = os.path.abspath(cand)
                break
        if conf_path is None:
            print('ERROR: No config file found.  Either:')
            print('  1. Place crossattentioncp.conf in ../config/')
            print('  2. Or pass a path:  python main.py <config.conf>')
            sys.exit(1)

    s = time.time()

    try:
        conf = ModelConf(conf_path)
    except KeyError:
        print('ERROR: cannot parse config file:', conf_path)
        sys.exit(-1)

    recSys = HDR(conf)
    recSys.execute()

    e = time.time()
    print("Running time: %f s" % (e - s))

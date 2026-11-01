#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""IEEE counterpart: headerless nine-column LaTeX-ready GRU-versus-DeepKoopNet CSV.
Requires processing_gru_vs_deepkoopnet_publication_mean_std.py in the same directory.
"""
import argparse
from pathlib import Path
from processing_gru_vs_deepkoopnet_publication_mean_std import run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-dir', type=Path, default=Path('.'))
    parser.add_argument('--input-csv', default='gru_vs_deepkoopnet_publication_summary_mean_std.csv')
    parser.add_argument('--output-dir', type=Path, default=Path('reduced_gru_vs_deepkoopnet_tables_IEEE'))
    args = parser.parse_args()
    run(args.input_dir, args.input_csv, args.output_dir, ieee=True)


if __name__ == '__main__':
    main()

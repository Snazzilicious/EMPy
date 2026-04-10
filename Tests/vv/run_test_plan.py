
import os
from argparse import ArgumentParser

from vv_util import load_test_plan, run_permutations


p = ArgumentParser()
p.add_argument('input', help='name of test plan file')
p.add_argument('output', help='directory to which to write results files')
args = p.parse_args()

methods, meshes, frequencies = load_test_plan( args.input )

if not os.path.isdir(args.output):
	os.makedirs(args.output)

run_permutations( methods, meshes, frequencies, args.output )

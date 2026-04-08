

import numpy as np
import subprocess
from datetime import datetime
from time import time
import os
from re import sub
from pathlib import Path
import json


def get_case_string( method, mesh, freq ):
	return f"{method}_{mesh}_{freq}"


def run_permutations( methods, meshes, frequencies, output_dir ):

	script_dir = Path(__file__).absolute().parent.parent.parent # .../EMPy/Tests/vv/this_file
	input_dir = Path(__file__).absolute().parent
	mesh_dir = os.path.join( input_dir.parent, "meshes" )

	timestamp = datetime.now().isoformat()
	decimal_ind = timestamp.index(".")
	timestamp = sub( ":", "-", timestamp[:decimal_ind] )
	logfilename = os.path.join( output_dir, timestamp + "_validation_array.log" )
	logfile = open( logfilename, "w" )

	runtimes={}

	# run all cases
	for method in methods:
		for mesh in meshes:
			for freq in frequencies:
				
				case_string = get_case_string( method, mesh, freq )
				
				logfile.write( f"Beginning {case_string}\n" )
				logfile.flush()
				
				script_name = os.path.join( script_dir, f"simple_{method}.py" )
				input_filename = os.path.join( input_dir, "validation_input.json" )
				mesh_filename = os.path.join( mesh_dir, f"{mesh}.vtk" )
				output_name = os.path.join( output_dir, case_string )
				
				t1 = time()
				subprocess.run([ "python", script_name, input_filename,
					             "--mesh", mesh_filename, "--frequency", freq, "--output", output_name ],
					             stdout=logfile, stderr=logfile )
				t2 = time()
				
				runtime_str = f"{t2-t1:.0f}"
				runtimes[case_string] = runtime_str
				logfile.write(f"Time elapsed: {runtime_str} seconds\n\n")
				logfile.flush()

	# Timing chart
	logfile.write(f"\nTiming charts:\n")
	col_width=20
	n_cols = len(meshes)+1
	fmt = "|".join([f"{{{i}:^{col_width}s}}" for i in range(n_cols)]) + "\n"
	row_separator = fmt.format( *(["-"*col_width]*n_cols) )
	for freq in frequencies:
		logfile.write(f"f = {freq}\n")
		logfile.write( row_separator )
		logfile.write( fmt.format( *(["method \\ mesh "]+meshes) ) )
		logfile.write( row_separator )
		for method in methods:
			strs_to_write = [method]
			
			for mesh in meshes:
				case_string = get_case_string( method, mesh, freq )
				runtime_str = runtimes.get( case_string, "n/a" )
				strs_to_write.append( runtime_str )
			
			logfile.write( fmt.format( *strs_to_write ) )
			logfile.write( row_separator )
		
		logfile.write("\n")

	logfile.close()


def load_test_plan( filename ):
	# Standard test plan (meshes are good from about 100-400MHz)
	methods = ["mfie", "ipo", "posbr"]
	meshes = ["Cylinder", "Plate", "Dihedral", "tooth", "Sphere"]
	frequencies = ["400M", "200M"]
	
	with open( filename, "r" ) as f:
		d = json.load( f )
	
	if "methods" in d:
		methods = d["methods"]
	if "meshes" in d:
		meshes = d["meshes"]
	if "frequencies" in d:
		frequencies = d["frequencies"]
	
	return methods, meshes, frequencies








	


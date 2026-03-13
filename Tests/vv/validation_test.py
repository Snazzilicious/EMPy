
import numpy as np
import subprocess
from datetime import datetime
from time import time
import os
import shutil
from re import sub
from pathlib import Path
import h5py
import sys
import json


# Standard test plan (meshes are good from about 100-400MHz)
methods = ["mfie", "ipo", "posbr"]
meshes = ["Cylinder", "Plate", "Dihedral", "tooth", "Sphere"]
frequencies = ["400M", "200M"]


def get_case_string( method, mesh, freq ):
	return f"{method}_{mesh}_{freq}"


def run_permutations( methods, meshes, frequencies, output_dir ):

	script_dir = Path(__file__).absolute().parent.parent.parent # .../EMPy/Tests/vv/this_file
	input_dir = Path(__file__).absolute().parent
	mesh_dir = os.path.join( input_dir.parent, "meshes" )

	timestamp = datetime.now().isoformat()
	decimal_ind = timestamp.index(".")
	timestamp = sub( ":", "-", timestamp[:decimal_ind] )
	logfilename = os.path.join( output_dir, timestamp + "_validation.log" )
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


def compare_results( filename1, filename2, skip_datasets=None ):
	res1 = h5py.File( filename1, "r" )
	res2 = h5py.File( filename2, "r" )
	
	if skip_datasets is None:
		skip_datasets=[]

	queue = [(res1,res2,"")]
	
	failed=[]
	while len(queue) > 0:
		dataset1,dataset2,dataset_name = queue.pop(0)

		if hasattr( dataset1, "keys" ):
			for k in set(dataset1).union(set(dataset2)):
				if not k in skip_datasets:
					queue.append( (dataset1[k],dataset2[k],k) )
		
		elif not np.allclose( dataset1[:,:], dataset2[:,:] ):
			failed.append(dataset_name)
	
	res1.close()
	res2.close()

	return failed


def test_for_change():

	reference_dir = os.path.join( Path(__file__).absolute().parent, "reference_data" )
	test_dir = os.path.join( Path(__file__).absolute().parent, "test_data" )

	failed=[]
	
	for filename in os.listdir( test_dir ):
		if not "h5" in filename:
			continue
		
		reference_filename = os.path.join( reference_dir, filename )
		test_filename = os.path.join( test_dir, filename )

		if not os.path.exists( reference_filename ):
			failed.append( (reference_filename,test_filename,"reference_file_missing") )
			continue
		
		new_failed = compare_results( test_filename, reference_filename )
		failed.extend([ (reference_filename,test_filename,dataset_name) for dataset_name in new_failed ])

	assert len(failed) == 0


def test_for_consistency():

	reference_dir = os.path.join( Path(__file__).absolute().parent, "reference_data" )
	test_dir = os.path.join( Path(__file__).absolute().parent, "test_data" )

	cases_to_compare = []
	
	# Plate: MFIE to all asymptotics
	for method in ["ipo","posbr"]: # TODO add hybrid
		for freq in frequencies:
			cases_to_compare.append(( get_case_string( "mfie", "Plate", freq ), get_case_string( method, "Plate", freq ) ))
	
	# Dihedral: MFIE to IPO & hybrid (not sure if posbr will match)
	for method in ["ipo"]: # TODO add hybrid
		for freq in frequencies:
			cases_to_compare.append(( get_case_string( "mfie", "Dihedral", freq ), get_case_string( method, "Dihedral", freq ) ))
	
	# Sphere & cylinder: IPO to all asymptotics
	for method in ["posbr"]: # TODO add hybrid
		for mesh in ["Cylinder","Sphere"]:
			for freq in frequencies:
				cases_to_compare.append(( get_case_string( "ipo", mesh, freq ), get_case_string( method, mesh, freq ) ))
	
	# TODO EFIE to MFIE: all XXX beware E vs H
	# TODO Hybrid better than or equal to IPO in all cases
	
	failed=[]
	
	for casename1, casename2 in cases_to_compare:
		
		filename1 = os.path.join( test_dir, f"{casename1}.h5" )
		filename2 = os.path.join( test_dir, f"{casename2}.h5" )
		
		new_failed = compare_results( filename1, filename2, skip_datasets=["currents"] )
		failed.extend([ (casename1,casename2,dataset_name) for dataset_name in new_failed ])
		
	assert len(failed) == 0


	
	

if __name__ == "__main__":

	output_dir = os.path.join( Path(__file__).absolute().parent, "test_data" )
	
	if len(sys.argv) >= 2:
		test_plan_filename = sys.argv[1]
		with open( test_plan_filename, "r" ) as f:
			d = json.load( f )
		
		if "methods" in d:
			methods = d["methods"]
		if "meshes" in d:
			meshes = d["meshes"]
		if "frequencies" in d:
			frequencies = d["frequencies"]
	
	if not os.path.isdir(output_dir):
		os.makedirs(output_dir)
	
	run_permutations( methods, meshes, frequencies, output_dir )






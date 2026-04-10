
import numpy as np
import os
import h5py
from pathlib import Path

from .vv_util import get_case_string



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

	test_dir = os.path.join( Path(__file__).absolute().parent, "test_data" )

	cases_to_compare = []
	
	frequencies = ["200M","400M"]
	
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














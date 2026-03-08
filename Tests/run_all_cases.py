
import subprocess
from datetime import datetime
from time import time
import os
from re import sub

script_dir = "/home/ian/EMPy"
input_dir = os.path.join( script_dir, "Tests" )
mesh_dir = os.path.join( input_dir, "meshes" )
output_dir = os.path.join( input_dir, "vv" )

if not os.path.isdir(output_dir):
	os.makedirs(output_dir)

timestamp = datetime.now().isoformat()
decimal_ind = timestamp.index(".")
timestamp = sub( ":", "-", timestamp[:decimal_ind] )
logfilename = os.path.join( output_dir, timestamp + "_validation.log" )
logfile = open( logfilename, "w" )

methods = ["mfie", "ipo", "posbr"]
meshes = ["Cylinder", "Plate", "Dihedral", "tooth", "Sphere"]
frequencies = ["400M", "200M"] # meshes are good from about 100-400MHz

runtimes={}

def get_case_string( method, mesh, freq ):
	return f"{method}_{mesh}_{freq}"

for method in methods:
	for mesh in meshes:
		for freq in frequencies:
			
			if method == "mfie" and mesh == "Sphere":
				continue
			
			case_string = get_case_string( method, mesh, freq )
			
			logfile.write( f"Beginning {case_string}\n" )
			logfile.flush()
			
			script_name = os.path.join( script_dir, f"simple_{method}.py" )
			input_filename = os.path.join( input_dir, "validation_run.json" )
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





import h5py

for method in methods:
	for mesh in meshes:
		for freq in frequencies:
			case_string = get_case_string( method, mesh, freq )
			
			reference_filename = os.path.join( reference_dir, f"{case_string}.h5" )
			test_filename = os.path.join( test_dir, f"{case_string}.h5" )
			reference = h5py.File( reference_filename, "r" )
			test = h5py.File( test_filename, "r" )

			queue = [(reference,test)]
			
			while len(queue) > 0:
				test,reference = queue.pop(0)

				if hasattr( test, "keys" ):
					for k in test:
						queue.append( (test[k],reference[k]) )
				else:
					print( np.allclose( test[:,:], reference[:,:] ) )




import h5py

for casename1, casename2 in cases_to_compare:
	
	filename1 = os.path.join( test_dir, f"{casename1}.h5" )
	filename2 = os.path.join( test_dir, f"{casename2}.h5" )
	res1 = h5py.File( filename1, "r" )
	res2 = h5py.File( filename2, "r" )

	queue = [(res1,res2)]
	
	while len(queue) > 0:
		res1,res2 = queue.pop(0)

		if hasattr( res1, "keys" ):
			for k in res1:
				if "currents" in k:
					continue
				queue.append( (res1[k],res2[k]) )
		else:
			print( np.allclose( res1[:,:], res2[:,:] ) )








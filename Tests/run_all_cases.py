
import subprocess
from datetime import datetime
from time import time
import os
from re import sub

script_dir = "/home/iholloway/EMPy"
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

for method in methods:
	for mesh in meshes:
		for freq in frequencies:
			
			if method == "mfie" and mesh == "Sphere":
				continue
			
			case_string = f"{method}_{mesh}_{freq}"
			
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
			logfile.write(f"Time elapsed: {t2-t1:.0f} seconds\n\n")
			logfile.flush()
			
logfile.close()

	

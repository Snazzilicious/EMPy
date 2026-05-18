
import numpy as np
from scipy import sparse

import os
import sys
empy_dir = os.path.sep.join( os.path.abspath(__file__).split(os.path.sep)[:-2] )
sys.path.insert( 0, empy_dir )

import EMPy as ep
import h5py


ep.Logging.stdout("Beginning Full Wave MOM")


cmdline = ep.Inputs.get_standard_arg_parser()
args = cmdline.parse_args()

input_filename = args.input
user_inputs = ep.Inputs.read_input_file( input_filename )

mesh_filename, freq, output = ep.Inputs.get_case_settings( user_inputs )


# load mesh
if args.mesh is not None:
	mesh_filename = args.mesh
vertices, faces, groups, gnames = ep.Mesh.load_by_extension( mesh_filename )


ep.Logging.stdout("Mesh Loaded")


# Excitation params
if args.frequency is not None:
	freq = args.frequency
w = ep.EM.omega_from_Hz( freq )
k = ep.EM.k_from_omega( w )

observations = ep.Inputs.get_observations( user_inputs )

# Get unique excitations
excitations={}
for obs_type in observations:
	for obs in observations[obs_type]:
		for exc in obs.get_excitations():
			excitations[ str(exc) ] = exc
nrhs = len(excitations)


ep.Logging.stdout("Observations and Excitations Parsed")


# Construct impedance matrix
# assign basis functions to mesh
face_inds, origin_cols = ep.MOM.assign_rwgs( faces )
n_unk = len(face_inds)
origins, areas, edge_lengths = ep.MOM.get_rwg_parameters( vertices, faces, face_inds, origin_cols )

# TODO get integration pts and wts
int_pts, int_wts = ...

# get cluster tree TODO use generic integrator with f(x) = x
unk_centers = np.zeros(( n_unk, 3 ))
for i in range(n_pts):
	unk_centers += int_pts[i,:,:].T * wts[i,:]
unk_centers = ( unk_centers.T / np.sum(wts,axis=0) ).T
root, sorted_inds = ep.hmath.clustering.get_cluster_tree( unk_centers, min_block_size )

# TODO get appropriate Admissibility evaluator

# TODO get filler

# get hMatrix
M = ep.hmath.hMatrix( n_unks, n_unks, min_block_size )
ep.hmath.clustering.partition_matrix( M, root, root, admisibility_eval )
ep.hmath.fill( M, fill_func )

# TODO fill RHS


ep.Logging.stdout("Impedance matrix and RHS constructed")


p = np.zeros( M.shape[0], dtype = np.uint64 )
ep.hmath.GETRF( p, M )
ep.hmath.TRSM( "L", "L", p, M, B )
ep.hmath.TRSM( "L", "U", p, M, B )


ep.Logging.stdout("Solution computed")


# Save currents to file
if args.output is not None:
	output = args.output

from pathlib import Path
if output is None:
	output = "mom_{0:s}_{1:.0f}Hz".format( Path(mesh_filename).stem, freq )

f = h5py.File( output+".h5", 'w' )

current_group = f.create_group( "currents" )

for j,ename in enumerate(excitations):
	J = ( v1s.T * sol[:n_faces,j] + v2s.T * sol[n_faces:,j] ).T
	current_group.create_dataset( ename, data=J )


ep.Logging.stdout("Solution saved")


# Compute observables
for type_string in observations:
	type_group = f.create_group( type_string )
	for obs in observations[ type_string ]:
		this_group = type_group.create_group( obs.label )
		
		if type_string == ep.Inputs.MonostaticDescriptor.type_string:
			xzxz_angles = np.vstack([ [x,z,x,z] for x,z in obs.angles ])
		elif type_string == ep.Inputs.BistaticDescriptor.type_string:
			xzxz_angles = np.vstack([ [ *(obs.incident_angles), x,z ] for x,z in obs.angles ])
		
		angles_group = this_group.create_dataset( "angles", data=xzxz_angles )
		angles_group.attrs["labels"] = np.bytes_("(x_angle_in, z_angle_in, x_angle_out, z_angle_out) in radians")
		
		ffs = this_group.create_dataset( "farfield", (obs.n_angles,4), dtype=np.complex128 )
		ffs.attrs["labels"] = np.bytes_("in|out: xx, xz, zx, zz")
		
		obs.compute_observation( k, current_group, int_pts, int_wts, fld_type="H", out=ffs )
	

f.close()


ep.Logging.stdout("Observations computed and saved")






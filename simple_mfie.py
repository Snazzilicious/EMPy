
import numpy as np

import os
import sys
empy_dir = os.path.sep.join( os.path.abspath(__file__).split(os.path.sep)[:-2] )
sys.path.insert( 0, empy_dir )

import EMPy as ep
import h5py


ep.Logging.stdout("Beginning MOM-MFIE")


cmdline = ep.Inputs.get_standard_arg_parser()
args = cmdline.parse_args()

input_filename = args.input
user_inputs = ep.Inputs.read_input_file( input_filename )

mesh_filename, freq, output = ep.Inputs.get_case_settings( user_inputs )


# load mesh
if args.mesh is not None:
	mesh_filename = args.mesh
vertices, faces, groups, gnames = ep.Mesh.load_by_extension( mesh_filename )
normals, v1s,v2s, areas = ep.Mesh.local_basis_areas( vertices, faces )
centroids = ep.Mesh.get_centroids( vertices, faces )
n_faces = len(faces)


ep.Logging.stdout("Mesh Loaded")


# Excitation params
if args.frequency is not None:
	freq = args.frequency
w = ep.EM.omega_from_Hz( freq )
k = ep.EM.k_from_omega( w )

observations = ep.Inputs.get_observations( user_inputs )
excitations = ep.Inputs.get_unique_excitations( observations )
nrhs = len(excitations)


ep.Logging.stdout("Observations and Excitations Parsed")


# construct impedance matrix
M = np.identity( 2*n_faces, dtype=np.complex128 )
for i in range(n_faces):
	test_centroid = centroids[i].copy()
	centroids[i] += 1 # to avoid divide by zero
	_, dG = ep.EM.Helmholtz_G( test_centroid, centroids, k, compute_dG=True )
	centroids[i,:] = test_centroid[:]
	dG[i,:] = 0.0
	
	cross1 = np.cross( normals[i], np.cross( v1s, dG ) )
	cross2 = np.cross( normals[i], np.cross( v2s, dG ) )
	
	row11 = 2 * cross1.dot( v1s[i] ) * areas
	row12 = 2 * cross2.dot( v1s[i] ) * areas
	row21 = 2 * cross1.dot( v2s[i] ) * areas
	row22 = 2 * cross2.dot( v2s[i] ) * areas
	
	M[i,:n_faces] -= row11
	M[i,n_faces:] -= row12
	M[i+n_faces,:n_faces] -= row21
	M[i+n_faces,n_faces:] -= row22

# construct RHS
b = np.zeros( (2*n_faces,nrhs), dtype=np.complex128 )
for j,ename in enumerate(excitations):
	n_cross_H = np.cross( normals, excitations[ename]( centroids, k ) )
	
	b[:n_faces,j] = 2 * np.vecdot( v1s, n_cross_H )
	b[n_faces:,j] = 2 * np.vecdot( v2s, n_cross_H )


ep.Logging.stdout("Impedance matrix and RHS constructed")


# Solve
sol = np.linalg.solve( M, b )


ep.Logging.stdout("Solution computed")


# Save currents to file
if args.output is not None:
	output = args.output

from pathlib import Path
if output is None:
	output = "mfie_{0:s}_{1:.0f}Hz".format( Path(mesh_filename).stem, freq )

f = h5py.File( output+".h5", 'w' )

current_group = f.create_group( "currents" )

for j,ename in enumerate(excitations):
	J = ( v1s.T * sol[:n_faces,j] + v2s.T * sol[n_faces:,j] ).T
	current_group.create_dataset( ename, data=J )


ep.Logging.stdout("Solution saved")


# Compute observables
# Monostatic sweep
monostatic_group = f.create_group( "monostatic" )
monostatic = observations["monostatic"]
angles = monostatic_group.create_dataset( "angles", data=monostatic.angles )
angles.attrs["labels"] = np.bytes_("(x_angle, z_angle) in radians")
n_angles = len(monostatic.angles)
ffs = monostatic_group.create_dataset( "farfield", (n_angles,4), dtype=np.complex128 )
ffs.attrs["labels"] = np.bytes_("in|out: xx, xz, zx, zz")

tmp_ff_x = np.zeros( (n_angles,3), dtype=np.complex128 )
tmp_ff_z = np.zeros( (n_angles,3), dtype=np.complex128 )

for i, exc in enumerate(monostatic.get_excitations()):
	obs_x_ang, obs_z_ang = monostatic.angles[ i//2, : ]
	obs_dir = ep.EM.x_angle_z_angle_to_dir( obs_x_ang, obs_z_ang )
	
	J = current_group[str(exc)][:,:]
	if i // 2 == 0:
		tmp_ff_x[i,:] = H_farfield( obs_dir, k, J, centroids, areas )
	else:
		tmp_ff_z[i,:] = H_farfield( obs_dir, k, J, centroids, areas )

ff_xx, ff_xz = ep.EM.projected_farfield( monostatics.angles, tmp_ff_x )
ff_zx, ff_zz = ep.EM.projected_farfield( monostatics.angles, tmp_ff_z )

ffs[:,0] = f_xx
ffs[:,2] = f_xz
ffs[:,3] = f_zx
ffs[:,4] = f_zz
	

# Bistatic sweeps
bistatic_group = f.create_group( "bistatic" )
for bistatic in observations["bistatic"]:
	this_group = bistatic_group.create_group( bistatic.label )
	
	angles = this_group.create_dataset( "angles", data=bistatic.angles )
	angles.attrs["labels"] = np.bytes_("(x_angle, z_angle) in radians")
	
	n_angles = len(bistatic.angles)
	ffs = this_group.create_dataset( "farfield", (n_angles,2), dtype=np.complex128 )
	ffs.attrs["labels"] = np.bytes_("in|out: xx, xz, zx, zz")
	tmp_ffs = np.zeros( (n_angles,3), dtype=np.complex128 )
	
	exc_x, exc_z = bistatic.get_excitations()
	
	# x polarized excitation
	J = current_group[str(exc_x)][:,:]

	for i, (obs_x_ang, obs_z_ang) in enumerate(bistatic.angles):
		obs_dir = ep.EM.x_angle_z_angle_to_dir( obs_x_ang, obs_z_ang )
		tmp_ffs[i,:] = H_farfield( obs_dir, k, J, centroids, areas )
	
	ff_x, ff_z = ep.EM.projected_farfield( bistatic.angles, tmp_ffs )
	ffs[:,0] = ff_x
	ffs[:,1] = ff_z
	
	# z polarized excitation
	J = current_group[str(exc_z)][:,:]

	for i, (obs_x_ang, obs_z_ang) in enumerate(bistatic.angles):
		obs_dir = ep.EM.x_angle_z_angle_to_dir( obs_x_ang, obs_z_ang )
		tmp_ffs[i,:] = H_farfield( obs_dir, k, J, centroids, areas )
	
	ff_x, ff_z = ep.EM.projected_farfield( bistatic.angles, tmp_ffs )
	ffs[:,2] = ff_x
	ffs[:,3] = ff_z


f.close()
	
		
ep.Logging.stdout("Farfield computed")


face_results = { "H_inc_real" : np.real(incident), "H_inc_imag" : np.imag(incident) }
face_results["J_real"] = np.real(J)
face_results["J_imag"] = np.imag(J)
face_results["areas"] = areas
face_results["1/R"] = 1.0 / (np.linalg.norm( centroids[250]-centroids, axis=1 )+1e-15)

ep.Mesh.write_vtk( output+"_results.vtk", vertices, faces, face_values=face_results )











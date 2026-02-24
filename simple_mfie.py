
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

# Get unique excitations
excitations={}
for obs_type in observations:
	for obs in observations[obs_type]:
		for exc in obs.get_excitations():
			excitations[ str(exc) ] = exc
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
if "monostatic_farfield" in observations:
	monostatic_group = f.create_group( "monostatic" )
	monostatic = observations["monostatic_farfield"][0]
	
	xzxz_angles = np.vstack([ [x,z,x,z] for x,z in monostatic.angles ])
	angles_group = monostatic_group.create_dataset( "angles", data=xzxz_angles )
	angles_group.attrs["labels"] = np.bytes_("(x_angle_in, z_angle_in, x_angle_out, z_angle_out) in radians")
	n_angles = len(monostatic.angles)
	
	ffs = monostatic_group.create_dataset( "farfield", (n_angles,4), dtype=np.complex128 )
	ffs.attrs["labels"] = np.bytes_("in|out: xx, xz, zx, zz")

	tmp_ff_x = np.zeros( (n_angles,3), dtype=np.complex128 )
	tmp_ff_z = np.zeros( (n_angles,3), dtype=np.complex128 )

	for i, exc in enumerate(monostatic.get_excitations()):
		obs_x_ang, obs_z_ang = monostatic.angles[ i//2, : ]
		obs_dir = ep.Geometry.x_angle_z_angle_to_dir( obs_x_ang, obs_z_ang )
		
		J = current_group[str(exc)][:,:]
		if i % 2 == 0:
			tmp_ff_x[i//2,:] = ep.EM.H_farfield( obs_dir, k, J, centroids, areas )
		else:
			tmp_ff_z[i//2,:] = ep.EM.H_farfield( obs_dir, k, J, centroids, areas )

	ff_xx, ff_xz = ep.EM.projected_farfield( monostatic.angles, tmp_ff_x )
	ff_zx, ff_zz = ep.EM.projected_farfield( monostatic.angles, tmp_ff_z )

	ffs[:,0] = ff_xx
	ffs[:,1] = ff_xz
	ffs[:,2] = ff_zx
	ffs[:,3] = ff_zz


# Bistatic sweeps
if "bistatic_farfield" in observations:
	bistatic_group = f.create_group( "bistatic" )
	for bistatic in observations["bistatic_farfield"]:
		this_group = bistatic_group.create_group( bistatic.label )
		
		exc_x, exc_z = bistatic.get_excitations()
		
		x_in = exc_x.x_angle - np.pi
		z_in = np.pi - exc_x.z_angle
		xzxz_angles = np.vstack([ [x_in,z_in,x,z] for x,z in bistatic.angles ])
		angles_group = this_group.create_dataset( "angles", data=xzxz_angles )
		angles_group.attrs["labels"] = np.bytes_("(x_angle_in, z_angle_in, x_angle_out, z_angle_out) in radians")
		
		n_angles = len(bistatic.angles)
		ffs = this_group.create_dataset( "farfield", (n_angles,4), dtype=np.complex128 )
		ffs.attrs["labels"] = np.bytes_("in|out: xx, xz, zx, zz")
		tmp_ffs = np.zeros( (n_angles,3), dtype=np.complex128 )
		
		for exc_i,exc in enumerate([exc_x,exc_z]):
		
			J = current_group[str(exc)][:,:]

			for i, (obs_x_ang, obs_z_ang) in enumerate(bistatic.angles):
				obs_dir = ep.Geometry.x_angle_z_angle_to_dir( obs_x_ang, obs_z_ang )
				tmp_ffs[i,:] = ep.EM.H_farfield( obs_dir, k, J, centroids, areas )
			
			ff_x, ff_z = ep.EM.projected_farfield( bistatic.angles, tmp_ffs )
			ffs[:,0 + 2*exc_i] = ff_x
			ffs[:,1 + 2*exc_i] = ff_z
	

f.close()


ep.Logging.stdout("Observations computed and saved")














import numpy as np
from scipy import sparse

import os
import sys
empy_dir = os.path.sep.join( os.path.abspath(__file__).split(os.path.sep)[:-2] )
sys.path.insert( 0, empy_dir )

import EMPy as ep
import h5py


ep.Logging.stdout("Beginning Hybrid IPO-MOM")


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
vis_map = ep.IPO.get_recieve_map_optimized( centroids, normals )

# update visibility for MOM faces
nbr_map = ep.Mesh.get_nbr_map( faces )
is_mom = ep.Mesh.get_mom_faces( nbr_map, normals )

from sklearn.neighbors import KDTree
kdt = KDTree(centroids)
nearest_neighbors = kdt.query_radius( centroids[is_mom], 2*(ep.EM.c / freq) ) if np.any(is_mom) else [] # includes self index TODO workers=-1

adtl_recvs = [[] for _ in vis_map]
for i,nbr_list in zip(np.where(is_mom)[0],nearest_neighbors):
	vis_map[i] = np.union1d( vis_map[i], nbr_list ) # update recieve list
	for j in nbr_list:
		adtl_recvs[j].append(i)

for i,recv_list in enumerate(adtl_recvs): # update radiate list
	if len(recv_list) > 0:
		vis_map[i] = np.union1d( vis_map[i], recv_list )


M = sparse.identity( 2*n_faces, dtype=np.complex128, format='lil' )
#M = sparse.lil_matrix( (2*n_faces,2*n_faces), dtype=np.complex128 )
for i in range(n_faces):
	if len(vis_map[i]) == 0:
		continue
	
	test_centroid = centroids[i].copy()
	centroids[i] += 1 # to avoid divide by zero
	_, dG = ep.EM.Helmholtz_G( test_centroid, centroids[vis_map[i]], k, compute_dG=True )
	centroids[i,:] = test_centroid[:]
	dG[i,:] = 0.0
	
	cross1 = np.cross( normals[i], np.cross( v1s[vis_map[i]], dG ) )
	cross2 = np.cross( normals[i], np.cross( v2s[vis_map[i]], dG ) )
	
	A = 2 * areas[vis_map[i]]
	row11 = cross1.dot( v1s[i] ) * A
	row12 = cross2.dot( v1s[i] ) * A
	row21 = cross1.dot( v2s[i] ) * A
	row22 = cross2.dot( v2s[i] ) * A
	
	M[i,vis_map[i]] -= row11
	M[i,vis_map[i]+n_faces] -= row12
	M[i+n_faces,vis_map[i]] -= row21
	M[i+n_faces,vis_map[i]+n_faces] -= row22
print(f"{M.nnz} / {np.prod(M.shape)}, {100 * M.nnz / np.prod(M.shape)}%")
M = M.tocsr()

# construct RHS
b = np.zeros( (2*n_faces,nrhs), dtype=np.complex128 )
for j,ename in enumerate(excitations):
	illuminated = ep.IPO.is_illuminated_pw( excitations[ename].direction, normals )
	n_cross_H = np.cross( normals, excitations[ename]( centroids, k ) )
	
	b[:n_faces,j] = 2 * np.vecdot( v1s, n_cross_H ) * illuminated
	b[n_faces:,j] = 2 * np.vecdot( v2s, n_cross_H ) * illuminated


ep.Logging.stdout("Impedance matrix and RHS constructed")


sol = sparse.linalg.spsolve( M, b ).reshape((-1,nrhs))


ep.Logging.stdout("Solution computed")


# Save currents to file
if args.output is not None:
	output = args.output

from pathlib import Path
if output is None:
	output = "ipomom_{0:s}_{1:.0f}Hz".format( Path(mesh_filename).stem, freq )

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
	angles = monostatic_group.create_dataset( "angles", data=monostatic.angles )
	angles.attrs["labels"] = np.bytes_("(x_angle, z_angle) in radians")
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
		
		angles = this_group.create_dataset( "angles", data=bistatic.angles )
		angles.attrs["labels"] = np.bytes_("(x_angle, z_angle) in radians")
		
		n_angles = len(bistatic.angles)
		ffs = this_group.create_dataset( "farfield", (n_angles,4), dtype=np.complex128 )
		ffs.attrs["labels"] = np.bytes_("in|out: xx, xz, zx, zz")
		tmp_ffs = np.zeros( (n_angles,3), dtype=np.complex128 )
		
		exc_x, exc_z = bistatic.get_excitations()
		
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

""" Iterative solve
current_tol = 1e-2
max_its = 10

J0 = b

Js = [ J0 ]

err = np.inf
it=0
while err > current_tol and it < max_its :
	Js.append( b - M.dot( Js[-1] ) )
	err = np.linalg.norm( Js[-1] - Js[-2] ) / len(J0)
	it += 1

sol = sols[-1]
# TODO compute farfield
"""

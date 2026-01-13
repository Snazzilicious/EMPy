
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



mesh_filename = args.mesh
vertices, faces, groups, gnames = ep.Mesh.load_by_extension( mesh_filename )


ep.Logging.stdout("Mesh Loaded")


normals, v1s,v2s, areas = ep.Mesh.local_basis_areas( vertices, faces )
centroids = ep.Mesh.get_centroids( vertices, faces )
n_faces = len(faces)


ep.Logging.stdout("Geometry calculations complete")


# Find MOM groups
nbr_map = ep.Mesh.get_nbr_map( faces )
is_mom = ep.Mesh.get_mom_faces( nbr_map, normals )


# Excitation params
freq = args.frequency if args.frequency is not None else 1e9
w = ep.EM.omega_from_Hz( freq )
k = ep.EM.k_from_omega( w )

# z and x angle positions of incident waves
incident_angs = [(90.0, 0.0)]
nrhs=len(incident_angs)
incident = np.zeros( (n_faces,3*nrhs), dtype=np.complex128 )
for j,(z_ang,x_ang) in enumerate(incident_angs):
	p = -ep.Geometry.x_angle_z_angle_to_dir( x_ang, z_ang )
	H = -ep.Geometry.x_angle_z_angle_to_dir( x_ang+np.pi, (np.pi/2) - z_ang )
	illuminated = ep.IPO.is_illuminated_pw( p, normals )
	incident[:,3*j:3*j+3] = ( ep.EM.planewave( k, p, H, centroids ).T * illuminated ).T


# construct impedance matrix
vis_map = ep.IPO.get_recieve_map_optimized( centroids, normals )

# update visibility for MOM faces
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
	
	g = ep.EM.gradx_G( centroids[i], centroids[vis_map[i]], k )
	cross1 = np.cross( normals[i], np.cross( v1s[vis_map[i]], g ) )
	cross2 = np.cross( normals[i], np.cross( v2s[vis_map[i]], g ) )
	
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
	
# construct RHS / initial_current
b = np.zeros( (2*n_faces,nrhs), dtype=np.complex128 )
for j in range(nrhs):
	n_cross_H = np.cross( normals, incident[:, 3*j:3*j+3] )
	
	b[:n_faces,j] = 2 * np.vecdot( v1s, n_cross_H )
	b[n_faces:,j] = 2 * np.vecdot( v2s, n_cross_H )


ep.Logging.stdout("Impedance matrix and RHS constructed")


sol = sparse.linalg.spsolve( M, b ).reshape((-1,nrhs))
J = np.zeros( (n_faces,3*nrhs), dtype=np.complex128 )
for j in range(nrhs):
	J[:,3*j:3*j+3] = ( v1s.T * sol[:n_faces,j] + v2s.T * sol[n_faces:,j] ).T

from pathlib import Path
casename = args.output if args.output is not None else "ipomom_{0:s}_{1:.0f}Hz".format( Path(mesh_filename).stem, freq )

f = h5py.File( casename+".h5", 'w' )
f.create_dataset( "currents", data=J )


ep.Logging.stdout("Solution computed")


# compute farfield
obs_x_angs = np.linspace( np.radians(-180), np.radians(180), 361 )
obs_z_angs = np.radians(90) * np.ones( 361 )
obs_ang_sets = [np.column_stack(( obs_x_angs,obs_z_angs ))]
ffs = [{} for _ in range(nrhs)]
for j in range(nrhs):
	obs_angs = np.vstack( obs_ang_sets[j] )
	ff = ep.EM.bistatic_H_field( obs_angs, k, J[:,3*j:3*j+3], centroids, areas )
	ff_x, ff_z = ep.EM.projected_farfield( obs_angs, ff )
	ffs[j]['x'] = ff_x
	ffs[j]['z'] = ff_z
	#plt.plot( np.degrees(obs_x_angs), ep.EM.to_dBsm(ff_z) )


ep.Logging.stdout("Farfield computed")


face_results = { "H_inc_real" : np.real(incident), "H_inc_imag" : np.imag(incident) }
face_results["J_real"] = np.real(J)
face_results["J_imag"] = np.imag(J)
face_results["areas"] = areas

ep.Mesh.write_vtk( casename+"_result.vtk", vertices, faces, face_values=face_results )


f.close()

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

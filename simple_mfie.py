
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



# load mesh
mesh_filename = args.mesh
vertices, faces, groups, gnames = ep.Mesh.load_by_extension( mesh_filename )
normals, v1s,v2s, areas = ep.Mesh.local_basis_areas( vertices, faces )
centroids = ep.Mesh.get_centroids( vertices, faces )
n_faces = len(faces)


ep.Logging.stdout("Mesh Loaded")


# Excitation params
freq = args.frequency if args.frequency is not None else 1e9
w = ep.EM.omega_from_Hz( freq )
k = ep.EM.k_from_omega( w )

nrhs=1
z_ang = np.radians( 90.0 )
x_ang = np.radians( 0.0 )
p = -ep.Geometry.x_angle_z_angle_to_dir( x_ang, z_ang )
H = -ep.Geometry.x_angle_z_angle_to_dir( x_ang+np.pi, (np.pi/2) - z_ang )
incident = ep.EM.planewave( k, p, H, centroids )

# TODO
excitations = ep.Inputs.get_excitations( input_file )
nrhs = len(excitations)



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

# TODO construct RHS
b = np.zeros( (2*n_faces,nrhs), dtype=np.complex128 )
for j in range(nrhs):
	n_cross_H = np.cross( normals, excitations[i]( centroids ) )
	
	b[:n_faces,j] = 2 * np.vecdot( v1s, n_cross_H )
	b[n_faces:,j] = 2 * np.vecdot( v2s, n_cross_H )


ep.Logging.stdout("Impedance matrix and RHS constructed")


sol = np.linalg.solve( M, b )


ep.Logging.stdout("Solution computed")


from pathlib import Path
casename = args.output if args.output is not None else "mfie_{0:s}_{1:.0f}Hz".format( Path(mesh_filename).stem, freq )

f = h5py.File( casename+".h5", 'w' )

current_group = f.create_group( "currents" )

for j in range(nrhs):
	J = ( v1s.T * sol[:n_faces,j] + v2s.T * sol[n_faces:,j] ).T
	current_group.create_dataset( excitations[i].name, data=J )


ep.Logging.stdout("Solution saved")


# compute farfield
obs_x_angs = np.linspace( np.radians(-180), np.radians(180), 361 )
obs_z_angs = np.radians(90) * np.ones( 361 )
obs_angs = np.column_stack( (obs_x_angs,obs_z_angs) )
ff = ep.EM.bistatic_H_field( obs_angs, k, J, centroids, areas )

ff_x, ff_z = ep.EM.projected_farfield( obs_angs, ff )
#plt.plot( np.degrees(obs_x_angs), ep.EM.to_dBsm(ff_z) )

for i_exc, obs_x_ang, obs_z_ang in observations:
	# TODO ???


ep.Logging.stdout("Farfield computed")


face_results = { "H_inc_real" : np.real(incident), "H_inc_imag" : np.imag(incident) }
face_results["J_real"] = np.real(J)
face_results["J_imag"] = np.imag(J)
face_results["areas"] = areas
face_results["1/R"] = 1.0 / (np.linalg.norm( centroids[250]-centroids, axis=1 )+1e-15)

ep.Mesh.write_vtk( casename+"_results.vtk", vertices, faces, face_values=face_results )


f.close()









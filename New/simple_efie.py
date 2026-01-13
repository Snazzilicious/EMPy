
import numpy as np

import Inputs
import Logging
import MeshUtils
import EM_Utils

Logging.stdout("Beginning MOM-EFIE")

cmdline = Inputs.get_standard_arg_parser()
args = cmdline.parse_args()


# load mesh
mesh_filename = args.mesh
vertices, faces, groups, gnames = MeshUtils.load_obj( mesh_filename )
normals, v1s,v2s, areas = MeshUtils.local_basis_areas( vertices, faces )
centroids = MeshUtils.get_centroids( vertices, faces )
n_faces = len(faces)
Logging.stdout("Mesh Loaded")


# Excitation params
freq = args.frequency
w = EM_Utils.omega_from_Hz( freq )
k = EM_Utils.k_from_omega( w )

nrhs=1
z_ang = np.radians( 90.0 )
x_ang = np.radians( 0.0 )
p = -EM_Utils.x_angle_z_angle_to_dir( x_ang, z_ang )
E = -EM_Utils.x_angle_z_angle_to_dir( x_ang+np.pi, (np.pi/2) - z_ang )
incident = EM_Utils.planewave( k, p, H, centroids )



# construct impedance matrix
M = np.zeros( 2*n_faces, dtype=np.complex128 )
for i in range(n_faces):
	# TODO
	# TODO check constants, e.g. \mu\omega j
	# XXX Do not multiply by areas on the left XXX
	
	test_centroid = centroids[i].copy()
	centroids[i] += 1 # to avoid divide by zero
	G, _, ddG = EM.Helmholtz_G( test_centroid, centroids, k, compute_ddG=True )
	centroids[i,:] = test_centroid[:]
	G[i,:] = 0.0
	ddG[i,:,:] = 0.0
	
	# Scalar term
	E1 = np.matvec( ddG, v1 )
	E2 = np.matvec( ddG, v2 )
	
	# Vector term TODO verify constants
	E1 += ( G * v1s.T ).T
	E2 += ( G * v2s.T ).T
	
	n_cross_E1 = np.cross( normals[i], E1 )
	n_cross_E2 = np.cross( normals[i], E2 )
	
	row11 = n_cross_E1.dot( v1s[i] ) * areas
	row12 = n_cross_E2.dot( v1s[i] ) * areas
	row21 = n_cross_E1.dot( v2s[i] ) * areas
	row22 = n_cross_E2.dot( v2s[i] ) * areas

	M[i,:n_faces] = row11
	M[i,n_faces:] = row12
	M[i+n_faces,:n_faces] = row21
	M[i+n_faces,n_faces:] = row22


# Fix diagonal term
G_diag = ( ( -1.0 + 1.0j*k ) / ( 4*np.pi ) ) * areas

n_cross_v1s = np.cross( normals, v1s )
n_cross_v2s = np.cross( normals, v2s )

d11 = np.vecdot( v1s, n_cross_v1s ) * G_diag
d12 = np.vecdot( v1s, n_cross_v2s ) * G_diag
d21 = np.vecdot( v2s, n_cross_v1s ) * G_diag
d22 = np.vecdot( v2s, n_cross_v2s ) * G_diag

np.fill_diagonal( M[:n_faces,:n_faces], d11 )
np.fill_diagonal( M[:n_faces,n_faces:], d12 )
np.fill_diagonal( M[n_faces:,:n_faces], d21 )
np.fill_diagonal( M[n_faces:,n_faces:], d22 )
	

# construct RHS
b = np.zeros( (2*n_faces,nrhs), dtype=np.complex128 )
for j in range(nrhs):
	n_cross_E = np.cross( normals, incident[:, 3*j:3*j+3] )
	
	b[:n_faces,j] = -np.vecdot( v1s, n_cross_E )
	b[n_faces:,j] = -np.vecdot( v2s, n_cross_E )

Logging.stdout("Impedance matrix and RHS constructed")

sol = np.linalg.solve( M, b )
J = ( v1s.T * sol[:n_faces,0] + v2s.T * sol[n_faces:,0] ).T

from pathlib import Path
casename = args.output if args.output is not None else "efie_{0:s}_{1:.0f}Hz".format( Path(mesh_filename).stem, freq )
np.save(casename+"_current.npy", J)

Logging.stdout("Solution computed")

# compute farfield
obs_x_angs = np.linspace( np.radians(-180), np.radians(180), 361 )
obs_z_angs = np.radians(90) * np.ones( 361 )
obs_angs = np.column_stack( (obs_x_angs,obs_z_angs) )
ff = EM_Utils.bistatic_E_field( obs_angs, k, J, centroids, areas )

ff_x, ff_z = EM_Utils.projected_farfield( obs_angs, ff )

Logging.stdout("Farfield computed")


cell_results = { "E_inc_real" : np.real(incident), "E_inc_imag" : np.imag(incident) }
cell_results["J_real"] = np.real(J)
cell_results["J_imag"] = np.imag(J)
cell_results["areas"] = areas
cell_results["1/R"] = 1.0 / (np.linalg.norm( centroids[250]-centroids, axis=1 )+1e-15)

MeshUtils.write_vtk( casename+"_results.vtk", vertices, faces, cell_values=cell_results )












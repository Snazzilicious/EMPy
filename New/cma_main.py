
import numpy as np
import sys
import Inputs
import Logging
import MeshUtils
import EM_Utils

Logging.stdout("Beginning MOM-CMA")

cmdline = Inputs.get_standard_arg_parser()
args = cmdline.parse_args()


# load mesh
mesh_filename = args.mesh
vertices, faces, groups, gnames = MeshUtils.load_obj( mesh_filename )
normals, v1s,v2s, areas = MeshUtils.local_basis_areas( vertices, faces )
centroids = MeshUtils.get_centroids( vertices, faces )
n_faces = len(faces)
Logging.stdout("Mesh Loaded")

freq = args.frequency if args.frequency is not None else 1e9
w = EM_Utils.omega_from_Hz( freq )
k = EM_Utils.k_from_omega( w )

# construct impedance matrix
M = np.identity( 2*n_faces, dtype=np.complex128 )
for i in range(n_faces):
	g = EM_Utils.gradx_G( centroids[i], centroids, k )
	cross1 = np.cross( normals[i], np.cross( v1s, g ) )
	cross2 = np.cross( normals[i], np.cross( v2s, g ) )
	
	row11 = 2 * cross1.dot( v1s[i] ) * areas
	row12 = 2 * cross2.dot( v1s[i] ) * areas
	row21 = 2 * cross1.dot( v2s[i] ) * areas
	row22 = 2 * cross2.dot( v2s[i] ) * areas
	
	M[i,:n_faces] -= row11
	M[i,n_faces:] -= row12
	M[i+n_faces,:n_faces] -= row21
	M[i+n_faces,n_faces:] -= row22


Logging.stdout("Impedance matrix constructed")


R = ( M + M.conj().T ) / 2.0

vals, vecs = np.linalg.eigh( R )

J = ( v1s.T * vecs[:n_faces,0] + v2s.T * vecs[n_faces:,0] ).T

from pathlib import Path
casename = args.output if args.output is not None else "cma_{0:s}_{1:.0f}Hz".format( Path(mesh_filename).stem, freq )
np.save(casename+"_current.npy", J)

Logging.stdout("Solution computed")

# compute farfield
obs_x_angs = np.linspace( np.radians(-180), np.radians(180), 361 )
obs_z_angs = np.radians(90) * np.ones( 361 )
obs_angs = np.column_stack( (obs_x_angs,obs_z_angs) )
ff = EM_Utils.bistatic_H_field( obs_angs, k, J, centroids, areas )

ff_x, ff_z = EM_Utils.projected_farfield( obs_angs, ff )
#plt.plot( np.degrees(obs_x_angs), EM_Utils.to_dBsm(ff_z) )

Logging.stdout("Farfield computed")


cell_results = { "J_real" : np.real(J), "J_imag" :np.imag(J) }

MeshUtils.write_vtk( casename+"_results.vtk", vertices, faces, cell_values=cell_results )












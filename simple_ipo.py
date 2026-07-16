
import numpy as np
from scipy import sparse

import os
import sys
empy_dir = os.path.sep.join( os.path.abspath(__file__).split(os.path.sep)[:-2] )
sys.path.insert( 0, empy_dir )

import EMPy as ep
import h5py


ep.Logging.stdout("Beginning IPO")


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


# construct impedance matrix - should be consistent with MOM formulation
vis_map = ep.IPO.get_recieve_map_optimized( centroids, normals )

M = sparse.identity( 2*n_faces, dtype=np.complex128, format='lil' )
#M = sparse.lil_matrix( (2*n_faces,2*n_faces), dtype=np.complex128 )
for i in range(n_faces):
    if len(vis_map[i]) == 0:
        continue
    
    # i should not be in vis_map[i], so no divide by zero
    _, dG = ep.EM.Helmholtz_G( centroids[i], centroids[vis_map[i]], k, compute_dG=True )
    
    cross1 = np.cross( normals[i], np.cross( v1s[vis_map[i]], dG ) )
    cross2 = np.cross( normals[i], np.cross( v2s[vis_map[i]], dG ) )
    
    A = 2 * areas[vis_map[i]] # the '2' comes from 2n\times H
    row11 = cross1.dot( v1s[i] ) * A
    row12 = cross2.dot( v1s[i] ) * A
    row21 = cross1.dot( v2s[i] ) * A
    row22 = cross2.dot( v2s[i] ) * A
    
    M[i,vis_map[i]] -= row11
    M[i,vis_map[i]+n_faces] -= row12
    M[i+n_faces,vis_map[i]] -= row21
    M[i+n_faces,vis_map[i]+n_faces] -= row22
print(f"{M.nnz} / {np.prod(M.shape)}, {100 * M.nnz / np.prod(M.shape):.2f}%")

# construct RHS
b = np.zeros( (2*n_faces,nrhs), dtype=np.complex128 )
for j,ename in enumerate(excitations):
    illuminated = ep.IPO.is_illuminated_pw( excitations[ename].direction, normals )
    n_cross_H = np.cross( normals, excitations[ename]( centroids, k ) )
    
    b[:n_faces,j] = 2 * np.vecdot( v1s, n_cross_H ) * illuminated
    b[n_faces:,j] = 2 * np.vecdot( v2s, n_cross_H ) * illuminated


ep.Logging.stdout("Impedance matrix and RHS constructed")

if M.nnz / np.prod(M.shape) < 0.3:
    M = M.tocsr()
    sol = sparse.linalg.spsolve( M, b ).reshape((-1,nrhs))
else:
    M = M.todense()
    sol = np.linalg.solve( M, b )


ep.Logging.stdout("Solution computed")


# Save currents to file
if args.output is not None:
    output = args.output

from pathlib import Path
if output is None:
    output = "ipo_{0:s}_{1:.0f}Hz".format( Path(mesh_filename).stem, freq )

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
        elif type_string == ep.Inputs.TrajectoryDescriptor.type_string:
            xzxz_angles = obs.angles
        
        angles_group = this_group.create_dataset( "angles", data=xzxz_angles )
        angles_group.attrs["labels"] = np.bytes_("(x_angle_in, z_angle_in, x_angle_out, z_angle_out) in radians")
        
        ffs = this_group.create_dataset( "farfield", (obs.n_angles,4), dtype=np.complex128 )
        ffs.attrs["labels"] = np.bytes_("in|out: xx, xz, zx, zz")
        
        obs.compute_observation( k, current_group, centroids, areas, fld_type="H", out=ffs )
    

f.close()


ep.Logging.stdout("Observations computed and saved")


""" Iterative solve
current_tol = 1e-2
max_its = 10

sol0 = b

sols = [ J0 ]

err = np.inf
it=0
while err > current_tol and it < max_its :
    sols.append( b - M.dot( sols[-1] ) )
    err = np.linalg.norm( sols[-1] - sols[-2] ) / len(sol0)
    it += 1

sol = sols[-1]
# TODO compute farfield
"""

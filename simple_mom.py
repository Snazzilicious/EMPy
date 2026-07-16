
# TODO short term
# verify fill
#    basic admissibility, ACA, hMatrix_fill
# compare to simple_mfie
# add Hybrid
# TODO long term
# generalize
# computing J for output file
# computing J for field calculations


import numpy as np

import os
import sys
empy_dir = os.path.sep.join( os.path.abspath(__file__).split(os.path.sep)[:-2] )
sys.path.insert( 0, empy_dir )

import EMPy as ep
import h5py


ep.Logging.stdout("Beginning Full Wave MOM")


cmdline = ep.Inputs.get_standard_arg_parser()
cmdline.add_argument('--min_block_size', type=int, help='Minimum block size for H-Matrices')
cmdline.add_argument('--max_diam_over_dist', type=int, help='Condition on pairs of mesh clusters to qualify as a low rank interaction')
args = cmdline.parse_args()

input_filename = args.input
user_inputs = ep.Inputs.read_input_file( input_filename )

mesh_filename, freq, output = ep.Inputs.get_case_settings( user_inputs )


# load mesh
if args.mesh is not None:
    mesh_filename = args.mesh
mesh = ep.Mesh.load_by_extension( mesh_filename )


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


ep.Logging.stdout("Observations and Excitations Parsed")


# assign basis functions to mesh TODO generalize
normals, v1s,v2s, areas = ep.Mesh.tri_basis_areas( mesh.vertices, mesh.tris )
basis = np.vstack(( v1s, v2s ))
normals = np.vstack(( normals, normals ))

# get integration pts and wts TODO generalize
centroids = ep.Mesh.get_centroids( mesh.vertices, mesh.tris )
int_pts = np.concatenate(( centroids, centroids ))
int_wts = np.concatenate(( areas, areas ))

# get cluster tree
min_block_size = user_inputs.get( "min_block_size", None )
if args.min_block_size is not None:
    min_block_size = args.min_block_size
# get center of each unknown TODO generalize (should use generic integrator with f(x) = x)
unk_centers = int_pts
root, sorted_inds = ep.hmath.clustering.get_cluster_tree( unk_centers, min_block_size )

# sort unknowns TODO generalize
basis = basis[sorted_inds]
normals = normals[sorted_inds]
int_pts = int_pts[sorted_inds]
int_wts = int_wts[sorted_inds]

# get appropriate Admissibility evaluator
admissibility_eval = ep.Inputs.get_admissibility( user_inputs )
if isinstance(admissibility_eval,ep.IPO.IPO_Admissibility):
    admissibility_eval.set_geometry(unk_centers,normals)

# get fillers TODO generalize
impedance_filler = ep.MOM.MFIEBasicMatrixFiller( k, basis, int_pts, int_wts, normals )
RHS_filler = ep.MOM.MFIEBasicRHSFiller( k, basis, int_pts, int_wts, normals, [excitations[ename] for ename in excitations] )

# get hMatrix
n_unks = len(basis)
M = ep.hmath.hMatrix( n_unks, n_unks, min_block_size )
ep.hmath.clustering.partition_matrix( M, root, root, admissibility_eval )
ep.hmath.fill( M, impedance_filler )

# fill RHS
nrhs = len(excitations)
B = ep.hmath.hMatrix( n_unks, nrhs, min_block_size )
B.insert_dense( B.root_node(), RHS_filler() )


ep.Logging.stdout("Impedance matrix and RHS constructed")


p = np.zeros( M.shape()[0], dtype = np.uint64 )
ep.hmath.GETRF( p, M )
ep.hmath.TRSM( "L", "L", p, M, B )
ep.hmath.TRSM( "L", "U", p, M, B )
sol = ep.hmath.todense( B )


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
    tmp_J = ( basis.T * sol[:,j] ).T
    tmp_J[sorted_inds,:] = tmp_J[:,:]
    J = tmp_J[:mesh.num_tris] + tmp_J[mesh.num_tris:]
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






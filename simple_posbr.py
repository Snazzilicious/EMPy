
import numpy as np

import os
import sys
empy_dir = os.path.sep.join( os.path.abspath(__file__).split(os.path.sep)[:-2] )
sys.path.insert( 0, empy_dir )

import EMPy as ep
import h5py


ep.Logging.stdout("Beginning PO-SBR")


cmdline = ep.Inputs.get_standard_arg_parser()
cmdline.add_argument('--max_bounce', type=int, help='Maximum number of ray bounces')
cmdline.add_argument('--ray_spacing', type=float, help='Distance between rays')
args = cmdline.parse_args()

input_filename = args.input
user_inputs = ep.Inputs.read_input_file( input_filename )

mesh_filename, freq, output = ep.Inputs.get_case_settings( user_inputs )
posbr_settings = user_inputs.get( "posbr_settings", {} )
default_settings = { "max_bounce" : 24, "ray_spacing" : 2e-2 }
for k in default_settings:
    if not k in posbr_settings:
        posbr_settings[k] = default_settings[k]


# load mesh
if args.mesh is not None:
    mesh_filename = args.mesh
mesh = ep.Mesh.load_by_extension( mesh_filename )
normals, v1s,v2s, areas = ep.Mesh.tri_basis_areas( mesh.vertices, mesh.tris )
centroids = ep.Mesh.get_centroids( mesh.vertices, mesh.tris )


ep.Logging.stdout("Mesh Loaded")


# Excitation params
if args.frequency is not None:
    freq = args.frequency
w = ep.EM.omega_from_Hz( freq )
k = ep.EM.k_from_omega( w )

observations = ep.Inputs.get_observations( user_inputs )

# Get unique excitations TODO group by ray paths
excitations={}
for obs_type in observations:
    for obs in observations[obs_type]:
        for exc in obs.get_excitations():
            excitations[ str(exc) ] = exc
nrhs = len(excitations)


# Setup output file for observables
if args.output is not None:
    output = args.output

from pathlib import Path
if output is None:
    output = "posbr_{0:s}_{1:.0f}Hz".format( Path(mesh_filename).stem, freq )

f = h5py.File( output+".h5", 'w' )

exc_to_obs={}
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
        
        for e in obs.get_excitations():
            ename = str(e)
            if ename in exc_to_obs:
                exc_to_obs[ename].append( ( obs, ffs ) )
            else:
                exc_to_obs[ename] = [( obs, ffs )]


ep.Logging.stdout("Observations and Excitations Parsed")


max_bounce_cnt = args.max_bounce if args.max_bounce is not None else posbr_settings["max_bounce"]
ray_spacing = args.ray_spacing if args.ray_spacing is not None else posbr_settings["ray_spacing"]
mesh_center = ( np.max(vertices,axis=0) + np.min(vertices,axis=0) )/2
mesh_diam = np.linalg.norm( np.max(vertices,axis=0) - np.min(vertices,axis=0) )
tracer = ep.POSBR.RayTracer( vertices, faces )
saved_currents={}
for ename in excitations:

    # Create initial rays
    ray_dirs, ray_orgs, ray_pols = excitations[ename].get_rays( mesh_center, mesh_diam, ray_spacing, k )

    # Shoot and bounce rays
    n_rays = len(ray_dirs)
    bounce_cnt = 0
    while bounce_cnt < max_bounce_cnt and n_rays > 0:
        # trace rays in queue to get collisions
        struck_face_inds = tracer.intersects_first( ray_orgs, ray_dirs )
        
        # preprocess hits 
        n_strikes = np.sum( struck_face_inds >= 0 )
        if n_strikes == 0:
            break
        p = np.argsort( struck_face_inds )[-n_strikes:]
        struck_face_inds = struck_face_inds[p]
        ray_orgs = ray_orgs[p,:]
        ray_dirs = ray_dirs[p,:]
        ray_pols = ray_pols[p,:]
        
        # gather normals
        struck_normals = normals[struck_face_inds,:]
        dir_dot_normal = np.vecdot( ray_dirs, struck_normals )
        
        # compute strike locations
        t_fars = np.vecdot( (centroids[struck_face_inds] - ray_orgs), struck_normals ) / dir_dot_normal
        ray_orgs = np.transpose( ray_orgs.T + t_fars * ray_dirs.T )
        
        # compute reflected direction
        ray_dirs = np.transpose( ray_dirs.T - 2 * dir_dot_normal * struck_normals.T )
        
        # compute polarization at strike point
        ray_pols = np.transpose( np.exp( -1j * k * t_fars ) * ray_pols.T )
        
        # compute currents
        J = 2 * np.cross( struck_normals, ray_pols )
        wts = ray_spacing**2 / np.abs( dir_dot_normal )
        
        # update any observations based on this excitation
        for obs,ffs in exc_to_obs[ename]:
            obs.update_observation( k, ename, J, ray_orgs, wts, fld_type="H", out=ffs )
        
        # compute reflected polarization
        ray_pols = np.transpose( np.cross( J, ray_dirs ).T / ( 2 * np.abs( dir_dot_normal ) ) )
        
        ray_orgs += 1e-3 * ray_dirs # XXX Prevents tracer from re-intersecting with origin face
        
        bounce_cnt += 1
        n_rays = len(ray_dirs)

f.close()


ep.Logging.stdout("Observations computed and saved")






    

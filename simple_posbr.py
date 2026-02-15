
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

# Get unique excitations TODO group by ray paths
excitations={}
for obs_type in observations:
	for obs in observations[obs_type]:
		for exc in obs.get_excitations():
			excitations[ str(exc) ] = exc
nrhs = len(excitations)


ep.Logging.stdout("Observations and Excitations Parsed")


max_bounce_cnt = args.max_bounce if args.max_bounce is not None else 24
ray_spacing = args.ray_spacing if args.ray_spacing is not None else 2e-2
mesh_center = ( np.max(vertices,axis=0) + np.min(vertices,axis=0) )/2
mesh_diam = np.linalg.norm( np.max(vertices,axis=0) - np.min(vertices,axis=0) )
tracer = ep.POSBR.RayTracer( vertices, faces )
saved_currents={}
for ename in excitations:

	# Create initial rays
	ray_dirs, ray_orgs, ray_pols = excitations[ename].get_rays( mesh_center, mesh_diam, ray_spacing, k )


	ep.Logging.stdout(f"Initial rays constructed for {ename}")


	# Shoot and bounce rays
	n_rays = len(ray_dirs)
	bounce_cnt = 0
	currents=[np.zeros((1,3),dtype=np.complex128)]
	current_pts=[np.zeros((1,3))]
	current_wts=[np.array([0.0])]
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
		currents.append( J.copy() )
		current_pts.append( ray_orgs.copy() )
		current_wts.append( ray_spacing**2 / np.abs( dir_dot_normal ) )
		
		# compute reflected polarization
		ray_pols = np.transpose( np.cross( J, ray_dirs ).T / ( 2 * np.abs( dir_dot_normal ) ) )
		
		ray_orgs += 1e-3 * ray_dirs # XXX Prevents tracer from re-intersecting with origin face
		
		bounce_cnt += 1
		n_rays = len(ray_dirs)


	J_final = np.vstack(currents)
	J_final_pts = np.vstack(current_pts)
	J_final_wts = np.concatenate(current_wts)
	saved_currents[ename] = ( J_final, J_final_pts, J_final_wts )


	ep.Logging.stdout(f"Solution computed for {ename}")


# Compute observables
if args.output is not None:
	output = args.output

from pathlib import Path
if output is None:
	output = "mfie_{0:s}_{1:.0f}Hz".format( Path(mesh_filename).stem, freq )

f = h5py.File( output+".h5", 'w' )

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
		
		J,pts,wts = saved_currents[str(exc)]
		if i % 2 == 0:
			tmp_ff_x[i//2,:] = ep.EM.H_farfield( obs_dir, k, J, pts, wts )
		else:
			tmp_ff_z[i//2,:] = ep.EM.H_farfield( obs_dir, k, J, pts, wts )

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
		
			J,pts,wts = saved_currents[str(exc)]

			for i, (obs_x_ang, obs_z_ang) in enumerate(bistatic.angles):
				obs_dir = ep.Geometry.x_angle_z_angle_to_dir( obs_x_ang, obs_z_ang )
				tmp_ffs[i,:] = ep.EM.H_farfield( obs_dir, k, J, pts, wts )
			
			ff_x, ff_z = ep.EM.projected_farfield( bistatic.angles, tmp_ffs )
			ffs[:,0 + 2*exc_i] = ff_x
			ffs[:,1 + 2*exc_i] = ff_z
	

f.close()


ep.Logging.stdout("Observations computed and saved")






	

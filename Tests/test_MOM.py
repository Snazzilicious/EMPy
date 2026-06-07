
import numpy as np

from .. import MOM
from .. import Mesh
from .. import EM
from .. import Inputs

def test_tri_quad_pts_wts():
	
	# load mesh
	mesh = Mesh.load_by_extension( "meshes/Cylinder.vtk" )
	normals, v1s,v2s, areas = Mesh.tri_basis_areas( mesh.vertices, mesh.tris )
	
	# get pts, wts
	pts,wts = MOM.get_quadrature_pts_wts( mesh.vertices, mesh.tris, order=2 )
	
	assert np.allclose( areas, np.sum(wts,axis=0) )
	
	# get displacement from pt0
	pt0s = mesh.vertices[mesh.tris[:,0]]
	pt1s = mesh.vertices[mesh.tris[:,1]]
	pt2s = mesh.vertices[mesh.tris[:,2]]
	V01s = pt1s - pt0s
	V02s = pt2s - pt0s
	V12s = pt2s - pt1s
	for pt_i in range(pts.shape[0]):
		ds = pts[pt_i,:,:] - pt0s
		
		# ensure displacement has no normal component
		assert np.allclose( np.vecdot( normals, ds ), 0.0 )
	
		# ensure angle between d and v1 less than between v2 and v1
		cross1 = np.cross( V01s, ds )
		cross2 = np.cross( ds, V02s )
		assert np.all( np.vecdot( cross1, normals ) > 0.0 )
		assert np.all( np.vecdot( cross2, normals ) > 0.0 )
		
		# repeat with displacment from pt1
		ds = pts[pt_i,:,:] - pt1s
		cross1 = np.cross( V12s, ds )
		assert np.all( np.vecdot( cross1, normals ) > 0.0 )
	


def test_RWG():
	
	# load mesh
	mesh = Mesh.load_by_extension( "meshes/Cylinder.vtk" )
	
	face_inds, origin_cols = MOM.assign_rwgs( mesh.tris )
	origins, areas, edge_lengths, plus_minus = MOM.get_rwg_parameters( mesh.vertices, mesh.tris, face_inds, origin_cols )
	
	normals, v1s,v2s, areas_tru = Mesh.tri_basis_areas( mesh.vertices, mesh.tris )
	centroids = Mesh.get_centroids( mesh.vertices, mesh.tris )
	normals = normals[face_inds]
	v1s = v1s[face_inds]
	v2s = v2s[face_inds]
	areas_tru = areas_tru[face_inds]
	centroids = centroids[face_inds]
	
	assert np.allclose( areas, areas_tru )
	
	vals, divs = MOM.RWG( centroids, origins, areas, edge_lengths, plus_minus, compute_divergence=True )
	
	# Ensure in the plane of the face
	cross1 = np.cross( vals, v1s )
	cross2 = np.cross( normals, cross1 )
	assert np.allclose( np.linalg.norm( cross2, axis=1 ), 0.0 )
	
	# test convergence against FD
	tol=1e-4
	pts_plus1 = centroids + tol*v1s
	pts_plus2 = centroids + tol*v2s
	pts_minus1 = centroids - tol*v1s
	pts_minus2 = centroids - tol*v2s
	
	vals_plus1 = MOM.RWG( pts_plus1, origins, areas, edge_lengths, plus_minus )
	vals_plus2 = MOM.RWG( pts_plus2, origins, areas, edge_lengths, plus_minus )
	vals_minus1 = MOM.RWG( pts_minus1, origins, areas, edge_lengths, plus_minus )
	vals_minus2 = MOM.RWG( pts_minus2, origins, areas, edge_lengths, plus_minus )
	
	diff1 = np.vecdot( vals_plus1-vals_minus1, v1s ) / (2*tol)
	diff2 = np.vecdot( vals_plus2-vals_minus2, v2s ) / (2*tol)
	
	assert np.allclose( divs, diff1+diff2 )
	
	
	# test case of known values
	vertices = np.vstack([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.],[1.,1.,0.]])
	tris = np.vstack([[0,1,2],[3,2,1]])
	face_inds = np.array([0,1])
	origin_cols = np.array([0,0])
	X = np.vstack([[0.3,0.3,0.0],[0.9,0.6,0.0]])
	plus_minus = np.array([1.0,-1.0])
	
	tru = np.vstack([[0.3*np.sqrt(2.0),0.3*np.sqrt(2.0),0.0],[0.1*np.sqrt(2.0),0.4*np.sqrt(2.0),0.0]])
	
	origins, areas, edge_lengths, plus_minus = MOM.get_rwg_parameters( vertices, tris, face_inds, origin_cols )
	vals = MOM.RWG( X, origins, areas, edge_lengths, plus_minus )
	
	assert np.allclose( tru, vals )


def test_MFIEBasicMatrixFiller():

	# load test mesh
	mesh = Mesh.load_by_extension( "meshes/Cylinder.vtk" )
	normals, v1s,v2s, areas = Mesh.tri_basis_areas( mesh.vertices, mesh.tris )
	centroids = Mesh.get_centroids( mesh.vertices, mesh.tris )
	n_faces = mesh.num_tris

	# set frequency
	freq = 400e6
	w = EM.omega_from_Hz( freq )
	k = EM.k_from_omega( w )

	# fill the old fashion way
	M = np.identity( 2*n_faces, dtype=np.complex128 )
	for i in range(n_faces):
		test_centroid = centroids[i].copy()
		centroids[i] += 1 # to avoid divide by zero
		_, dG = EM.Helmholtz_G( test_centroid, centroids, k, compute_dG=True )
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

	# create filler object
	basis = np.vstack(( v1s, v2s ))
	normals = np.vstack(( normals, normals ))
	int_pts = np.concatenate(( centroids, centroids ))
	int_wts = np.concatenate(( areas, areas ))
	filler = MOM.MFIEBasicMatrixFiller( k, basis, int_pts, int_wts, normals )

	# Test that whole matrix fills correctly
	filled_M = filler.evaluate()
	assert np.allclose( M, filled_M )

	# test a couple slices match the old fashion fill
	row_begin = 17
	row_end = 23
	col_begin = 13
	col_end = 19
	
	filler_slice = filler[row_begin:row_end,col_begin:col_end]
	filled_M_slice = filler_slice.evaluate()
	assert np.allclose( M[row_begin:row_end,col_begin:col_end], filled_M_slice )
	
	row_begin = 52
	row_end = 59
	col_begin = 27
	col_end = 32
	
	filler_slice = filler[row_begin:row_end,col_begin:col_end]
	filled_M_slice = filler_slice.evaluate()
	assert np.allclose( M[row_begin:row_end,col_begin:col_end], filled_M_slice )


def test_MFIEBasicRHSFiller():

	# load test mesh
	mesh = Mesh.load_by_extension( "meshes/Cylinder.vtk" )
	normals, v1s,v2s, areas = Mesh.tri_basis_areas( mesh.vertices, mesh.tris )
	centroids = Mesh.get_centroids( mesh.vertices, mesh.tris )
	n_faces = mesh.num_tris

	# set frequency
	freq = 400e6
	w = EM.omega_from_Hz( freq )
	k = EM.k_from_omega( w )

	# create excitations
	excitations = [
		Inputs.PlanewaveDescriptor( 0.0, np.pi/4, 0.0, 1.0 ),
		Inputs.PlanewaveDescriptor( np.pi/2, np.pi/2, 1.0, 0.0 ),
		Inputs.PlanewaveDescriptor( np.pi/4, 0.0, 1.0, 0.0 ),
		Inputs.PlanewaveDescriptor( 0.0, np.pi/2, 0.0, 1.0 ),
		Inputs.PlanewaveDescriptor( np.pi/2, 0.0, 1.0, 0.0 ),
		Inputs.PlanewaveDescriptor( np.pi/4, np.pi/4, 1.0, 0.0 ),
		Inputs.PlanewaveDescriptor( np.pi/2, np.pi/4, 0.0, 1.0 ),
		Inputs.PlanewaveDescriptor( np.pi/4, np.pi/2, 1.0, 0.0 ),
		Inputs.PlanewaveDescriptor( np.pi/2, np.pi/2, 1.0, 1.0 )
	]
	nrhs = len(excitations)

	# fill the old fashion way
	B = np.zeros( (2*n_faces,nrhs), dtype=np.complex128 )
	for j,exc in enumerate(excitations):
		n_cross_H = np.cross( normals, exc( centroids, k ) )
		
		B[:n_faces,j] = 2 * np.vecdot( v1s, n_cross_H )
		B[n_faces:,j] = 2 * np.vecdot( v2s, n_cross_H )

	# create filler object
	basis = np.vstack(( v1s, v2s ))
	normals = np.vstack(( normals, normals ))
	int_pts = np.concatenate(( centroids, centroids ))
	int_wts = np.concatenate(( areas, areas ))
	filler = MOM.MFIEBasicRHSFiller( k, basis, int_pts, int_wts, normals, excitations )

	# Test that whole matrix fills correctly
	filled_B = filler.evaluate()
	assert np.allclose( B, filled_B )

	# test a couple slices match the old fashion fill
	row_begin = 17
	row_end = 23
	col_begin = 3
	col_end = 7
	
	filler_slice = filler[row_begin:row_end,col_begin:col_end]
	filled_B_slice = filler_slice.evaluate()
	assert np.allclose( B[row_begin:row_end,col_begin:col_end], filled_B_slice )
	
	row_begin = 0
	row_end = n_faces
	col_begin = 0
	col_end = nrhs
	
	filler_slice = filler[:row_end,:col_end]
	filled_B_slice = filler_slice.evaluate()
	assert np.allclose( B[row_begin:row_end,col_begin:col_end], filled_B_slice )
	














	

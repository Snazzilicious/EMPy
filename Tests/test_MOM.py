
import numpy as np

from .. import MOM
from .. import Mesh

def test_tri_quad_pts_wts():
	
	# load mesh
	vertices, faces, groups, gnames = Mesh.load_by_extension( "meshes/Cylinder.vtk" )
	normals, v1s,v2s, areas = Mesh.local_basis_areas( vertices, faces )
	
	# get pts, wts
	pts,wts = MOM.get_quadrature_pts_wts( vertices, faces, order=2 )
	
	assert np.allclose( areas, np.sum(wts,axis=0) )
	
	# get displacement from pt0
	pt0s = vertices[faces[:,0]]
	pt1s = vertices[faces[:,1]]
	pt2s = vertices[faces[:,2]]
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
	vertices, faces, groups, gnames = Mesh.load_by_extension( "meshes/Cylinder.vtk" )
	
	face_inds, origin_cols = MOM.assign_rwgs( faces )
	origins, areas, edge_lengths = MOM.get_rwg_parameters( vertices, faces, face_inds, origin_cols )
	n_unk = len(face_inds)//2
	plus_minus = np.ones( (2,n_unk) )
	plus_minus[1,:] = -1
	plus_minus = plus_minus.reshape(-1)
	
	normals, v1s,v2s, areas_tru = Mesh.local_basis_areas( vertices, faces )
	centroids = Mesh.get_centroids( vertices, faces )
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
	faces = np.vstack([[0,1,2],[3,2,1]])
	face_inds = np.array([0,1])
	origin_cols = np.array([0,0])
	X = np.vstack([[0.3,0.3,0.0],[0.9,0.6,0.0]])
	plus_minus = np.array([1.0,-1.0])
	
	tru = np.vstack([[0.3*np.sqrt(2.0),0.3*np.sqrt(2.0),0.0],[0.1*np.sqrt(2.0),0.4*np.sqrt(2.0),0.0]])
	
	origins, areas, edge_lengths = MOM.get_rwg_parameters( vertices, faces, face_inds, origin_cols )
	vals = MOM.RWG( X, origins, areas, edge_lengths, plus_minus )
	
	assert np.allclose( tru, vals )






















	

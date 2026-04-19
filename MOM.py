
import numpy as np
from scipy.linalg import lstsq

from . import Mesh

def get_quadrature_pts_wts( vertices, faces, order=3, areas=None ):
	"""Provides the evaluation points and summation weights for numerial integration over each mesh face.
	I = sum_i sum_j f( pts[i,j,:] ) * wts[i,j]
	
	Arguments
		vertices : ndarray of floats with shape ( num_vertices, 3 )
			The xyz coordinates in space of the nodes in the mesh
		faces : ndarray of integers with shape ( num_faces, 3 )
			The indices of mesh vertices defining each triangle in the mesh.
		order : int, optional, default=3
			The order of accuracy for gauss-legendre quadrature.
		areas : ndarray of floats of length num_faces, optional
			The area of each face. Is computed if not provided.
	
	Returns
		pts : ndarray floats of shape ( num_pts, num_faces, 3 )
			The points at which to evaluate a function on the faces for numerical integration.
			The number of points per face is determined by the 'order' argument.
		wts : ndarray floats of shape ( num_pts, num_faces )
			The weights to apply when summing function evaluations.
	"""
	
	# get quadrature points and weights on triangle defined by (0,0), (1,1), (1,-1)
	gl_pts, gl_wts = np.polynomial.legendre.leggauss(order)

	x,y = np.meshgrid( gl_pts, gl_pts )
	x = (x+1)/2
	y *= x
	ref_pts = np.column_stack(( x.reshape(-1), y.reshape(-1) ))

	wts_x, wts_y = np.meshgrid( gl_wts, gl_wts )
	wts_x /= 2
	wts_y *= x
	ref_wts = ( wts_x * wts_y ).reshape(-1)
	
	# Map reference triangle to mesh triangles
	# compute mapping via least squares u = xA+c
	A = np.array([ [0.0,0.0,1.0], [1.0,1.0,1.0], [1.0,-1.0,1.0] ])
	n_faces = len(faces)
	tri_verts = np.zeros((n_faces,3,3)) # face, vert, xyz
	for i in range(3):
		tri_verts[:,i,:] = vertices[faces[:,i]]
	
	coefs,_,_,_ = lstsq( A, tri_verts )
	As = coefs[:,:2,:]
	cs = coefs[:,2,:]
	
	# use mapping to compute eval points for each mesh triangle
	n_pts = len(ref_wts)
	pts = np.zeros(( n_pts, n_faces, 3 ))
	for i in range(n_pts):
		np.vecmat( ref_pts[i,:], As, out=pts[i] )
		pts[i,:,:] += cs
	
	if areas is None:
		_,_,_,areas = Mesh.local_basis_areas( vertices, faces )
	wts = np.outer( ref_wts, areas )
	
	return pts,wts




def assign_rwgs( faces ):
	"""Maps RWG basis functions to a mesh of triangles.
	
	Arguments
		faces : ndarray of integers with shape ( num_faces, 3 )
			The indices of mesh vertices defining each triangle in the mesh.
	
	Returns
		face_inds : ndarray of int of length ( 2*num_rwg )
			face_inds[i] and face_inds[i+num_rwg] are the indices of the two faces over which RWG 'i' is defined.
			The number of RWGs is determined by the number of edges in the mesh.
		origin_cols : ndarray of int of length ( 2*num_rwg )
			The index of the face vertex which is the origin of the RWG over that face.
			That is origin[i,:] = vertices[ faces[ face_inds[i], origin_cols[i] ], : ]
	"""
	edge_map = Mesh.get_edges( faces )
	n_unk = len(edge_map)
	
	face_inds = np.column_stack([ edge_map[e] for e in edge_map ]).reshape(2*n_unk)
	
	origin_cols=[]
	for i,e in zip(face_inds[:n_unk],edge_map):
		origin_cols.append( np.where( np.logical_and( faces[i,:] != e[0], faces[i,:] != e[1] ) )[0][0] )
	for i,e in zip(face_inds[n_unk:],edge_map):
		origin_cols.append( np.where( np.logical_and( faces[i,:] != e[0], faces[i,:] != e[1] ) )[0][0] )
	origin_cols = np.array(origin_cols)
	
	return face_inds, origin_cols


def get_rwg_parameters( vertices, faces, face_inds, origin_cols ):
	"""Gets additional parameters needed to evaluate RWG basis functions defined on a mesh.
	
	Arguments
		vertices : ndarray of floats with shape ( num_vertices, 3 )
			The xyz coordinates in space of the nodes in the mesh
		faces : ndarray of integers with shape ( num_faces, 3 )
			The indices of mesh vertices defining each triangle in the mesh.
		face_inds : ndarray of int of shape ( num_rwg, 2 )
			face_inds[i,:] is the indices of the two faces over which RWG 'i' is defined.
			The number of RWGs is determined by the number of edges in the mesh.
		origin_cols : ndarray of int of shape ( num_rwg, 2 )
			The index of the face vertex which is the origin of the RWG over that face.
			That is origin[i,j,:] = faces[ face_inds[i,j], origin_cols[i,j] ].
	
	Returns
		origins : ndarray of floats of shape ( 2*num_rwg, 3 )
			The origin for the face on which the RWG is evaluated.
		areas : ndarray of floats of length ( 2*num_rwg )
			The area of each face.
		edge_lengths : ndarray of floats of length ( 2*num_rwg )
			The length of the edge shared by the two faces over which the RWG is defined.
		plus_minus : ndarray of floats from {+1,-1} of length ( num_pts )
			Indicates whether the RWG vector is point away from (+) or towards (-) the origin of the face.
	"""
	rwg_faces = np.column_stack([ faces[ face_inds, (origin_cols+i)%3 ] for i in range(3) ])
	
	origins = vertices[rwg_faces[:,0]]
	
	_,_,_, areas = Mesh.local_basis_areas( vertices, rwg_faces )
	
	edge_lengths = np.linalg.norm( vertices[ rwg_faces[:,1] ] - vertices[ rwg_faces[:,2] ], axis=1 )
	
	n_unk = len(face_inds)//2
	plus_minus = np.ones( (2,n_unk) )
	plus_minus[1,:] = -1
	plus_minus = plus_minus.reshape(-1)
	
	return origins, areas, edge_lengths, plus_minus
	
	
def RWG( x, origins, areas, edge_lengths, plus_minus, compute_divergence=False ):
	"""Evaluates RWG basis functions at given points.
	
	Arguments
		x : ndarray of floats of shape ( num_pts, 3 )
			The points at which to evaluate.
		origins : ndarray of floats of shape ( num_pts, 3 )
			The origin for the face on which the RWG is evaluated at each point in x.
		areas : ndarray of floats of length ( num_pts )
			The area of each face.
		edge_lengths : ndarray of floats of length ( num_pts )
			The length of the edge shared by the two faces over which the RWG is defined.
		plus_minus : ndarray of floats from {+1,-1} of length ( num_pts )
			Indicates whether the RWG vector is point away from (+) or towards (-) the origin of the face.
		compute_divergence : bool, optional, default=False
			Whether to compute the divergence of the RWG in addition to its value.
	
	Returns
		rwg : ndarray of floats of shape ( num_pts, 3 )
			The result of evaluating the RWG(s) at each point in x.
		div : ndarray of floats of length ( num_pts )
			The divergence of the RWG(s) at each point in x.
	"""
	rwg = plus_minus * edge_lengths * ( x-origins ).T / (2 * areas)
	if compute_divergence:
		div = plus_minus * edge_lengths / areas
		return rwg.T, div
	else:
		return rwg.T



























	

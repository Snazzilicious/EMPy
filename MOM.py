
import numpy as np
from scipy.linalg import lstsq

from . import Mesh

def get_quadrature_pts_wts( vertices, faces, order=3, areas=None ):
	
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



def RWG( x, origins, areas, edge_lengths, plus_minus, compute_divergence=False ):
	rwg = plus_minus * edge_lengths * ( x-origins ).T / (2 * areas)
	if compute_divergence:
		div = plus_minus * edge_lengths / areas
		return rwg.T, div
	else:
		return rwg


def get_rwg_parameters( vertices, rwg_faces ):
	
	origins = vertices[rwg_faces[:,0]]
	
	_,_,_, areas = Mesh.local_basis_areas( vertices, rwg_faces )
	
	edge_lengths = np.linalg.norm( vertices[ rwg_faces[:,1] ] - vertices[ rwg_faces[:,2] ], axis=1 )
	
	return origins, areas, edge_lengths
	

def assign_rwgs( vertices, faces ):
	edge_map = Mesh.get_edges( faces )
	n_unk = len(edge_map)
	rwg_faces = np.zeros( (2,n_unk,3), dtype=faces.dtype )
	for i_face in range(2):
		for i_unk,e in enumerate(edge_map):
			face = faces[ e[i_face] ]
			
			org_vert_ind = np.setdiff1d( face, e )[0]
			i_org = np.where( face == org_vert_ind )[0][0]
			
			for i in range(3):
				rwg_faces[i_face,i_unk,i] = face[ (i_org+i)%3 ]
	
	return rwg_faces.reshape((2*n_unk,3))
	
	




























	

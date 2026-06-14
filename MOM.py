
import numpy as np
from scipy.linalg import lstsq

from . import Mesh
from . import EM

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
        _,_,_,areas = Mesh.tri_basis_areas( vertices, faces )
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
    
    _,_,_, areas = Mesh.tri_basis_areas( vertices, rwg_faces )
    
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



# TODO
# Algorithm for filling a subset of the impedance matrix
#    integrate green's function
#    identify when domains overlap
# Optional: Algorithm for filling a stiffness matrix

class BasisOnMesh :
    
    def __init__( self, basis_inds, subfunc_inds, element_inds, subfuncs ):
        
        # TODO validate inputs
        # basis_inds cover 0-n_basis
        # sub_func_inds are unique and cover 0-n_subfuncs
        # element_inds cover 0-n_elements
        
        # get basis function -> subfunctions map
        self.basis_to_func = coo_matrix(( np.ones(self.n_subfuncs), (basis_inds, subfunc_inds) )).tocsr()
        
        # get mesh element -> subfunctions map
        self.element_to_func = coo_matrix(( np.ones(self.n_subfuncs), (element_inds, subfunc_inds) )).tocsr()
        
        self.funcs = subfuncs
        
        
    @property
    def n_basis(self):
        return self.basis_to_func.shape[0]
    
    @property
    def n_elements(self):
        return self.element_to_func.shape[0]
    
    
    def __getitem__( self, k ):
        # TODO to slice, slice csr maps, need to gather funcs, then remap
        pass

    def evaluate_on_mesh( self, pts, coefs ):
        
        p = np.argsort( self.element_to_func.indices )
        element_inds = np.repeat( np.arange(self.n_elements), np.diff(self.element_to_func.indptr) )
        element_inds = element_inds[p]
        scattered_pts = pts[ element_inds ]
        
        p = np.argsort( self.basis_to_func.indices )
        basis_inds = np.repeat( np.arange(self.n_basis), np.diff(self.basis_to_func.indptr) )
        basis_inds = basis_inds[p]
        scattered_coefs = coefs[ basis_inds ]
        
        tmp_result = ( scattered_coefs * self.funcs( scattered_pts ).T ).T
        
        result = self.element_to_func @ tmp_result
        
        return result
    
    
    
    def integrate_bases( self, pts, wts, f ):
        
        p = np.argsort( self.basis_to_func.indices )
        basis_inds = np.repeat( np.arange(self.n_basis), np.diff(self.basis_to_func.indptr) )
        basis_inds = basis_inds[p]
        
        result = None
        for pt_i in range(pts.shape[0]):
            scattered_pts = pts[ pt_i, basis_inds, : ]
            scattered_wts = wts[ pt_i, basis_inds ]
            
            if result is None:
                result = scattered_wts * f( scattered_pts, self.funcs( scattered_pts ) )
            else:
                result += scattered_wts * f( scattered_pts, self.funcs( scattered_pts ) )
        
        result = self.basis_to_func @ result.T
        
        return result.T





def get_limits( s, n ):
    
    if not isinstance( s, slice ):
        raise TypeError("Filler objects can only be indexed with slices (':')")
    
    if s.start is not None and not -int(n) <= s.start < n :
        raise ValueError(f"Start index {s.start} is out of bounds for axis with size {n}")
    if s.stop is not None and not -int(n) < s.stop <= n :
        raise ValueError(f"End index {s.stop} is out of bounds for axis with size {n}")
    
    begin, end, stride = s.indices(n)
    
    if stride != 1 :
        raise ValueError("Filler objects do not support strided slices")
    if begin >= end :
        raise ValueError(f"Slice limits out of order {begin}:{end}")
    
    return begin,end
    
def parse_slice_key( key, nrows, ncols ):
    if len(key) != 2:
        raise ValueError(f"Incorrect number of indices for matrix: {len(key)} were indexed.")
    
    row_begin, row_end = get_limits( key[0], nrows )
    col_begin, col_end = get_limits( key[1], ncols )
    
    return row_begin, row_end, col_begin, col_end

from numba import njit, prange

@njit(parallel=True)
def fast_fill( row_begin, row_end, col_begin, col_end, k, basis, pts, wts, normals, out ):
    
    nrows = row_end-row_begin
    ncols = col_end-col_begin
    
    for i in prange(nrows*ncols):
        local_i = i // ncols
        local_j = i % ncols
        
        global_i = local_i + row_begin
        global_j = local_j + col_begin
            
        if global_i == global_j :
            
            out[local_i,local_j] = 1.0
        
        elif np.linalg.norm( pts[global_i] - pts[global_j] ) < 1e-16:
            
            out[local_i,local_j] = 0.0
        
        else:

            r = pts[global_i] - pts[global_j]
            R = np.linalg.norm( r )
            G = -np.exp( -1j*k*R ) / ( 4*np.pi * R )
            
            R_inv = R**(-1)
            dR = R_inv * r
            P = -1j*k - R_inv
            dG = G * P * dR
            
            src = np.cross( basis[global_j], dG ) * wts[global_j]
            BCs = np.cross( normals[global_i], src )
            basis_cmplx = basis[global_i].astype( np.complex128 )
            out[local_i,local_j] = -2 * np.dot( basis_cmplx, BCs )
        
    return out

class MFIEBasicMatrixFiller :
    def __init__( self, k, basis, pts, wts, normals ):
        self.k = k
        self.pts = pts
        self.basis = basis
        self.wts = wts
        self.normals = normals
        
        self._row_begin = 0
        self._row_end = len(pts)
        self._col_begin = 0
        self._col_end = len(pts)
    
    def __call__( self, out=None ):
        
        if out is None:
            out = np.zeros( self.shape, dtype=self.dtype )
        
        fast_fill( self._row_begin, self._row_end, self._col_begin, self._col_end, self.k, self.basis, self.pts, self.wts, self.normals, out )
        
        return out
    
    @property
    def shape( self ):
        return ( self._row_end-self._row_begin, self._col_end-self._col_begin )
    
    @property
    def dtype( self ):
        return np.complex128
    
    def slice( self, row_begin, row_end, col_begin, col_end ):
        
        new_filler = MFIEBasicMatrixFiller( self.k, self.basis, self.pts, self.wts, self.normals )
        
        new_filler._row_begin = self._row_begin + row_begin
        new_filler._row_end = self._row_begin + row_end
        new_filler._col_begin = self._col_begin + col_begin
        new_filler._col_end = self._col_begin + col_end
        
        return new_filler
    
    def __getitem__( self, key ):
        (nr,nc) = self.shape
        row_begin, row_end, col_begin, col_end = parse_slice_key( key, nr, nc )
        return self.slice( row_begin, row_end, col_begin, col_end )




class MFIEBasicRHSFiller :
    def __init__( self, k, basis, pts, wts, normals, excitations ):
        self.k = k
        self.pts = pts
        self.basis = basis
        self.wts = wts
        self.normals = normals
        self.excitations = excitations
        
        self._row_begin = 0
        self._row_end = len(pts)
        self._col_begin = 0
        self._col_end = len(excitations)
    
    def __call__( self, out=None ):
        
        if out is None:
            out = np.zeros( self.shape, dtype=self.dtype )
        
        for local_j,global_j in enumerate(range(self._col_begin,self._col_end)):
            
            n = self.normals[self._row_begin:self._row_end]
            H = self.excitations[global_j]( self.pts[self._row_begin:self._row_end], self.k )
            n_cross_H = np.cross( n, H )
            fld = 2 * np.vecdot( self.basis[self._row_begin:self._row_end], n_cross_H )
            
            out[:,local_j] = fld
        
        return out
    
    @property
    def shape( self ):
        return ( self._row_end-self._row_begin, self._col_end-self._col_begin )
    
    @property
    def dtype( self ):
        return np.complex128
    
    def slice( self, row_begin, row_end, col_begin, col_end ):
        
        new_filler = MFIEBasicRHSFiller( self.k, self.basis, self.pts, self.wts, self.normals, self.excitations )
        
        new_filler._row_begin = self._row_begin + row_begin
        new_filler._row_end = self._row_begin + row_end
        new_filler._col_begin = self._col_begin + col_begin
        new_filler._col_end = self._col_begin + col_end
        
        return new_filler
    
    def __getitem__( self, key ):
        (nr,nc) = self.shape
        row_begin, row_end, col_begin, col_end = parse_slice_key( key, nr, nc )
        return self.slice( row_begin, row_end, col_begin, col_end )















    

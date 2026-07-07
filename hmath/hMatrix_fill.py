import numpy as np
from . import hMatrix
from .hMatrixBase import parse_slice_key


class NumpyWrapper :
    def __init__( self, target, row_begin=0, row_end=None, col_begin=0, col_end=None ):
        self._parent = target
        self._row_begin = row_begin
        self._row_end = row_end if row_end is not None else target.shape[0]
        self._col_begin = col_begin
        self._col_end = col_end if col_end is not None else target.shape[1]
    
    @property
    def shape( self ):
        return ( self._row_end-self._row_begin, self._col_end-self._col_begin )
    
    def slice( self, row_begin, row_end, col_begin, col_end ):
        row_begin += self._row_begin
        row_end += self._row_begin
        col_begin += self._col_begin
        col_end += self._col_begin
        return NumpyWrapper( self._parent, row_begin, row_end, col_begin, col_end )
    
    def __getitem__( self, key ):
        (nr,nc) = self.shape
        row_begin, row_end, col_begin, col_end = parse_slice_key( key, nr, nc )
        return self.slice( row_begin, row_end, col_begin, col_end )
    
    def __call__( self ):
        return self._parent[ self._row_begin:self._row_end, self._col_begin:self._col_end ].copy()




def rSVD( L, R, max_rank=None, tol=1e-5 ):

    if max_rank is None:
        max_rank = L.shape[1]
    
    QL, RL = np.linalg.qr( L, mode="reduced" )
    QR, RR = np.linalg.qr( R.T, mode="reduced" )
    
    C = RL @ RR.T
    u,s,vh = np.linalg.svd( C )
    
    new_rank = len(s)
    new_rank -= np.searchsorted( s, tol, sorter=np.arange(len(s))[::-1], side="left" )
    new_rank = max( new_rank, 1 )
    new_rank = min( new_rank, max_rank )
    
    newL = QL @ ( u[:,:new_rank] * s[:new_rank] )
    newR = vh[:new_rank,:] @ QR.T
    
    return newL, newR



def find_pivot_candidate( array, excluded_set ):
    abs_array = np.abs(array)
    sorted_inds = np.argsort( abs_array )
    cand = -1
    max_val = -1.0
    for j in sorted_inds[::-1]:
        if j not in excluded_set:
            max_val = abs_array[j]
            cand = j
            break
            
    return cand, max_val
    

def fill_ACA( A, max_rank=None, tol=1e-5 ):
    nrows,ncols = A.shape
    
    if max_rank is None:
        max_rank = nrows*ncols // (nrows+ncols)
    max_rank = min( max_rank, min( nrows, ncols ) )
    
    # ACA+ algorithm
    used_rows = set()
    used_cols = set()
    
    L = None
    R = None
    
    i_ref = None
    j_ref = None
    
    norm_A_sq = 0.0
    
    for r in range(max_rank):
        found_pivot = False
        max_attempts = min(100, min(nrows - len(used_rows), ncols - len(used_cols)))
        if max_attempts <= 0:
            break
            
        for attempt in range(max_attempts):
            # Ensure reference indices are valid, within range, and not already used as pivots
            if i_ref is None or i_ref in used_rows:
                unused_rows = [i for i in range(nrows) if i not in used_rows]
                if not unused_rows:
                    break
                i_ref = int(np.random.choice(unused_rows))
                # Compute residual of reference row i_ref
                row_res = A[i_ref : i_ref + 1, :]().reshape(-1)
                if L is not None:
                    row_res -= L[i_ref, :] @ R
            else:
                # Update residual of reference row i_ref
                row_res -= L[i_ref, -1] * R[-1,:]
                
            if j_ref is None or j_ref in used_cols:
                unused_cols = [j for j in range(ncols) if j not in used_cols]
                if not unused_cols:
                    break
                j_ref = int(np.random.choice(unused_cols))
                # Compute residual of reference column j_ref
                col_res = A[:, j_ref : j_ref + 1]().reshape(-1)
                if L is not None:
                    col_res -= L @ R[:, j_ref]
            else:
                # Update residual of reference column j_ref
                col_res -= L[:,-1] * R[-1, j_ref]
                
            # Find candidate columns in the reference row (excluding already used columns)
            col_cand, max_val_row = find_pivot_candidate( row_res, used_cols )
            # Find candidate rows in the reference column (excluding already used rows)
            row_cand, max_val_col = find_pivot_candidate( col_res, used_rows )
                        
            if col_cand == -1 or row_cand == -1:
                break
                
            # Compare to choose the pivot
            if max_val_row >= max_val_col:
                row_ind = i_ref
                col_ind = col_cand
                pivot_val = row_res[col_ind]
            else:
                row_ind = row_cand
                col_ind = j_ref
                pivot_val = col_res[row_ind]
                
            # Check if pivot is non-zero (non-trivial)
            if abs(pivot_val) > 1e-15:
                found_pivot = True
                break
            else:
                # This reference row/column yields a tiny pivot, discard them and pick new ones
                used_rows.add(i_ref)
                used_cols.add(j_ref)
                i_ref = None
                j_ref = None
                
        if not found_pivot:
            break
            
        # Evaluate the full row and col for the chosen pivot
        if row_ind == i_ref:
            row = row_res
            i_ref = None # If we used the reference row, we need a new reference row.
        else:
            row = A[row_ind : row_ind + 1, :]().reshape(-1)
            if L is not None:
                row -= L[row_ind, :] @ R
                
        if col_ind == j_ref:
            col = col_res
            j_ref = None # If we used the reference column, we need a new reference column.
        else:
            col = A[:, col_ind : col_ind + 1]().reshape(-1)
            if L is not None:
                col -= L @ R[:, col_ind]
                
        # Mark chosen pivot row & col as used
        used_rows.add(row_ind)
        used_cols.add(col_ind)
        
        # Form the rank-1 update vectors
        u = col / pivot_val
        v = row
        
        # Stacking L and R
        if L is None:
            L = u[:, np.newaxis]
            R = v[np.newaxis, :]
        else:
            L = np.column_stack((L, u))
            R = np.vstack((R, v))
            
        # Update the approximation Frobenius norm squared
        update_norm = np.linalg.norm(u) * np.linalg.norm(v)
        cross_term = 0.0
        if L.shape[1] > 1 :
            dot_u = np.vecmat( u, L[:,:-1] ).conjugate()
            dot_v = np.vecmat( v, R[:-1,:].T ).conjugate()
            cross_term = np.real( np.dot( dot_u, dot_v ) )
            
        norm_A_sq += update_norm**2 + 2.0 * cross_term
        
        # Convergence check
        if update_norm < tol * np.sqrt(norm_A_sq) or update_norm < tol:
            break
            
    # Compress as much as possible
    if L is None or R is None:
        dtype = getattr(A, 'dtype', np.complex128)
        L = np.zeros((nrows, 1), dtype=dtype)
        R = np.zeros((1, ncols), dtype=dtype)
    else:
        L,R = rSVD( L, R, None, tol )
    
    return L,R




def Leaf_fill( A, F, tol=1e-5, max_rank=None ):
    if A.block_type() == "Dense" :
        D = F()
        A.get_parent().insert_dense( D )
        return np.prod(D.shape)
    elif A.block_type() == "LowRank" :
        L, R = fill_ACA( F, tol=tol, max_rank=max_rank )
        A.get_parent().insert_lowrank( L, R )
        return np.prod(L.shape)+np.prod(R.shape)
    else:
        raise AssertionError("Non-leaf block passed to leaf fill")


def queue_H_fill( A, F ):
    row_bounds = A.get_row_bounds()
    col_bounds = A.get_col_bounds()
    
    jobs=[]
    for row_begin,row_end in zip(row_bounds[:-1],row_bounds[1:]):
        for col_begin,col_end in zip(col_bounds[:-1],col_bounds[1:]):
            a = A[ row_begin:row_end, col_begin:col_end ]
            f = F[ row_begin:row_end, col_begin:col_end ]
            
            jobs.append(( a,f ))
    
    return jobs


def hMatrixFill( A, F, tol=1e-5, max_rank=None ):
    
    A = A[:,:]
    (nrows,ncols) = A.shape
    F = F[:nrows,:ncols]

    n_elem = 0
    
    job_stack = [( A, F )]
    while len(job_stack) > 0 :

        a,f = job_stack.pop(0)
        if a.shape != f.shape:
            raise AssertionError(f"Incompatible matrix dimensions: {a.shape}, {f.shape}")
        
        type_a = a.block_type()
        
        # Trivial case
        if type_a == "Zero" :
            continue
        
        # Base case
        elif type_a != "H" :
            n_elem += Leaf_fill( a, f )

        # General case
        else :
            job_stack[0:0] = queue_H_fill( a, f )
    
    print(f"H Matrix compression: {100.0-100.0*(n_elem / (nrows*ncols)):.2f} % - {n_elem} / {(nrows*ncols)} elements")


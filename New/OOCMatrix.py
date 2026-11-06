
import numpy as np
from scipy.linalg import solve_triangular, lu_factor

""" TODO
Finish implementation
    complete OOC_Matrix
    validate inputs
        dimensions and block dimensions
        compatible block sizes
        dtypes
        side & uplo
            would like to be able to accept e.g. "Left" and "Upper"
    with a test
Parallelify
    use barriers first
    then eliminate barriers
    needs to remain BSP
    keep diagonal moving, but don't want a full-on DAG if possible
    considering flattening loops into one
Add resizing blocks
Add zero blocks (metadata labels)
Consider pros and cons of routine reuse design
    routines are concise enough at the moment, so not a major need
    want to be able to easily experiment with order of ops
    want easy matainence
    want clear expression of algorithms
hmath integration
    remove all current OOC stuff
        data servers
        execution
        OOC hMatrix
        OOC routines
    Insert this
    new functors
    new OOChMatrix
        template out save and load?
        or overwrite get/put methods entirely
"""

'''Block boundary routines
'''
def num_blocks( min_block_size, length ):
    return max( 1, length // min_block_size )

def block_size( min_block_size, length, block_index ):
    if length < min_block_size :
        return length
    remainder = length % min_block_size
    return min_block_size + ( block_index < remainder )

def block_begin( min_block_size, length, block_index ):
    remainder = length % min_block_size
    return min_block_size * block_index + min( remainder, block_index )

def block_index( min_block_size, length, position ):
    remainder = length % min_block_size
    position_part1 = min( position, remainder * (min_block_size+1) )
    position_part2 = position - position_part1
    return ( position_part1 // (min_block_size+1) ) + ( position_part2 // min_block_size )

def on_block_boundary( min_block_size, length, position ):
    if position == length :
        return True
    index = block_index( min_block_size, length, position )
    return position == block_begin( min_block_size, length, index )


class OOC_Matrix:

    def __init__(self, datagroup, shape, dtype=np.float64, max_block_size=None ):

        self.datagroup = datagroup

        self._shape = shape
        self._dtype = dtype

        if max_block_size is None:
            max_block_size = 1024
        self.min_block_size = (max_block_size-1) // 2

        nrow_blocks = num_blocks( self.min_block_size, self.shape[0] )
        ncol_blocks = num_blocks( self.min_block_size, self.shape[1] )
        self._block_shape = ( nrow_blocks, ncol_blocks )
    
    def _block_key(self, i, j):
        return f"({i},{j})"

    def get_slice(self, block_i, block_j):
        r_begin = block_begin(self.min_block_size, self.shape[0], block_i)
        r_size = block_size(self.min_block_size, self.shape[0], block_i)
        c_begin = block_begin(self.min_block_size, self.shape[1], block_j)
        c_size = block_size(self.min_block_size, self.shape[1], block_j)
        return slice(r_begin, r_begin + r_size), slice(c_begin, c_begin + c_size)
    
    def get( self, block_i, block_j ):
        # load matrix block from disk
        key = self._block_key(block_i,block_j)
        
        if key in self.datagroup:
            return self.datagroup[key][:,:]
        else:
            return None
    
    def put( self, block_i, block_j, block ):
        # save matrix block to disk

        nrows = block_size( self.min_block_size, self.shape[0], block_i )
        ncols = block_size( self.min_block_size, self.shape[1], block_j )
        # TODO validate shape, dtype

        key = self._block_key(block_i,block_j)
        
        if key in self.datagroup and hasattr(self.datagroup[key], '__setitem__'):
            self.datagroup[key][:,:] = block[:,:]
        else:
            if hasattr(self.datagroup, 'create_dataset'):
                self.datagroup.create_dataset( key, data=block )
            else:
                self.datagroup[key] = block.copy()
    
    @property
    def shape(self):
        return self._shape
    
    @property
    def block_shape(self):
        return self._block_shape
    
    @property
    def dtype(self):
        return self._dtype


class OOC_pivot(OOC_Matrix):
    def __init__( self, datagroup, length, max_block_size=None ):
        super().__init__( datagroup, (length,1), dtype=np.int64, max_block_size=max_block_size )
    
    def get(self, section_i):
        section = super().get(section_i, 0)
        if section is None:
            return None
        return section.reshape(-1)
    
    def put(self, section_i, section):
        super().put( section_i, 0, section.reshape(-1,1) )



def numpy_gemm( alpha, A, B, C ):
    C += alpha * (A @ B)

def numpy_trsm( side, uplo, piv, A, B ):

    side = side[0].upper()
    uplo = uplo[0].upper()

    if side == "L" and uplo == "L" :
        x = B[piv]
        x = solve_triangular( A, x, trans=0, lower=True, unit_diagonal=True, overwrite_b=True, check_finite=False)
    
    elif side == "R" and uplo == "L" :
        x = B.T
        x = solve_triangular( A, x, trans=1, lower=True, unit_diagonal=True, overwrite_b=True, check_finite=False)

        ipiv = np.argsort(piv)
        x = x[ipiv]
        x = x.T
    
    elif side == "L" and uplo == "U" :
        x = solve_triangular( A, B, trans=0, lower=False, unit_diagonal=False, overwrite_b=True, check_finite=False)
    
    elif side == "R" and uplo == "U" :
        x = B.T
        x = solve_triangular( A, x, trans=1, lower=False, unit_diagonal=False, overwrite_b=True, check_finite=False)
        x = x.T
    
    else:
        raise ValueError(f"Invalid side ({side}) or uplo ({uplo})")
    
    B[:] = x[:]

def numpy_getrf( piv, A ):

    lu, swaps = lu_factor( A, overwrite_a=True, check_finite=False )
    
    A[:,:] = lu[:,:]
    
    piv[:] = np.arange( len(swaps) )
    for i in range(len(swaps)):
        piv[i], piv[swaps[i]] = piv[swaps[i]], piv[i]

def numpy_todense( A ):
    return A



def OOCGEMM( alpha, A, B, C, GEMM, comm=None ):

    nrow_blocks, ncol_blocks = C.block_shape
    _, n_inner_blocks = A.block_shape

    for i in range(nrow_blocks):
        for j in range(ncol_blocks):
            for k in range(n_inner_blocks):
                a = A.get( i,k )
                b = B.get( k,j )
                c = C.get( i,j )

                GEMM( alpha, a, b, c )
            
            C.put( i,j, c )




def OOCTRSM( side, uplo, piv, A, B, TRSM, GEMM, comm=None ):

    side = side[0].upper()
    uplo = uplo[0].upper()

    nrow_blocks, ncol_blocks = A.block_shape
    n_blocks = min(nrow_blocks,ncol_blocks)
    nrow_b_blocks, ncol_b_blocks = B.block_shape

    if side == "L":
        if uplo == "L":
            for j in range(ncol_b_blocks):
                for i in range(n_blocks):

                    piv_section = piv.get( i ) if piv is not None else None
                    b = B.get( i, j )
                    diag_block = A.get( i, i )

                    TRSM( "Left", "Lower", piv_section, diag_block, b )
                    B.put( i, j, b )

                    del diag_block
                    if piv_section is not None:
                        del piv_section

                    for k in range(i + 1, n_blocks):
                        a = A.get( k, i )
                        b_next = B.get( k, j )
                        GEMM( -1.0, a, b, b_next )
                        B.put( k, j, b_next )
                        del a
                        del b_next

                    del b

        elif uplo == "U":
            for j in range(ncol_b_blocks):
                for i in range(n_blocks - 1, -1, -1):

                    b = B.get( i, j )

                    for k in range(i + 1, n_blocks):
                        a = A.get( i, k )
                        b_next = B.get( k, j )
                        GEMM( -1.0, a, b_next, b )
                        del a
                        del b_next

                    diag_block = A.get( i, i )
                    TRSM( "Left", "Upper", None, diag_block, b )
                    B.put( i, j, b )

                    del diag_block
                    del b
        else:
            raise ValueError(f"Invalid uplo ({uplo})")

    elif side == "R":
        if uplo == "L":
            for i in range(nrow_b_blocks):
                for j in range(n_blocks - 1, -1, -1):

                    piv_section = piv.get( j ) if piv is not None else None
                    b = B.get( i, j )

                    for k in range(j + 1, n_blocks):
                        b_solved = B.get( i, k )
                        a = A.get( k, j )
                        GEMM( -1.0, b_solved, a, b )
                        del b_solved
                        del a

                    diag_block = A.get( j, j )
                    TRSM( "Right", "Lower", piv_section, diag_block, b )
                    B.put( i, j, b )

                    del diag_block
                    if piv_section is not None:
                        del piv_section
                    del b

        elif uplo == "U":
            for i in range(nrow_b_blocks):
                for j in range(n_blocks):

                    b = B.get( i, j )

                    for k in range(j):
                        b_solved = B.get( i, k )
                        a = A.get( k, j )
                        GEMM( -1.0, b_solved, a, b )
                        del b_solved
                        del a

                    diag_block = A.get( j, j )
                    TRSM( "Right", "Upper", None, diag_block, b )
                    B.put( i, j, b )

                    del diag_block
                    del b
        else:
            raise ValueError(f"Invalid uplo ({uplo})")
    else:
        raise ValueError(f"Invalid side ({side})")




def OOCGETRF( piv, A, GETRF, TRSM, GEMM, comm=None ):

    nrow_blocks, ncol_blocks = A.block_shape
    n_blocks = min(nrow_blocks,ncol_blocks)

    for d_idx in range(n_blocks):

        # get diagonal block
        diag_block = A.get( d_idx, d_idx )
        piv_section = piv.get( d_idx )

        # PLU factor diagonal blocks
        GETRF( piv_section, diag_block )

        # put diagonal block
        A.put( d_idx, d_idx, diag_block )
        piv.put( d_idx, piv_section )


        # get diagonal block (TODO skip if already have)
        diag_block = A.get( d_idx, d_idx )
        piv_section = piv.get( d_idx )

        for row_or_col_block in range(d_idx+1,n_blocks):

            # get block in row on which to solve
            row_block = A.get( d_idx, row_or_col_block )

            TRSM( "Left", "Lower", piv_section, diag_block, row_block )

            # put block in row on which to solve
            A.put( row_or_col_block, d_idx, row_block )


            # get block in col on which to solve
            col_block = A.get( row_or_col_block, d_idx )

            TRSM( "Right", "Upper", piv_section, diag_block, col_block )

            # put block in col on which to solve
            A.put( d_idx, row_or_col_block, col_block )
        
        del diag_block
        del piv_section

        # schur updates
        for row_block in range(d_idx+1,n_blocks):
            for col_block in range(d_idx+1,n_blocks):

                # get operands for schur update
                a = A.get( row_block, d_idx )
                b = A.get( d_idx, col_block )
                c = A.get( row_block, col_block )

                GEMM( -1.0, a, b, c )

                # put target block
                A.put( row_block, col_block, c )


        


def OOC_todense( A, todense ):

    D = np.zeros( A.shape, dtype=A.dtype )

    nrow_blocks, ncol_blocks = A.block_shape

    for row_block in range(nrow_blocks):
        for col_block in range(ncol_blocks):

            a = A.get( row_block, col_block )
            if a is not None:
                row_slice, col_slice = A.get_slice( row_block, col_block )

                D[row_slice,col_slice] = todense( a )
    
    return D




def test_OOCGETRF( n_blocks=4, block_size_param=50 ):

    datagroup_mat = {}
    datagroup_b = {}
    datagroup_piv = {}

    min_block_size = block_size_param
    max_block_size = 2 * min_block_size + 1

    total_rows = sum(block_size(min_block_size, n_blocks * min_block_size, i) for i in range(n_blocks))
    total_cols = total_rows

    np.random.seed(42)
    dense_mat_full = np.random.randn(total_rows, total_cols) + np.eye(total_rows) * 1000.0
    dense_b_full = np.random.randn(total_rows, 2)

    ooc_mat = OOC_Matrix(datagroup_mat, (total_rows, total_cols), dtype=np.float64, max_block_size=max_block_size)
    ooc_b = OOC_Matrix(datagroup_b, (total_rows, 2), dtype=np.float64, max_block_size=max_block_size)
    ooc_piv = OOC_pivot(datagroup_piv, total_rows, max_block_size=max_block_size)

    for i in range(ooc_mat.block_shape[0]):
        for j in range(ooc_mat.block_shape[1]):
            r_slice, c_slice = ooc_mat.get_slice(i, j)
            ooc_mat.put(i, j, dense_mat_full[r_slice, c_slice])

    for i in range(ooc_b.block_shape[0]):
        for j in range(ooc_b.block_shape[1]):
            r_slice, c_slice = ooc_b.get_slice(i, j)
            ooc_b.put(i, j, dense_b_full[r_slice, c_slice])

    for i in range(ooc_piv.block_shape[0]):
        piv_size = block_size(ooc_piv.min_block_size, total_rows, i)
        ooc_piv.put(i, np.zeros(piv_size, dtype=np.int64))

    dense_mat = OOC_todense( ooc_mat, numpy_todense )
    dense_b = OOC_todense( ooc_b, numpy_todense )

    tru_x = np.linalg.solve( dense_mat, dense_b )

    OOCGETRF( ooc_piv, ooc_mat, numpy_getrf, numpy_trsm, numpy_gemm, comm=None )
    OOCTRSM( "Left", "Lower", ooc_piv, ooc_mat, ooc_b, numpy_trsm, numpy_gemm, comm=None )
    OOCTRSM( "Left", "Upper", ooc_piv, ooc_mat, ooc_b, numpy_trsm, numpy_gemm, comm=None )

    tst_x = OOC_todense( ooc_b, numpy_todense )
    err = np.linalg.norm( tru_x-tst_x )

    print(f"Norm of error: {err}")
    assert err < 1e-8, f"Error too large: {err}"


if __name__ == "__main__":
    test_OOCGETRF()





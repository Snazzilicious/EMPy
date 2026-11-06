
import numpy as np
import copy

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

class hMatrixFillerBase :
    def __init__( self, n_row, n_col, dtype=np.complex128 ):
        self._row_begin = 0
        self._row_end = n_row
        self._col_begin = 0
        self._col_end = n_col

        self._dtype = dtype
    
    @property
    def shape( self ):
        return ( self._row_end-self._row_begin, self._col_end-self._col_begin )
    
    @property
    def dtype( self ):
        return self._dtype
    
    def slice( self, row_begin, row_end, col_begin, col_end ):
        
        new_filler = copy.copy(self)
        
        new_filler._row_begin = self._row_begin + row_begin
        new_filler._row_end = self._row_begin + row_end
        new_filler._col_begin = self._col_begin + col_begin
        new_filler._col_end = self._col_begin + col_end
        
        return new_filler
    
    def __getitem__( self, key ):
        (nr,nc) = self.shape
        row_begin, row_end, col_begin, col_end = parse_slice_key( key, nr, nc )
        return self.slice( row_begin, row_end, col_begin, col_end )
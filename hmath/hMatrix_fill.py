
from . import hMatrix
from .hMatrix import parse_slice_key, rSVD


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
	
	def evaluate( self ):
		return self._parent[ self._row_begin:self._row_end, self._col_begin:self._col_end ]






def fill_ACA( A, max_rank=None, tol=1e-5 ):
	nrows,ncols = A.shape
	
	if max_rank is None:
		max_rank = nrows*ncols // (nrows+ncols)
	max_rank = min( max_rank, min( nrows, ncols ) )
	
	row_ind = np.random.randint( 0, nrows )
	col_ind = np.random.randint( 0, ncols )
	
	row = A[row_ind,:].evaluate()
	col = A[:,col_ind].evaluate()
	
	L = col / col[row_ind]
	R = row
	
	for r in range(max_rank-1):
		
		if np.linalg.norm( R[r,:] ) * np.linalg.norm( L[:,r] ) < tol:
			break
	
		p = np.argsort( np.abs(R[r,:]) )
		col_ind = p[-1] if p[-1] != col_ind else p[-2]
		p = np.argsort( np.abs(L[:,r]) )
		row_ind = p[-1] if p[-1] != row_ind else p[-2]
		
		row = A[row_ind,:].evaluate()
		col = A[:,col_ind].evaluate()
		
		row -= L[row_ind,:] @ R
		col -= L @ R[:,col_ind]
		
		L = np.column_stack(( L, col / col[row_ind] ))
		R = np.vstack(( R, row ))
	
	# Compress as much as possible
	L,R = rSVD( u*s, vh, None, tol )
	
	return L,R


def Leaf_fill( A, F ):
	if A.block_type() == "Dense" :
		D = F.evaluate()
		A.insert_dense( D )
	elif A.block_type() == "LowRank" :
		L, R = fill_ACA( F )
		A.insert_lowrank( L, R )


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


def hMatrix_fill( A, F ):
	
	A = A[:,:]
	(nrows,ncols) = A.shape
	F = F[:nrows,:ncols]
	
	job_stack = [( A, F )]
	while len(job_stack) > 0 :

		a,f = job_stack.pop(0)
		if a.shape != f.shape:
			raise AssertionError(f"Incompatible matrix dimensions: {a.shape}, {d.shape}")
		
		type_a = a.block_type()
		
		# Trivial case
		if type_a == "Zero" :
			continue
		
		# Base case
		elif type_a != "H" :
			Leaf_fill( a, f )

		# General case
		else :
			job_stack[0:0] = queue_H_fill( a, f )
	


	

import numpy as np
from ..hmath.hMatrix_fill import fill_ACA, NumpyWrapper

def test_ACA():
	# Get matrix to compress (low rank matrix)
	np.random.seed(42)
	m, n = 100, 100
	rank = 5
	L_true = 2*np.random.random((m, rank))-1
	R_true = 2*np.random.random((rank, n))-1
	A_dense = L_true @ R_true
	
	# wrap in NumpyWrapper
	A_wrapped = NumpyWrapper(A_dense)
	
	# Call fill_ACA
	L, R = fill_ACA(A_wrapped, max_rank=10, tol=1e-5)
	
	# ensure L @ R approximately equals original matrix
	A_approx = L @ R
	np.testing.assert_allclose(A_approx, A_dense, rtol=1e-5, atol=1e-8)

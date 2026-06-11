import sys
import os
# Add parent directory of this file to sys.path so we can import hmath
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
from hmath.hMatrixGEMM import rSVD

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
	
	i_ref = np.random.randint(0, nrows) if nrows > 0 else None
	j_ref = np.random.randint(0, ncols) if ncols > 0 else None
	
	u_history = []
	v_history = []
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
				
			if j_ref is None or j_ref in used_cols:
				unused_cols = [j for j in range(ncols) if j not in used_cols]
				if not unused_cols:
					break
				j_ref = int(np.random.choice(unused_cols))
				
			# Compute residual of reference row i_ref
			row_res = A[i_ref : i_ref + 1, :].evaluate().reshape(-1)
			if L is not None:
				row_res = row_res - L[i_ref, :] @ R
				
			# Compute residual of reference column j_ref
			col_res = A[:, j_ref : j_ref + 1].evaluate().reshape(-1)
			if L is not None:
				col_res = col_res - L @ R[:, j_ref]
				
			# Find candidate columns in the reference row (excluding already used columns)
			col_cand = -1
			max_val_row = -1.0
			for j in range(ncols):
				if j not in used_cols:
					val = abs(row_res[j])
					if val > max_val_row:
						max_val_row = val
						col_cand = j
						
			# Find candidate rows in the reference column (excluding already used rows)
			row_cand = -1
			max_val_col = -1.0
			for i in range(nrows):
				if i not in used_rows:
					val = abs(col_res[i])
					if val > max_val_col:
						max_val_col = val
						row_cand = i
						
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
		else:
			row = A[row_ind : row_ind + 1, :].evaluate().reshape(-1)
			if L is not None:
				row = row - L[row_ind, :] @ R
				
		if col_ind == j_ref:
			col = col_res
		else:
			col = A[:, col_ind : col_ind + 1].evaluate().reshape(-1)
			if L is not None:
				col = col - L @ R[:, col_ind]
				
		# Mark chosen pivot row & col as used
		used_rows.add(row_ind)
		used_cols.add(col_ind)
		
		# Update reference indices for next iteration:
		# If we used the reference row, we need a new reference row.
		# If we used the reference column, we need a new reference column.
		if row_ind == i_ref:
			i_ref = None
		if col_ind == j_ref:
			j_ref = None
			
		# Form the rank-1 update vectors
		u = col / pivot_val
		v = row
		
		update_norm = np.linalg.norm(u) * np.linalg.norm(v)
		
		# Stacking L and R
		if L is None:
			L = u[:, np.newaxis]
			R = v[np.newaxis, :]
		else:
			L = np.column_stack((L, u))
			R = np.vstack((R, v))
			
		# Update the approximation Frobenius norm squared
		update_norm_sq = (np.linalg.norm(u) ** 2) * (np.linalg.norm(v) ** 2)
		cross_term = 0.0
		for j_history in range(len(u_history)):
			uj = u_history[j_history]
			vj = v_history[j_history]
			dot_u = np.vdot(uj, u)
			dot_v = np.vdot(v, vj)
			cross_term += np.real(dot_u * dot_v)
			
		norm_A_sq += update_norm_sq + 2.0 * cross_term
		u_history.append(u)
		v_history.append(v)
		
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
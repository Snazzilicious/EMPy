import numpy as np
from .dhMatrix import (
    dhMatrix,
    get_node_iterator,
    get_local_slice_or_matrix,
)
from .hMatrixGETRF import hMatrixGETRF as seq_hMatrixGETRF
from .dhMatrixTRSM import dhMatrixTRSM
from .dhMatrixGEMM import dhMatrixGEMM

def dhMatrixGETRF(piv, A):
    """Distributed parallel GETRF LU factorization of a dhMatrix in-place."""
    comm = A.comm if hasattr(A, "comm") else A._parent_node._parent_matrix.comm
    rank = comm.Get_rank()
    
    # Ensure we get the slice/view interface
    A_slice = A[:, :]
    N = A_slice.shape[0]
    if N != A_slice.shape[1]:
        raise ValueError(f"Cannot factor non-square sub-matrix {A_slice.shape}")
        
    node = get_node_iterator(A_slice)
    dhmat = node._parent_matrix
    btype = dhmat.block_type(node)
    
    # Base case: Leaf node of distributed hierarchy
    if btype == "Leaf":
        owner = dhmat.owner(node)
        if rank == owner:
            local_slice = get_local_slice_or_matrix(dhmat, A_slice)
            # Call sequential LU factorization locally
            seq_hMatrixGETRF(piv[:N], local_slice)
            
        # Broadcast pivot information from the owner rank to all ranks
        comm.Bcast(piv[:N], root=owner)
        
    elif btype == "H":
        # General case: recurse down the H-node structure
        diag_bounds = A_slice.get_row_bounds()
        
        for diag_begin, diag_end in zip(diag_bounds[:-1], diag_bounds[1:]):
            p = piv[diag_begin:diag_end]
            a = A_slice[diag_begin:diag_end, diag_begin:diag_end]
            
            # 1. Factor diagonal block
            dhMatrixGETRF(p, a)
            
            if diag_end != diag_bounds[-1]:
                b = A_slice[diag_begin:diag_end, diag_end:]
                c = A_slice[diag_end:, diag_begin:diag_end]
                d = A_slice[diag_end:, diag_end:]
                
                # 2. Parallel solves
                dhMatrixTRSM("L", "L", p, a, b)
                dhMatrixTRSM("R", "U", p, a, c)
                
                # 3. Parallel trailing update
                dhMatrixGEMM(-1.0, c, b, d)
    else:
        raise ValueError("Cannot factor Zero or LowRank block on diagonal")
        
    comm.Barrier()

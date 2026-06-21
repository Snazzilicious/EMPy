import numpy as np
from mpi4py import MPI
from ..hmath.dhMatrix import dhMatrix, partition_block_cyclic, _copy_tree
from ..hmath.dhMatrixGEMM import dhMatrixGEMM
from ..hmath.dhMatrixTRSM import dhMatrixTRSM
from ..hmath.dhMatrixGETRF import dhMatrixGETRF
from ..hmath.hMatrix import hMatrix as SeqHMatrix
from ..hmath.hMatrixGEMM import hMatrixGEMM as seq_hMatrixGEMM
from ..hmath.hMatrixTRSM import hMatrixTRSM as seq_hMatrixTRSM
from ..hmath.hMatrixGETRF import hMatrixGETRF as seq_hMatrixGETRF

def _fill_seq_hmatrix_random(node):
    """Recursively populate sequential hMatrix nodes with random values and types."""
    btype = node.block_type()
    if btype == "H":
        nr, nc = node.children_shape()
        for i in range(nr):
            for j in range(nc):
                _fill_seq_hmatrix_random(node.get_child(i, j))
    else:
        choice = np.random.choice(["Dense", "LowRank", "Zero"], p=[0.4, 0.4, 0.2])
        shape = node.shape
        if choice == "Dense":
            D = np.random.random(shape) + 1j * np.random.random(shape)
            node.insert_dense(D)
        elif choice == "LowRank":
            rank = min(4, min(shape))
            L = np.random.random((shape[0], rank)) + 1j * np.random.random((shape[0], rank))
            R = np.random.random((rank, shape[1])) + 1j * np.random.random((rank, shape[1]))
            node.insert_lowrank(L, R)


def fill_dhmatrix_random(dhmat):
    """Populate all local leaf hMatrices of a dhMatrix with structural random values."""
    rank = dhmat.rank
    leaves = []
    job_stack = [(dhmat.root_node(), 0, 0)]
    while len(job_stack) > 0:
        node, r_off, c_off = job_stack.pop(0)
        btype = dhmat.block_type(node)
        if btype == "Leaf":
            leaves.append(node)
        elif btype == "H":
            row_bounds = dhmat.get_row_bounds(node)
            col_bounds = dhmat.get_col_bounds(node)
            nr, nc = dhmat.children_shape(node)
            for i in range(nr):
                for j in range(nc):
                    child = dhmat.get_child(node, i, j)
                    job_stack.append((child, r_off + row_bounds[i], c_off + col_bounds[j]))
                    
    for leaf in leaves:
        owner = dhmat.owner(leaf)
        if owner == rank:
            local_hmat = dhmat.get_leaf_data(leaf)
            nr, nc = local_hmat.shape()
            min_bs = local_hmat.min_block_size()
            
            # Optionally partition the local hMatrix once to create a deeper tree
            if nr > min_bs and nc > min_bs:
                mid_r = (nr // 2 // min_bs) * min_bs
                mid_c = (nc // 2 // min_bs) * min_bs
                if 0 < mid_r < nr and 0 < mid_c < nc:
                    local_hmat.root_node().partition([mid_r], [mid_c])
                    
            _fill_seq_hmatrix_random(local_hmat.root_node())


def gather_to_seq_hmatrix(dhmat):
    """Gather distributed leaf hMatrix blocks and reconstruct a global sequential hMatrix."""
    comm = dhmat.comm
    rank = dhmat.rank
    
    leaves = []
    job_stack = [(dhmat.root_node(), 0, 0)]
    while len(job_stack) > 0:
        node, r_off, c_off = job_stack.pop(0)
        btype = dhmat.block_type(node)
        if btype == "Leaf":
            leaves.append((node, r_off, c_off))
        elif btype == "H":
            row_bounds = dhmat.get_row_bounds(node)
            col_bounds = dhmat.get_col_bounds(node)
            nr, nc = dhmat.children_shape(node)
            for i in range(nr):
                for j in range(nc):
                    child = dhmat.get_child(node, i, j)
                    job_stack.append((child, r_off + row_bounds[i], c_off + col_bounds[j]))
                    
    if rank == 0:
        global_hmat = SeqHMatrix(dhmat.shape()[0], dhmat.shape()[1], min_block_size=dhmat._local_min_block_size, dtype=dhmat.dtype)
        row_bounds = dhmat.get_row_bounds(dhmat.root_node())
        col_bounds = dhmat.get_col_bounds(dhmat.root_node())
        global_hmat.root_node().partition(row_bounds[1:-1], col_bounds[1:-1])
        
        for leaf, r_off, c_off in leaves:
            owner = dhmat.owner(leaf)
            nr, nc = dhmat.shape(leaf)
            if owner == 0:
                local_hmat = dhmat.get_leaf_data(leaf)
            else:
                local_hmat = comm.recv(source=owner, tag=99)
                
            _copy_tree(local_hmat.root_node(), global_hmat[r_off:r_off+nr, c_off:c_off+nc])
        return global_hmat
    else:
        for leaf, r_off, c_off in leaves:
            owner = dhmat.owner(leaf)
            if owner == rank:
                local_hmat = dhmat.get_leaf_data(leaf)
                comm.send(local_hmat, dest=0, tag=99)
        return None


def test_dist_matrix_operations():
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    
    # We use size=512 for global matrix, coarse blocks of size 256, and local min_block_size 64
    N = 512
    dist_bs = 256
    local_min_bs = 64
    
    np.random.seed(42 + rank) # Seed by rank for varied content
    
    # 1. Initialize distributed matrices A, B, C
    A = dhMatrix(N, N, dist_block_size=dist_bs, local_min_block_size=local_min_bs, comm=comm)
    B = dhMatrix(N, N, dist_block_size=dist_bs, local_min_block_size=local_min_bs, comm=comm)
    C = dhMatrix(N, N, dist_block_size=dist_bs, local_min_block_size=local_min_bs, comm=comm)
    
    partition_block_cyclic(A)
    partition_block_cyclic(B)
    partition_block_cyclic(C)
    
    fill_dhmatrix_random(A)
    fill_dhmatrix_random(B)
    fill_dhmatrix_random(C)
    
    # Gather reference hMatrix configurations
    A_seq = gather_to_seq_hmatrix(A)
    B_seq = gather_to_seq_hmatrix(B)
    C_seq = gather_to_seq_hmatrix(C)
    
    # 2. Test dhMatrixGEMM
    alpha = 0.5 + 0.5j
    dhMatrixGEMM(alpha, A, B, C)
    
    # Gather output and compare
    C_res_seq = gather_to_seq_hmatrix(C)
    if rank == 0:
        seq_hMatrixGEMM(alpha, A_seq, B_seq, C_seq)
        
        dense_ref = C_seq.root_node().get_dense_data()
        dense_res = C_res_seq.root_node().get_dense_data()
        assert np.allclose(dense_ref, dense_res, atol=1e-12)
        
    comm.Barrier()
    
    # 3. Test dhMatrixTRSM
    # Setup triangular solve matrix equation: L * X = C (solve on C in-place)
    # To ensure L is triangular and invertible, we construct a sequential matrix 
    # and zero out the upper part.
    L_dh = dhMatrix(N, N, dist_block_size=dist_bs, local_min_block_size=local_min_bs, comm=comm)
    partition_block_cyclic(L_dh)
    fill_dhmatrix_random(L_dh)
    
    # Zero out upper parts locally to make it lower triangular with non-zero diagonal
    if L_dh.rank == L_dh.owner(L_dh.root_node().get_child(0, 1)):
        # Coarse block at (0, 1) is entirely zeroed out
        node = L_dh.root_node().get_child(0, 1)
        hmat = L_dh.get_leaf_data(node)
        # Simply insert a zero matrix or reinitialize
        hmat.root_node().insert_dense(np.zeros(hmat.shape(), dtype=dhmat.dtype))
        
    # Local unit diagonal and triangularity for diagonal blocks
    for i in range(2):
        node = L_dh.root_node().get_child(i, i)
        if L_dh.rank == L_dh.owner(node):
            hmat = L_dh.get_leaf_data(node)
            d = hmat.root_node().get_dense_data()
            d[:, :] = np.tril(d)
            # Add identity to guarantee invertibility
            np.fill_diagonal(d, np.diagonal(d) + 2.0)
            
    L_seq = gather_to_seq_hmatrix(L_dh)
    
    # We copy C to preserve the state for the sequential solve
    C_solve_dh = dhMatrix(N, N, dist_block_size=dist_bs, local_min_block_size=local_min_bs, comm=comm)
    partition_block_cyclic(C_solve_dh)
    # Gather copy of C
    if rank == 0:
        _copy_tree(C_res_seq.root_node(), C_solve_dh.get_leaf_data(C_solve_dh.root_node().get_child(0,0)).root_node()) # wait, we can just copy local blocks
    # Alternatively, just fill C_solve_dh and gather
    fill_dhmatrix_random(C_solve_dh)
    C_solve_seq = gather_to_seq_hmatrix(C_solve_dh)
    
    piv = np.arange(N)
    dhMatrixTRSM("L", "L", piv, L_dh, C_solve_dh)
    C_solve_res = gather_to_seq_hmatrix(C_solve_dh)
    
    if rank == 0:
        seq_hMatrixTRSM("L", "L", piv, L_seq, C_solve_seq)
        dense_ref = C_solve_seq.root_node().get_dense_data()
        dense_res = C_solve_res.root_node().get_dense_data()
        assert np.allclose(dense_ref, dense_res, atol=1e-12)
        
    comm.Barrier()
    
    # 4. Test dhMatrixGETRF
    # Construct an invertible matrix A_fact
    A_fact_dh = dhMatrix(N, N, dist_block_size=dist_bs, local_min_block_size=local_min_bs, comm=comm)
    partition_block_cyclic(A_fact_dh)
    fill_dhmatrix_random(A_fact_dh)
    
    # Make sure diagonal is dominant for stability
    for i in range(2):
        node = A_fact_dh.root_node().get_child(i, i)
        if A_fact_dh.rank == A_fact_dh.owner(node):
            hmat = A_fact_dh.get_leaf_data(node)
            d = hmat.root_node().get_dense_data()
            np.fill_diagonal(d, np.diagonal(d) + 10.0)
            
    A_fact_seq = gather_to_seq_hmatrix(A_fact_dh)
    
    piv_dh = np.arange(N)
    dhMatrixGETRF(piv_dh, A_fact_dh)
    A_fact_res = gather_to_seq_hmatrix(A_fact_dh)
    
    if rank == 0:
        piv_seq = np.arange(N)
        seq_hMatrixGETRF(piv_seq, A_fact_seq)
        
        dense_ref = A_fact_seq.root_node().get_dense_data()
        dense_res = A_fact_res.root_node().get_dense_data()
        assert np.allclose(dense_ref, dense_res, atol=1e-12)
        assert np.array_equal(piv_dh, piv_seq)
        
    comm.Barrier()


if __name__ == "__main__":
    test_dist_matrix_operations()
    if MPI.COMM_WORLD.Get_rank() == 0:
        print("All parallel tests passed successfully!")


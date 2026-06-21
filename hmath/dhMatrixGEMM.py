import numpy as np
from .dhMatrix import (
    dhMatrix,
    get_node_iterator,
    get_local_slice_or_matrix,
    extract_hmatrix,
)
from .hMatrixGEMM import hMatrixGEMM

def dhMatrixGEMM(alpha, A, B, C, max_rank=None, tol=1e-5):
    """Distributed hierarchical matrix-matrix multiplication: C = alpha * A * B + C."""
    if not (A._dist_block_size == B._dist_block_size == C._dist_block_size):
        raise ValueError("Incompatible distributed block sizes")
    if not (A._local_min_block_size == B._local_min_block_size == C._local_min_block_size):
        raise ValueError("Incompatible local min block sizes")
    if (A.shape()[1] != B.shape()[0]) or (A.shape()[0] != C.shape()[0]) or (B.shape()[1] != C.shape()[1]):
        raise ValueError("Incompatible matrix shapes")
        
    comm = C.comm
    rank = C.rank
    
    # 1. Build the global task list using local symbolic recursion
    tasks = []
    job_stack = [(A.root_node(), B.root_node(), C.root_node())]
    
    while len(job_stack) > 0:
        a, b, c = job_stack.pop(0)
        
        type_a = a.block_type()
        type_b = b.block_type()
        type_c = c.block_type()
        
        if type_a == "Zero" or type_b == "Zero":
            continue
            
        elif type_a == "Leaf" and type_b == "Leaf" and type_c == "Leaf":
            tasks.append({
                'a': a, 'b': b, 'c': c,
                'a_owner': A.owner(a),
                'b_owner': B.owner(b),
                'c_owner': C.owner(c)
            })
        else:
            row_bounds = np.union1d(A.get_row_bounds(a), C.get_row_bounds(c))
            col_bounds = np.union1d(B.get_col_bounds(b), C.get_col_bounds(c))
            inr_bounds = np.union1d(A.get_col_bounds(a), B.get_row_bounds(b))
            
            for row_begin, row_end in zip(row_bounds[:-1], row_bounds[1:]):
                for col_begin, col_end in zip(col_bounds[:-1], col_bounds[1:]):
                    for inr_begin, inr_end in zip(inr_bounds[:-1], inr_bounds[1:]):
                        a_sub = a.slice(row_begin, row_end, inr_begin, inr_end)
                        b_sub = b.slice(inr_begin, inr_end, col_begin, col_end)
                        c_sub = c.slice(row_begin, row_end, col_begin, col_end)
                        
                        job_stack.append((a_sub, b_sub, c_sub))

    # 2. Identify active communications for the current rank
    # To avoid deadlocks, we post all non-blocking receives first, then sends.
    recv_requests = {}  # (task_index, 'a' or 'b') -> request
    received_data = {}   # (task_index, 'a' or 'b') -> hMatrix
    send_requests = []
    
    # We will tag messages using the task index in the global tasks list
    for idx, task in enumerate(tasks):
        c_owner = task['c_owner']
        a_owner = task['a_owner']
        b_owner = task['b_owner']
        
        # If we are the executor (owns C)
        if c_owner == rank:
            if a_owner != rank:
                # Expect to receive A slice
                req = comm.irecv(source=a_owner, tag=2 * idx)
                recv_requests[(idx, 'a')] = req
            if b_owner != rank:
                # Expect to receive B slice
                req = comm.irecv(source=b_owner, tag=2 * idx + 1)
                recv_requests[(idx, 'b')] = req
                
        # If we own A and need to send it to the executor
        if a_owner == rank and c_owner != rank:
            a_local = get_local_slice_or_matrix(A, task['a'])
            a_extracted = extract_hmatrix(a_local)
            req = comm.isend(a_extracted, dest=c_owner, tag=2 * idx)
            send_requests.append(req)
            
        # If we own B and need to send it to the executor
        if b_owner == rank and c_owner != rank:
            b_local = get_local_slice_or_matrix(B, task['b'])
            b_extracted = extract_hmatrix(b_local)
            req = comm.isend(b_extracted, dest=c_owner, tag=2 * idx + 1)
            send_requests.append(req)

    # 3. Execute tasks owned by this rank
    for idx, task in enumerate(tasks):
        if task['c_owner'] == rank:
            # Resolve A input
            if task['a_owner'] == rank:
                a_hmat = get_local_slice_or_matrix(A, task['a'])
            else:
                a_hmat = recv_requests[(idx, 'a')].wait()
                
            # Resolve B input
            if task['b_owner'] == rank:
                b_hmat = get_local_slice_or_matrix(B, task['b'])
            else:
                b_hmat = recv_requests[(idx, 'b')].wait()
                
            # Execute local sequential GEMM on the local C block
            c_slice = get_local_slice_or_matrix(C, task['c'])
            hMatrixGEMM(alpha, a_hmat, b_hmat, c_slice, max_rank=max_rank, tol=tol)

    # 4. Wait for all outbound sends to complete before returning
    if len(send_requests) > 0:
        from mpi4py import MPI
        MPI.Request.waitall(send_requests)
        
    comm.Barrier()

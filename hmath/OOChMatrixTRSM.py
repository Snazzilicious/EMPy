import numpy as np
from .dhMatrix import (
    dhMatrix,
    get_node_iterator,
    get_local_slice_or_matrix,
    extract_hmatrix,
)
from .hMatrixTRSM import hMatrixTRSM
from .hMatrixGEMM import hMatrixGEMM

def expand_gemm_tasks(A, B, C, a, b, c, tasks):
    """Recursively expand a distributed GEMM task down to leaf GEMM tasks."""
    job_stack = [(a, b, c)]
    while len(job_stack) > 0:
        a_sub, b_sub, c_sub = job_stack.pop(0)
        type_a = a_sub.block_type()
        type_b = b_sub.block_type()
        type_c = c_sub.block_type()
        
        if type_a == "Zero" or type_b == "Zero":
            continue
        elif type_a == "Leaf" and type_b == "Leaf" and type_c == "Leaf":
            tasks.append({
                'type': 'GEMM',
                'a': a_sub, 'b': b_sub, 'c': c_sub,
                'a_owner': A.owner(a_sub),
                'b_owner': B.owner(b_sub),
                'c_owner': C.owner(c_sub)
            })
        else:
            row_bounds = np.union1d(A.get_row_bounds(a_sub), C.get_row_bounds(c_sub))
            col_bounds = np.union1d(B.get_col_bounds(b_sub), C.get_col_bounds(c_sub))
            inr_bounds = np.union1d(A.get_col_bounds(a_sub), B.get_row_bounds(b_sub))
            
            for row_begin, row_end in zip(row_bounds[:-1], row_bounds[1:]):
                for col_begin, col_end in zip(col_bounds[:-1], col_bounds[1:]):
                    for inr_begin, inr_end in zip(inr_bounds[:-1], inr_bounds[1:]):
                        job_stack.append((
                            a_sub.slice(row_begin, row_end, inr_begin, inr_end),
                            b_sub.slice(inr_begin, inr_end, col_begin, col_end),
                            c_sub.slice(row_begin, row_end, col_begin, col_end)
                        ))


def queue_H_TRSM(side, uplo, piv, A, B, a, b):
    """Subdivide a distributed TRSM task and generate child tasks."""
    jobs = []
    
    if side == "L" and uplo == "L":
        diag_bounds = np.union1d(A.get_col_bounds(a), B.get_row_bounds(b))
        for diag_begin, diag_end in zip(diag_bounds[:-1], diag_bounds[1:]):
            lu = a.slice(diag_begin, diag_end, diag_begin, diag_end)
            p = piv[diag_begin:diag_end]
            
            col_bounds = B.get_col_bounds(b)
            for col_begin, col_end in zip(col_bounds[:-1], col_bounds[1:]):
                sub_b = b.slice(diag_begin, diag_end, col_begin, col_end)
                jobs.append(("TRSM", p, lu, sub_b))
                
            if diag_end != diag_bounds[-1]:
                sub_a = a.slice(diag_end, a.shape()[0], diag_begin, diag_end)
                sub_b_row = b.slice(diag_begin, diag_end, 0, b.shape()[1])
                sub_c = b.slice(diag_end, b.shape()[0], 0, b.shape()[1])
                jobs.append(("GEMM", sub_a, sub_b_row, sub_c))
                
    elif side == "R" and uplo == "U":
        diag_bounds = np.union1d(A.get_row_bounds(a), B.get_col_bounds(b))
        for diag_begin, diag_end in zip(diag_bounds[:-1], diag_bounds[1:]):
            lu = a.slice(diag_begin, diag_end, diag_begin, diag_end)
            p = piv[diag_begin:diag_end]
            
            row_bounds = B.get_row_bounds(b)
            for row_begin, row_end in zip(row_bounds[:-1], row_bounds[1:]):
                sub_b = b.slice(row_begin, row_end, diag_begin, diag_end)
                jobs.append(("TRSM", p, lu, sub_b))
                
            if diag_end != diag_bounds[-1]:
                sub_b_col = b.slice(0, b.shape()[0], diag_begin, diag_end)
                sub_a = a.slice(diag_begin, diag_end, diag_end, a.shape()[1])
                sub_c = b.slice(0, b.shape()[0], diag_end, b.shape()[1])
                jobs.append(("GEMM", sub_b_col, sub_a, sub_c))
                
    elif side == "L" and uplo == "U":
        diag_bounds = np.union1d(A.get_col_bounds(a), B.get_row_bounds(b))[::-1]
        for diag_end, diag_begin in zip(diag_bounds[:-1], diag_bounds[1:]):
            lu = a.slice(diag_begin, diag_end, diag_begin, diag_end)
            p = piv[diag_begin:diag_end]
            
            if diag_end != diag_bounds[0]:
                sub_a = a.slice(diag_begin, diag_end, diag_end, a.shape()[1])
                sub_b = b.slice(diag_end, b.shape()[0], 0, b.shape()[1])
                sub_c = b.slice(diag_begin, diag_end, 0, b.shape()[1])
                jobs.append(("GEMM", sub_a, sub_b, sub_c))
                
            col_bounds = B.get_col_bounds(b)
            for col_begin, col_end in zip(col_bounds[:-1], col_bounds[1:]):
                sub_b = b.slice(diag_begin, diag_end, col_begin, col_end)
                jobs.append(("TRSM", p, lu, sub_b))
                
    elif side == "R" and uplo == "L":
        diag_bounds = np.union1d(A.get_row_bounds(a), B.get_col_bounds(b))[::-1]
        for diag_end, diag_begin in zip(diag_bounds[:-1], diag_bounds[1:]):
            lu = a.slice(diag_begin, diag_end, diag_begin, diag_end)
            p = piv[diag_begin:diag_end]
            
            if diag_end != diag_bounds[0]:
                sub_b = b.slice(0, b.shape()[0], diag_end, b.shape()[1])
                sub_a = a.slice(diag_end, a.shape()[0], diag_begin, diag_end)
                sub_c = b.slice(0, b.shape()[0], diag_begin, diag_end)
                jobs.append(("GEMM", sub_b, sub_a, sub_c))
                
            row_bounds = B.get_row_bounds(b)
            for row_begin, row_end in zip(row_bounds[:-1], row_bounds[1:]):
                sub_b = b.slice(row_begin, row_end, diag_begin, diag_end)
                jobs.append(("TRSM", p, lu, sub_b))
                
    else:
        raise ValueError(f"Invalid side ({side}) or uplo ({uplo})")
        
    return jobs


def dhMatrixTRSM(side, uplo, piv, A, B):
    """Distributed parallel TRSM: solves A * X = B or X * A = B with B updated in-place."""
    if not (A._dist_block_size == B._dist_block_size):
        raise ValueError("Incompatible distributed block sizes")
    if not (A._local_min_block_size == B._local_min_block_size):
        raise ValueError("Incompatible local min block sizes")
        
    comm = B.comm
    rank = B.rank
    
    # 1. Build list of tasks symbolically
    tasks = []
    job_stack = [("TRSM", piv[:], A.root_node(), B.root_node())]
    
    while len(job_stack) > 0:
        job = job_stack.pop(0)
        
        if job[0] == "GEMM":
            sub_a, sub_b, sub_c = job[1:]
            expand_gemm_tasks(A, B, B, sub_a, sub_b, sub_c, tasks)
        else:
            p, a, b = job[1:]
            type_a = a.block_type()
            type_b = b.block_type()
            
            if type_b == "Zero":
                continue
            elif type_a == "Leaf" and type_b == "Leaf":
                tasks.append({
                    'type': 'TRSM',
                    'a': a, 'b': b, 'piv': p,
                    'a_owner': A.owner(a),
                    'b_owner': B.owner(b),
                    'executor': B.owner(b)
                })
            else:
                job_stack[0:0] = queue_H_TRSM(side, uplo, p, A, B, a, b)

    # 2. Setup non-blocking point-to-point communication
    recv_requests = {}
    send_requests = []
    
    for idx, task in enumerate(tasks):
        executor = task['executor']
        
        # If we are the rank executing the local solve/update
        if executor == rank:
            if task['type'] == 'TRSM':
                a_owner = task['a_owner']
                if a_owner != rank:
                    req = comm.irecv(source=a_owner, tag=3 * idx)
                    recv_requests[(idx, 'a')] = req
            elif task['type'] == 'GEMM':
                a_owner = task['a_owner']
                b_owner = task['b_owner']
                if a_owner != rank:
                    req = comm.irecv(source=a_owner, tag=3 * idx)
                    recv_requests[(idx, 'a')] = req
                if b_owner != rank:
                    req = comm.irecv(source=b_owner, tag=3 * idx + 1)
                    recv_requests[(idx, 'b')] = req
                    
        # If we own A (used in solve or GEMM update) and need to send it
        if task['a_owner'] == rank and executor != rank:
            a_local = get_local_slice_or_matrix(A, task['a'])
            a_extracted = extract_hmatrix(a_local)
            req = comm.isend(a_extracted, dest=executor, tag=3 * idx)
            send_requests.append(req)
            
        # If we own B (used in GEMM update) and need to send it
        if task['type'] == 'GEMM' and task['b_owner'] == rank and executor != rank:
            b_local = get_local_slice_or_matrix(B, task['b'])
            b_extracted = extract_hmatrix(b_local)
            req = comm.isend(b_extracted, dest=executor, tag=3 * idx + 1)
            send_requests.append(req)

    # 3. Execute tasks
    for idx, task in enumerate(tasks):
        if task['executor'] == rank:
            if task['type'] == 'TRSM':
                # Resolve A (LU factorized diagonal block)
                if task['a_owner'] == rank:
                    a_hmat = get_local_slice_or_matrix(A, task['a'])
                else:
                    a_hmat = recv_requests[(idx, 'a')].wait()
                    
                b_slice = get_local_slice_or_matrix(B, task['b'])
                hMatrixTRSM(side, uplo, task['piv'], a_hmat, b_slice)
                
            elif task['type'] == 'GEMM':
                # Resolve inputs
                if task['a_owner'] == rank:
                    a_hmat = get_local_slice_or_matrix(A, task['a'])
                else:
                    a_hmat = recv_requests[(idx, 'a')].wait()
                    
                if task['b_owner'] == rank:
                    b_hmat = get_local_slice_or_matrix(B, task['b'])
                else:
                    b_hmat = recv_requests[(idx, 'b')].wait()
                    
                c_slice = get_local_slice_or_matrix(B, task['c']) # B is updated in-place
                hMatrixGEMM(-1.0, a_hmat, b_hmat, c_slice)

    # 4. Wait for all outbound sends to complete before returning
    if len(send_requests) > 0:
        from mpi4py import MPI
        MPI.Request.waitall(send_requests)
        
    comm.Barrier()

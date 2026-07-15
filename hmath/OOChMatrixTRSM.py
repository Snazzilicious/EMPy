
from .hMatrixGEMM import hMatrixTRSM, queue_H_TRSM
from execution import execute_OOC_task_list


class OOChMatrixTRSMTask :
    def __init__( self, side, uplo, piv, A, B ):
        self.side = side
        self.uplo = uplo
        self.p = piv
        self.A = A
        self.B = B
        
    def required_data_keys( self ):
        return set([ self.p.get_leaf_data_key(), self.A.get_leaf_data_key(), self.B.get_leaf_data_key() ])
    
    def __call__( self, data_store ):
    
        p_hmat = self.p.get_leaf_data( data_store )
        p = p_hmat.get_dense_data()
        
        A = self.A.get_leaf_data( data_store )
        B = self.B.get_leaf_data( data_store )
    
        hMatrixTRSM( self.side, self.uplo, p, A, B )
        
        return { self.B.get_leaf_data_key() : B }



def OOChMatrixTRSM( side, uplo, piv, A, B ):

    A = A[:,:]
    B = B[:,:]
    
    if not side in ["L","R"] :
        raise ValueError("side must be 'L' or 'R', {side} passed in.")
    if not uplo in ["L","U"] :
        raise ValueError("side must be 'L' or 'U', {uplo} passed in.")
    
    if not A.min_block_size() == B.min_block_size() :
        raise ValueError("Incompatible min_block_sizes")
    
    if A.shape[0] != A.shape[1] :
        raise ValueError(f"Non-square matrix passed to TRSM {A.shape}")
    if side == "L" and A.shape[1] != B.shape[0] :
        raise ValueError(f"Incompatible matrix dimensions {A.shape} {B.shape}")
    elif side == "R" and A.shape[0] != B.shape[1] :
        raise ValueError(f"Incompatible matrix dimensions {B.shape} {A.shape}")
    
    if not A.dtype == B.dtype :
        raise ValueError(f"Mismatch of dtypes {A.dtype} {B.dtype}")
    
    if ( side == "L" and B.shape[1] == 0 ) or ( side == "R" and B.shape[0] == 0 ):
        return
    
    
    job_stack = [ ( "TRSM", piv[:], A, B ) ]
    while len(job_stack) > 0 :
        
        job = job_stack.pop(0)
        
        if job[0] == "GEMM" :
            # TODO Need to append GEMM tasks to this task list
            # May need to update OOChMatrixGEMM to allow this
            # Consider if `tasks` being constructed uniquely per-process
            # makes this easier
            a,b,c = job[1:]
            hMatrixGEMM( -1.0, a, b, c )
        
        else:
            p,a,b = job[1:]
            type_a = a.block_type()
            type_b = b.block_type()
            
            n = a.shape[0]
            if n != a.shape[1] :
                raise AssertionError("Non-square block on diagonal")
            if side == "L" and n != b.shape[0] :
                raise AssertionError(f"Incompatible matrix dimensions {a.shape} {b.shape}")
            if side == "R" and n != b.shape[1] :
                raise AssertionError(f"Incompatible matrix dimensions {a.shape} {b.shape}")
            
            # Trivial case
            if type_b == "Zero" :
                continue
            
            # Base case
            if type_a == "H" and type_b != "H":
                tasks.append([ OOChMatrixTRSMTask( side, uplo, p, a, b ) ])
                        
            # Invalid case
            elif type_a == "Zero" :
                raise ValueError("Rank-deficient diagonal block in GETRF")
            
            # General case
            else:
                job_stack[0:0] = queue_H_TRSM( side, uplo, p, a, b )
    
    # TODO arrange tasks so each process has a unique task graph
    # Ideally minimize cache misses
    arranged_tasks = arrange_OOC_TRSM_tasklist( tasks, data_store )
    
    execute_OOC_task_list( arranged_tasks, data_store )



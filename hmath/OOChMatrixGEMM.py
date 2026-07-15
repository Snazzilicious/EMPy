
from .hMatrixGEMM import hMatrixGEMM, queue_H_GEMM
from execution import execute_OOC_task_list

class OOChMatrixGEMMTask :
    def __init__( self, alpha, A, B, C ):
        self.alpha = alpha
        self.A = A
        self.B = B
        self.C = C
        
    def required_data_keys( self ):
        return set([ self.A.get_leaf_data_key(), self.B.get_leaf_data_key(), self.C.get_leaf_data_key() ])
    
    def __call__( self, data_store ):
    
        A = self.A.get_leaf_data( data_store )
        B = self.B.get_leaf_data( data_store )
        C = self.C.get_leaf_data( data_store )
    
        hMatrixGEMM( self.alpha, A, B, C )
        
        return { self.C.get_leaf_data_key() : C }


# can run this on master then broadcast task list to run - have to match iterators up to hMatrix
# or run on all processes identically
def OOChMatrixGEMM( alpha, A, B, C, data_store, max_rank=None, tol=1e-5, max_task_list_size=2e9 ):

    A = A[:,:]
    B = B[:,:]
    C = C[:,:]

    if not (A.min_block_size() == B.min_block_size() == C.min_block_size()) :
        raise ValueError("Incompatible min_block_sizes")

    if (A.shape[0] != C.shape[0]) or (B.shape[1] != C.shape[1]) or (A.shape[1] != B.shape[0]):
        raise ValueError(f"Incompatible matrix dimensions: {A.shape}, {B.shape}, {C.shape}")
    
    if not (A.dtype == B.dtype == C.dtype) :
        raise ValueError(f"Mismatch of dtypes {A.dtype} {B.dtype} {C.dtype}")
    
    if (C.shape[0] == 0) or (C.shape[1] == 0) :
        return

    tasks=[]

    job_stack = [ ( A, B, C ) ]
    while len(job_stack) > 0 :

        if len(tasks) > max_task_list_size:
            arranged_tasks = arrange_OOC_GEMM_tasklist( tasks, data_store )
            execute_OOC_task_list( arranged_tasks, data_store )
            tasks=[]

        a,b,c = job_stack.pop(0)
        if (a.shape[0] != c.shape[0]) or (b.shape[1] != c.shape[1]) or (a.shape[1] != b.shape[0]):
            raise AssertionError(f"Incompatible matrix dimensions: {a.shape}, {b.shape}, {c.shape}")
        
        type_a = a.block_type()
        type_b = b.block_type()
        type_c = c.block_type()
        
        # Trivial case
        if (type_a == "Zero") or (type_b == "Zero") :
            continue
        
        # Base case
        elif (type_a != "H") and (type_b != "H") and (type_c != "H"):
            tasks.append( OOChMatrixGEMMTask( alpha, a, b, c ) )

        # General case
        else :
            job_stack[0:0] = queue_H_GEMM( a, b, c )
    
    # TODO arrange tasks so each process has a unique task graph
    # Ideally minimize cache misses
    # Consider `tasks` being constructed by each process so 
    # it doesn't need to be arranged/distributed here
    arranged_tasks = arrange_OOC_GEMM_tasklist( tasks, data_store )

    execute_OOC_task_list( arranged_tasks, data_store )


def arrange_OOC_GEMM_tasklist( tasks, data_store ):
    # 1 sort by node of C
    # 2 organize by owner of node of C
    

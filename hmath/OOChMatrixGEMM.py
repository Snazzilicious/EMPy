
from .hMatrixGEMM import hMatrixGEMM, queue_H_GEMM
from EMPy.execution import execute_OOC_task_list
import hashlib

class OOChMatrixGEMMTask :
    def __init__( self, alpha, A, B, C, max_rank=None, tol=1e-5 ):
        self.alpha = alpha
        self.A = A
        self.B = B
        self.C = C
        self.max_rank = max_rank
        self.tol = tol
        
    def required_data_keys( self ):
        return set([ self.A.get_leaf_data_key(), self.B.get_leaf_data_key(), self.C.get_leaf_data_key() ])
    
    def __call__( self, data_store ):
    
        A = self.A.get_leaf_data( data_store )
        B = self.B.get_leaf_data( data_store )
        C = self.C.get_leaf_data( data_store )
    
        hMatrixGEMM( self.alpha, A, B, C, self.max_rank, self.tol )
        
        return { self.C.get_leaf_data_key() : C }


def OOChMatrixGEMM( alpha, A, B, C, data_store, max_rank=None, tol=1e-5 ):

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
    
    arranged_tasks = get_arranged_OOChMatrixGEMM_task_list( alpha, A, B, C, data_store, max_rank, tol )

    execute_OOC_task_list( arranged_tasks, data_store )


def get_arranged_OOChMatrixGEMM_task_list( alpha, A, B, C, data_store, max_rank=None, tol=1e-5 ):

    tasks=[]

    job_stack = [ ( A, B, C ) ]
    while len(job_stack) > 0 :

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
            tasks.append( OOChMatrixGEMMTask( alpha, a, b, c, max_rank, tol ) )

        # General case
        else :
            job_stack[0:0] = queue_H_GEMM( a, b, c )
    
    arranged_tasks = arrange_OOC_GEMM_tasklist( tasks, data_store )

    return arranged_tasks


def get_task_owner(output_key, data_store):
    """
    Determine which rank should execute this task.
    Tasks are assigned to the rank that owns the output block.
    """
    owner_rank = data_store.owner_rank(output_key)

    # Determine "virtual owner" using consistent hashing if no concept of data "ownership"
    if owner_rank is None:
        key_hash = int(hashlib.md5(output_key.encode()).hexdigest(), 16)
        owner_rank = key_hash % data_store.comm.size
    
    return owner_rank
    
def arrange_OOC_GEMM_tasklist(tasks, data_store):
    """Simple version: All tasks in one level (fully parallel)
    since `queue_H_GEMM` generates tasks in a specific order and 
    tasks are assigned to the rank that owns the output C block.
    """
    my_rank = data_store.comm.rank
    my_tasks = [t for t in tasks if get_task_owner(t.C.get_leaf_data_key(), data_store) == my_rank]
    return [my_tasks]  # Single level
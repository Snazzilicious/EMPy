

from .hMatrix_fill import hMatrixFill, queue_H_fill
from execution import execute_OOC_task_list



class OOChMatrixFillTask :
    def __init__( self, A, F ):
        self.A = A
        self.F = F
        
    def required_data_keys( self ):
        return set([ self.A.get_leaf_data_key() ])
    
    def __call__( self, data_store ):
    
        nr, nc = self.A.shape
        A = hMatrix( nr, nc, min_block_size=A.min_block_size, dtype=A.dtype )
    
        hMatrixFill( A, self.F )
        
        return { self.A.get_leaf_data_key() : A }



def OOChMatrixFill( A, F, data_store, tol=1e-5, max_rank=None ):
    
    A = A[:,:]
    (nrows,ncols) = A.shape
    F = F[:nrows,:ncols]

    tasks = []
    
    job_stack = [( A, F )]
    while len(job_stack) > 0 :

        a,f = job_stack.pop(0)
        if a.shape != f.shape:
            raise AssertionError(f"Incompatible matrix dimensions: {a.shape}, {f.shape}")
        
        type_a = a.block_type()
        
        # Trivial case
        if type_a == "Zero" :
            continue
        
        # Base case
        elif type_a != "H" :
            tasks.append( OOChMatrixFillTask( a, f ) )

        # General case
        else :
            job_stack[0:0] = queue_H_fill( a, f )
    
    arranged_tasks = arrange_OOC_Fill_tasklist( tasks, data_store )
    execute_OOC_task_list( arranged_tasks, data_store )
    




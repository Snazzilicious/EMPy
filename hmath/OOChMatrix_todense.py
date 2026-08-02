
import numpy as np
from .hMatrix_todense import hMatrix_todense, queue_H_todense
from EMPy.execution import execute_OOC_task_list

class OOC_todenseTask :
    
    def __init__( self, A, D ):
        self.A = A
        self.D = D
    
    def required_data_keys( self ):
        return set([ self.A.get_leaf_data_key() ])
    
    def __call__( self, data_store ):
        A = self.A.get_leaf_data( data_store )
        hMatrix_todense( A, self.D )
    
    


def OOChMatrix_todense( A, data_store, D=None, root=0 ):
    
    tasks=[[]]

    if data_store.comm.rank == root:
    
        A = A[:,:]
        
        if D is None:
            D = np.zeros( A.shape, dtype=A.dtype )
        
        job_stack = [( A, D )]
        while len(job_stack) > 0 :

            a,d = job_stack.pop(0)
            if a.shape != d.shape:
                raise AssertionError(f"Incompatible matrix dimensions: {a.shape}, {d.shape}")
            
            type_a = a.block_type()
            
            # Trivial case
            if type_a == "Zero" :
                continue
            
            # Base case
            elif type_a != "H" :
                tasks[0].append( OOC_todenseTask( a, d ) )

            # General case
            else :
                job_stack[0:0] = queue_H_todense( a, d )

    execute_OOC_task_list( tasks, data_store )
        
    return D
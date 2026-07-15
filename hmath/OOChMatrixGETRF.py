
from .hMatrixGETRF import hMatrixGETRF, queue_H_GETRF
from execution import execute_OOC_task_list


class OOChMatrixGETRFTask :
    def __init__( self, p, A ):
        self.p = alpha
        self.A = A
        
    def required_data_keys( self ):
        return set([ self.p.get_leaf_data_key(), self.A.get_leaf_data_key() ])
    
    def __call__( self, data_store ):
    
        p_hmat = self.p.get_leaf_data( data_store )
        p = p_hmat.get_dense_data()
        
        A = self.A.get_leaf_data( data_store )
    
        hMatrixGETRF( p, A )
        
        return { self.p.get_leaf_data_key() : p_hmat, self.A.get_leaf_data_key() : A }

    


def OOChMatrixGETRF( piv, A ):

    A = A[:,:]
    
    N = A.shape[0]
    if N != A.shape[1] :
        raise ValueError(f"Cannot factor non-square hMatrix {A.shape}")
    if len(piv) < N:
        raise ValueError("piv not long enough {len(piv)}")

    tasks=[]

    job_stack = [ ( "GETRF", piv[:N], A ) ]
    while len(job_stack) > 0 :
        
        job = job_stack.pop(0)
        
        if job[0] == "TRSM_GEMM" :
            # TODO get these tasks lists some how
            p,a,b,c,d = job[1:]
            hMatrixTRSM( "L", "L", p, a, b )
            hMatrixTRSM( "R", "U", p, a, c )
            hMatrixGEMM( -1.0, c, b, d )
        
        else:
            p,a = job[1:]
            type_a = a.block_type()
            
            n = a.shape[0]
            if n != a.shape[1] :
                raise AssertionError("Non-square block on diagonal")
            if n != len(p) :
                raise AssertionError("pivot array length mismatch")
            
            # Base case
            if type_a == "Leaf" :
                tasks.append( [OOChMatrixGETRFTask( p, a )] )
                        
            # Invalid case
            elif type_a == "Zero" :
                raise ValueError("Rank-deficient diagonal block in GETRF")
            
            # General case
            else:
                job_stack[0:0] = queue_H_GETRF( p, a )
    
    # TODO arrange tasks so each process has a unique task graph
    # Ideally minimize cache misses
    arranged_tasks = arrange_OOC_GETRF_tasklist( tasks, data_store )
    
    execute_OOC_task_list( arranged_tasks, data_store )


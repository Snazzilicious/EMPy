
from .OOChMatrixGEMM import get_arranged_OOChMatrixGEMM_task_list, get_task_owner
from .OOChMatrixTRSM import get_arranged_OOChMatrixTRSM_task_list
from .hMatrixGETRF import hMatrixGETRF, queue_H_GETRF
from execution import execute_OOC_task_list


class OOChMatrixGETRFTask :
    def __init__( self, p, A, max_rank=None, tol=1e-5 ):
        self.p = p
        self.A = A
        self.max_rank = max_rank
        self.tol = tol
        
    def required_data_keys( self ):
        return set([ self.p.get_leaf_data_key(), self.A.get_leaf_data_key() ])
    
    def __call__( self, data_store ):
    
        p_hmat = self.p.get_leaf_data( data_store )
        p = p_hmat.get_dense_data()
        
        A = self.A.get_leaf_data( data_store )
    
        hMatrixGETRF( p, A, self.max_rank, self.tol )
        
        return { self.p.get_leaf_data_key() : p_hmat, self.A.get_leaf_data_key() : A }

    


def OOChMatrixGETRF( piv, A, data_store, max_rank=None, tol=1e-5 ):

    A = A[:,:]
    
    N = A.shape[0]
    if N != A.shape[1] :
        raise ValueError(f"Cannot factor non-square hMatrix {A.shape}")
    if len(piv) < N:
        raise ValueError(f"piv not long enough {len(piv)}")

    arranged_tasks=[]

    job_stack = [ ( "GETRF", piv[:N], A ) ]
    while len(job_stack) > 0 :
        
        job = job_stack.pop(0)
        
        if job[0] == "TRSM_GEMM" :
            p,a,b,c,d = job[1:]
            L_solve_task_graph = get_arranged_OOChMatrixTRSM_task_list( "L", "L", p, a, b, max_rank, tol )
            U_solve_task_graph = get_arranged_OOChMatrixTRSM_task_list( "R", "U", p, a, c, max_rank, tol )
            Schur_task_graph = get_arranged_OOChMatrixGEMM_task_list( -1.0, c, b, d, max_rank, tol )

            arranged_tasks.extend( L_solve_task_graph )
            arranged_tasks.extend( U_solve_task_graph )
            arranged_tasks.extend( Schur_task_graph )
        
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
                if get_task_owner( a.get_leaf_data_key(), data_store ) == data_store.comm.rank:
                    arranged_tasks.append( [OOChMatrixGETRFTask( p, a, max_rank, tol )] )
                else:
                    arranged_tasks.append([])
                        
            # Invalid case
            elif type_a == "Zero" :
                raise ValueError("Rank-deficient diagonal block in GETRF")
            
            # General case
            else:
                job_stack[0:0] = queue_H_GETRF( p, a )
    
    execute_OOC_task_list( arranged_tasks, data_store )


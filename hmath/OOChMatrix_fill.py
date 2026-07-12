
from mpi4py import MPI

from .hMatrix_fill import hMatrixFill, queue_H_fill
from execution import execute_OOC_task_list



class OOChMatrixFillTask :
    def __init__( self, A, F, tol=1e-5, max_rank=None ):
        self.A = A
        self.F = F
        self.tol = tol
        self.max_rank = max_rank
        self.n_elem = 0
        
    def required_data_keys( self ):
        return set([ self.A.get_leaf_data_key() ])
    
    def __call__( self, data_store ):
    
        nr, nc = self.A.shape
        A = hMatrix( nr, nc, min_block_size=A.min_block_size, dtype=A.dtype )
    
        self.n_elem = hMatrixFill( A, self.F, tol=self.tol, max_rank=self.max_rank )
        
        return { self.A.get_leaf_data_key() : A }


def arrange_OOC_Fill_tasklist(tasks, data_store):
    """
    Arrange fill tasks into a leveled task graph for distributed execution.
    
    Assigns tasks to the process that owns the output data for locality.
    Since fill operations have no dependencies between tasks, all tasks
    can execute in a single level.
    
    Arguments:
        tasks: List of OOChMatrixFillTask objects
        data_store: DataStore object with comm attribute for MPI communication
        
    Returns:
        List of lists (task graph) - outer list is levels, inner lists are tasks
        for this process at that level
    """
    # Organize tasks by their output data key
    tasks_by_key = {}
    for task in tasks:
        key = task.A.get_leaf_data_key()
        tasks_by_key[key] = task
    
    # Determine which process owns each data key
    # Distribute keys round-robin across processes
    all_keys = list(tasks_by_key.keys())
    comm = data_store.comm
    rank = comm.rank
    size = comm.size
    
    # Assign tasks to process that owns the output data
    local_tasks = []
    for idx, key in enumerate(all_keys):
        owner_rank = data_store.owner_rank(key) or idx % size  # Round-robin distribution by default
        if owner_rank == rank:
            local_tasks.append(tasks_by_key[key])
    
    # Since fill operations are independent, return single-level task graph
    return [local_tasks]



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
    
    n_elem = 0
    for t in arranged_tasks[0]:
        n_elem += t.n_elem
    data_store.comm.reduce( n_elem, root=0, op=MPI.SUM )
    if rank == 0 :
        print(f"H Matrix compression: {100.0-100.0*(n_elem / (nrows*ncols)):.2f} % - {n_elem} / {(nrows*ncols)} elements")



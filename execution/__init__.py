"""
Execution module for out-of-core task execution.

This module provides utilities for executing task graphs in distributed
environments with MPI support.
"""

from .mpi_execution import execute_OOC_task_list

__all__ = ['execute_OOC_task_list']
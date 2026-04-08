#!/bin/bash

rm -rf test_data
python run_test_plan.py standard_test_plan.json test_data
pytest
#python compare_to_truth.py
#python compare_to_similar.py

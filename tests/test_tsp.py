"""
Unit tests for TSP problem
"""

import pytest
import numpy as np
from src.problems.tsp import TSPProblem


def test_tsp_creation():
    """TSP 문제 생성 테스트"""
    problem = TSPProblem(num_cities=10)
    assert problem.num_cities == 10
    assert problem.name == "TSP"


def test_tsp_instance_generation():
    """TSP 인스턴스 생성 테스트"""
    problem = TSPProblem(num_cities=10)
    problem.generate_instance(seed=42)
    
    assert problem.cities is not None
    assert problem.cities.shape == (10, 2)
    assert problem.distance_matrix is not None
    assert problem.distance_matrix.shape == (10, 10)
    
    # 거리 행렬이 대칭인지
    assert np.allclose(problem.distance_matrix, problem.distance_matrix.T)
    
    # 대각선이 0인지
    assert np.allclose(np.diag(problem.distance_matrix), 0)


def test_tsp_evaluate():
    """TSP 해 평가 테스트"""
    problem = TSPProblem(num_cities=5)
    problem.generate_instance(seed=42)
    
    # 유효한 해
    solution = [0, 1, 2, 3, 4]
    cost = problem.evaluate(solution)
    assert cost > 0
    assert cost != float('inf')
    
    # 무효한 해
    invalid_solution = [0, 1, 2]  # 길이가 다름
    cost = problem.evaluate(invalid_solution)
    assert cost == float('inf')


def test_tsp_validity():
    """TSP 해 유효성 검사 테스트"""
    problem = TSPProblem(num_cities=5)
    
    # 유효한 해
    assert problem.is_valid_solution([0, 1, 2, 3, 4]) == True
    assert problem.is_valid_solution([4, 3, 2, 1, 0]) == True
    
    # 무효한 해
    assert problem.is_valid_solution([0, 1, 2]) == False  # 길이
    assert problem.is_valid_solution([0, 1, 2, 3, 3]) == False  # 중복
    assert problem.is_valid_solution([0, 1, 2, 3, 5]) == False  # 범위 초과


def test_tsp_greedy_solution():
    """TSP 탐욕 알고리즘 테스트"""
    problem = TSPProblem(num_cities=10)
    problem.generate_instance(seed=42)
    
    solution = problem.get_greedy_solution()
    
    assert solution.is_valid == True
    assert solution.cost > 0
    assert len(solution.value) == 10
    assert problem.is_valid_solution(solution.value)


def test_tsp_determinism():
    """같은 시드로 같은 인스턴스 생성되는지 테스트"""
    problem1 = TSPProblem(num_cities=10)
    problem1.generate_instance(seed=42)
    
    problem2 = TSPProblem(num_cities=10)
    problem2.generate_instance(seed=42)
    
    assert np.allclose(problem1.cities, problem2.cities)
    assert np.allclose(problem1.distance_matrix, problem2.distance_matrix)


if __name__ == '__main__':
    pytest.main([__file__, '-v'])

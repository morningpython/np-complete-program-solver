"""
Unit tests for solvers
"""

import pytest
from src.problems.tsp import TSPProblem
from src.solvers.traditional.heuristics import (
    GreedySolver,
    GeneticAlgorithmSolver,
    SimulatedAnnealingSolver
)


@pytest.fixture
def tsp_problem():
    """TSP 문제 픽스처"""
    problem = TSPProblem(num_cities=10)
    problem.generate_instance(seed=42)
    return problem


def test_greedy_solver(tsp_problem):
    """탐욕 솔버 테스트"""
    solver = GreedySolver()
    solution = solver.solve(tsp_problem)
    
    assert solution.is_valid == True
    assert solution.cost > 0
    assert len(solution.value) == tsp_problem.num_cities


def test_genetic_algorithm_solver(tsp_problem):
    """유전 알고리즘 솔버 테스트"""
    solver = GeneticAlgorithmSolver(
        population_size=20,
        generations=10
    )
    solution = solver.solve(tsp_problem)
    
    assert solution.is_valid == True
    assert solution.cost > 0
    assert 'best_cost_history' in solver.stats


def test_simulated_annealing_solver(tsp_problem):
    """담금질 기법 솔버 테스트"""
    solver = SimulatedAnnealingSolver(
        initial_temp=10,
        cooling_rate=0.9,
        min_temp=0.1
    )
    solution = solver.solve(tsp_problem)
    
    assert solution.is_valid == True
    assert solution.cost > 0
    assert 'iterations' in solver.stats


def test_solver_comparison(tsp_problem):
    """솔버 간 비교 테스트"""
    solvers = [
        GreedySolver(),
        GeneticAlgorithmSolver(population_size=20, generations=10),
        SimulatedAnnealingSolver(initial_temp=10, cooling_rate=0.9)
    ]
    
    results = []
    for solver in solvers:
        solution = solver.solve(tsp_problem)
        results.append({
            'solver': solver.name,
            'cost': solution.cost,
            'valid': solution.is_valid
        })
    
    # 모든 솔버가 유효한 해 생성
    assert all(r['valid'] for r in results)
    
    # 모든 비용이 양수
    assert all(r['cost'] > 0 for r in results)


if __name__ == '__main__':
    pytest.main([__file__, '-v'])

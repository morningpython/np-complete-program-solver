"""
SAT 문제 해결 예제
"""

from src.problems.sat import SATProblem
from src.solvers.traditional.heuristics import (
    GeneticAlgorithmSolver,
    SimulatedAnnealingSolver
)


def main():
    print("=" * 70)
    print("SAT 문제 해결 예제")
    print("=" * 70)
    
    # 3-SAT 문제 생성
    num_variables = 20
    num_clauses = 60  # 3배 비율
    
    print(f"\n1. 3-SAT 문제 생성")
    print(f"   변수 수: {num_variables}")
    print(f"   절 수: {num_clauses}")
    
    problem = SATProblem(num_variables=num_variables, num_clauses=num_clauses)
    problem.generate_instance(seed=42, literals_per_clause=3)
    
    # 문제 출력
    print(f"\n2. CNF 형식:")
    print(problem.to_text())
    
    # 솔버들
    solvers = [
        GeneticAlgorithmSolver(population_size=100, generations=200),
        SimulatedAnnealingSolver(initial_temp=10, cooling_rate=0.99)
    ]
    
    print("\n3. 알고리즘으로 해결")
    print("-" * 70)
    
    for solver in solvers:
        print(f"\n   {solver.name}:")
        solution = solver.solve(problem)
        
        num_unsatisfied = int(solution.cost)
        num_satisfied = num_clauses - num_unsatisfied
        
        print(f"     만족한 절: {num_satisfied}/{num_clauses}")
        print(f"     만족 비율: {num_satisfied/num_clauses*100:.1f}%")
        
        if problem.is_satisfiable(solution.value):
            print(f"     ✓ SAT: 모든 절을 만족합니다!")
        else:
            print(f"     × UNSAT: {num_unsatisfied}개 절이 만족되지 않음")
    
    # DIMACS 형식 출력
    print("\n4. DIMACS CNF 형식:")
    print("-" * 70)
    dimacs = problem.to_dimacs()
    lines = dimacs.split('\n')
    for line in lines[:10]:  # 처음 10줄만
        print(f"   {line}")
    if len(lines) > 10:
        print(f"   ... ({len(lines)-10}줄 더)")
    
    print("\n" + "=" * 70)


if __name__ == '__main__':
    main()

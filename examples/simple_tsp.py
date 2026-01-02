"""
간단한 TSP 예제
"""

from src.problems.tsp import TSPProblem
from src.solvers.traditional.heuristics import (
    GreedySolver, 
    GeneticAlgorithmSolver, 
    SimulatedAnnealingSolver
)


def main():
    print("=" * 70)
    print("TSP 문제 해결 예제")
    print("=" * 70)
    
    # 문제 생성
    print("\n1. TSP 문제 생성 (20개 도시)")
    problem = TSPProblem(num_cities=20)
    problem.generate_instance(seed=42)
    
    print(f"   도시 수: {problem.num_cities}")
    print(f"   좌표 범위: [0, 1] × [0, 1]")
    
    # 솔버들
    solvers = [
        GreedySolver(),
        GeneticAlgorithmSolver(population_size=50, generations=100),
        SimulatedAnnealingSolver(initial_temp=100, cooling_rate=0.95)
    ]
    
    print("\n2. 다양한 알고리즘으로 해결")
    print("-" * 70)
    
    results = []
    
    for solver in solvers:
        print(f"\n   {solver.name} 실행 중...")
        solution = solver.solve(problem)
        
        results.append({
            'solver': solver.name,
            'cost': solution.cost,
            'valid': solution.is_valid,
            'time': solver.stats.get('time', 0)
        })
        
        print(f"     총 거리: {solution.cost:.4f}")
        print(f"     유효한 해: {solution.is_valid}")
        if 'time' in solver.stats:
            print(f"     실행 시간: {solver.stats['time']:.4f}초")
    
    # 결과 비교
    print("\n3. 결과 요약")
    print("-" * 70)
    print(f"{'솔버':<25} {'거리':>10} {'시간(초)':>12}")
    print("-" * 70)
    
    for result in results:
        print(f"{result['solver']:<25} {result['cost']:>10.4f} {result['time']:>12.4f}")
    
    # 최고 성능
    best = min(results, key=lambda x: x['cost'])
    fastest = min(results, key=lambda x: x['time'])
    
    print("\n4. 최고 성능")
    print("-" * 70)
    print(f"   최고 품질: {best['solver']} (거리: {best['cost']:.4f})")
    print(f"   최고 속도: {fastest['solver']} (시간: {fastest['time']:.4f}초)")
    
    print("\n" + "=" * 70)
    print("완료!")
    print("=" * 70)


if __name__ == '__main__':
    main()

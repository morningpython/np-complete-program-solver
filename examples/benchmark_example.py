"""
벤치마크 실행 예제
"""

from src.problems.tsp import TSPProblem
from src.problems.sat import SATProblem
from src.problems.graph_coloring import GraphColoringProblem
from src.solvers.traditional.heuristics import (
    GreedySolver,
    GeneticAlgorithmSolver,
    SimulatedAnnealingSolver
)
from src.evaluation.benchmark import Benchmark


def main():
    print("=" * 70)
    print("벤치마크 예제")
    print("=" * 70)
    
    # 다양한 크기의 TSP 문제
    problems = [
        TSPProblem(num_cities=10),
        TSPProblem(num_cities=20),
        TSPProblem(num_cities=30),
    ]
    
    # 솔버들
    solvers = [
        GreedySolver(),
        GeneticAlgorithmSolver(population_size=50, generations=50),
        SimulatedAnnealingSolver(initial_temp=50, cooling_rate=0.95)
    ]
    
    # 벤치마크 실행
    benchmark = Benchmark(output_dir="results/example_benchmark")
    
    print("\n벤치마크 실행 중...\n")
    df = benchmark.run_benchmark(
        problems=problems,
        solvers=solvers,
        num_instances=10
    )
    
    # 결과 시각화
    print("\n시각화 생성 중...")
    benchmark.plot_comparison(df)
    
    # 리포트 생성
    report = benchmark.generate_report(df)
    print("\n" + report)


if __name__ == '__main__':
    main()

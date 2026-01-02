"""
Command Line Interface for NP-Complete Solver
"""

import click
import json
from pathlib import Path
from src.problems.tsp import TSPProblem
from src.problems.sat import SATProblem
from src.problems.graph_coloring import GraphColoringProblem
from src.problems.knapsack import KnapsackProblem
from src.solvers.traditional.heuristics import GreedySolver, GeneticAlgorithmSolver, SimulatedAnnealingSolver
from src.evaluation.benchmark import Benchmark


@click.group()
def cli():
    """NP-Complete 문제 해결 도구"""
    pass


@cli.command()
@click.option('--problem', type=click.Choice(['tsp', 'sat', 'graph-coloring', 'knapsack']),
              required=True, help='문제 타입')
@click.option('--size', type=int, default=20, help='문제 크기')
@click.option('--solver', type=click.Choice(['greedy', 'genetic', 'simulated-annealing']),
              default='greedy', help='사용할 솔버')
@click.option('--seed', type=int, default=42, help='난수 시드')
@click.option('--visualize', is_flag=True, help='결과 시각화')
def solve(problem, size, solver, seed, visualize):
    """단일 문제 해결"""
    click.echo(f"문제: {problem}, 크기: {size}, 솔버: {solver}")
    
    # 문제 생성
    if problem == 'tsp':
        prob = TSPProblem(num_cities=size)
    elif problem == 'sat':
        prob = SATProblem(num_variables=size, num_clauses=size * 3)
    elif problem == 'graph-coloring':
        prob = GraphColoringProblem(num_vertices=size, num_colors=3)
    elif problem == 'knapsack':
        prob = KnapsackProblem(num_items=size, capacity=size * 5.0)
    
    prob.generate_instance(seed=seed)
    
    # 솔버 생성
    if solver == 'greedy':
        slv = GreedySolver()
    elif solver == 'genetic':
        slv = GeneticAlgorithmSolver(population_size=100, generations=100)
    elif solver == 'simulated-annealing':
        slv = SimulatedAnnealingSolver()
    
    # 해결
    click.echo("문제 해결 중...")
    solution = slv.solve(prob)
    
    # 결과 출력
    click.echo(f"\n{'='*60}")
    click.echo(f"결과:")
    click.echo(f"  비용: {solution.cost:.4f}")
    click.echo(f"  유효: {solution.is_valid}")
    click.echo(f"  해: {solution.value[:10]}..." if len(str(solution.value)) > 50 else f"  해: {solution.value}")
    click.echo(f"{'='*60}")
    
    # 통계
    if slv.stats:
        click.echo(f"\n통계:")
        for key, value in slv.stats.items():
            if key not in ['best_cost_history']:
                click.echo(f"  {key}: {value}")
    
    # 시각화
    if visualize and hasattr(prob, 'visualize_solution'):
        click.echo("\n시각화 생성 중...")
        prob.visualize_solution(solution.value)


@cli.command()
@click.option('--problem', type=click.Choice(['tsp', 'sat', 'graph-coloring', 'knapsack']),
              default='tsp', help='문제 타입')
@click.option('--sizes', type=str, default='10,20,30', help='문제 크기들 (쉼표 구분)')
@click.option('--instances', type=int, default=10, help='인스턴스 개수')
@click.option('--output', type=str, default='results', help='결과 저장 디렉토리')
def benchmark(problem, sizes, instances, output):
    """벤치마크 실행"""
    click.echo("벤치마크 시작...")
    
    # 문제 크기 파싱
    size_list = [int(s.strip()) for s in sizes.split(',')]
    
    # 문제 생성
    problems = []
    for size in size_list:
        if problem == 'tsp':
            prob = TSPProblem(num_cities=size)
        elif problem == 'sat':
            prob = SATProblem(num_variables=size, num_clauses=size * 3)
        elif problem == 'graph-coloring':
            prob = GraphColoringProblem(num_vertices=size, num_colors=3)
        elif problem == 'knapsack':
            prob = KnapsackProblem(num_items=size, capacity=size * 5.0)
        
        problems.append(prob)
    
    # 솔버 생성
    solvers = [
        GreedySolver(),
        GeneticAlgorithmSolver(population_size=50, generations=50),
        SimulatedAnnealingSolver(initial_temp=100, cooling_rate=0.95)
    ]
    
    # 벤치마크 실행
    bench = Benchmark(output_dir=output)
    df = bench.run_benchmark(problems, solvers, num_instances=instances)
    
    # 시각화
    click.echo("\n시각화 생성 중...")
    bench.plot_comparison(df)
    
    # 리포트
    report = bench.generate_report(df)
    click.echo("\n" + report)


@cli.command()
@click.option('--problem', type=click.Choice(['tsp', 'sat', 'graph-coloring', 'knapsack']),
              required=True, help='문제 타입')
@click.option('--size', type=int, default=20, help='문제 크기')
@click.option('--seed', type=int, default=42, help='난수 시드')
@click.option('--output', type=str, default='problem_instance.json', help='출력 파일')
def generate(problem, size, seed, output):
    """문제 인스턴스 생성 및 저장"""
    click.echo(f"문제 인스턴스 생성 중: {problem}, 크기={size}, 시드={seed}")
    
    # 문제 생성
    if problem == 'tsp':
        prob = TSPProblem(num_cities=size)
    elif problem == 'sat':
        prob = SATProblem(num_variables=size, num_clauses=size * 3)
    elif problem == 'graph-coloring':
        prob = GraphColoringProblem(num_vertices=size, num_colors=3)
    elif problem == 'knapsack':
        prob = KnapsackProblem(num_items=size, capacity=size * 5.0)
    
    prob.generate_instance(seed=seed)
    
    # 저장
    data = {
        'problem_type': problem,
        'size': size,
        'seed': seed,
        'data': prob.get_metadata()
    }
    
    with open(output, 'w') as f:
        json.dump(data, f, indent=2)
    
    click.echo(f"저장 완료: {output}")
    
    # 문제 정보 출력
    click.echo(f"\n{prob.to_text()}")


@cli.command()
def info():
    """프로젝트 정보"""
    click.echo("=" * 70)
    click.echo("NP-Complete Problem Solver with AI/ML/LLM")
    click.echo("=" * 70)
    click.echo("\n지원하는 문제:")
    click.echo("  - TSP (Traveling Salesman Problem)")
    click.echo("  - SAT (Boolean Satisfiability)")
    click.echo("  - Graph Coloring")
    click.echo("  - Knapsack (0/1)")
    click.echo("\n지원하는 솔버:")
    click.echo("  [전통적 방법]")
    click.echo("    - Greedy Algorithm")
    click.echo("    - Genetic Algorithm")
    click.echo("    - Simulated Annealing")
    click.echo("  [머신러닝]")
    click.echo("    - DQN (Deep Q-Network)")
    click.echo("    - GNN (Graph Neural Network)")
    click.echo("  [LLM]")
    click.echo("    - GPT-4 (Direct, CoT, Few-shot)")
    click.echo("\n사용 예제:")
    click.echo("  $ python -m src.cli solve --problem tsp --size 20 --solver greedy")
    click.echo("  $ python -m src.cli benchmark --problem tsp --sizes 10,20,30")
    click.echo("  $ python -m src.cli generate --problem tsp --size 50 --output my_tsp.json")
    click.echo("=" * 70)


def main():
    """메인 함수"""
    cli()


if __name__ == '__main__':
    main()

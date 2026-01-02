"""
Evaluation framework for comparing different solvers
"""

import time
import json
import pandas as pd
import numpy as np
from typing import List, Dict, Any, Optional
from pathlib import Path
import matplotlib.pyplot as plt
from src.problems.base import Problem, Solution
from src.solvers.base import Solver


class Benchmark:
    """벤치마크 프레임워크"""
    
    def __init__(self, output_dir: str = "results"):
        """
        Args:
            output_dir: 결과 저장 디렉토리
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        self.results = []
    
    def run_benchmark(self,
                     problems: List[Problem],
                     solvers: List[Solver],
                     num_instances: int = 10,
                     seeds: Optional[List[int]] = None) -> pd.DataFrame:
        """
        벤치마크 실행
        
        Args:
            problems: 테스트할 문제들
            solvers: 비교할 솔버들
            num_instances: 인스턴스 개수
            seeds: 시드 리스트
            
        Returns:
            결과 DataFrame
        """
        if seeds is None:
            seeds = list(range(num_instances))
        
        results = []
        
        print("=" * 80)
        print("벤치마크 시작")
        print("=" * 80)
        
        for problem in problems:
            print(f"\n문제: {problem.name} (크기: {problem.size})")
            print("-" * 80)
            
            for solver in solvers:
                print(f"  솔버: {solver.name}")
                
                costs = []
                times = []
                valid_count = 0
                
                for seed in seeds:
                    # 문제 인스턴스 생성
                    problem.generate_instance(seed=seed)
                    
                    # 해 탐색
                    try:
                        start_time = time.time()
                        solution = solver.solve(problem)
                        elapsed_time = time.time() - start_time
                        
                        costs.append(solution.cost)
                        times.append(elapsed_time)
                        
                        if solution.is_valid:
                            valid_count += 1
                    
                    except Exception as e:
                        print(f"    오류 (seed {seed}): {e}")
                        costs.append(float('inf'))
                        times.append(0)
                
                # 통계 계산
                avg_cost = np.mean([c for c in costs if c != float('inf')])
                std_cost = np.std([c for c in costs if c != float('inf')])
                min_cost = np.min(costs)
                max_cost = np.max([c for c in costs if c != float('inf')])
                avg_time = np.mean(times)
                
                result = {
                    'problem': problem.name,
                    'problem_size': problem.size,
                    'solver': solver.name,
                    'avg_cost': avg_cost,
                    'std_cost': std_cost,
                    'min_cost': min_cost,
                    'max_cost': max_cost,
                    'avg_time': avg_time,
                    'valid_ratio': valid_count / num_instances,
                    'num_instances': num_instances
                }
                
                results.append(result)
                
                print(f"    평균 비용: {avg_cost:.4f} ± {std_cost:.4f}")
                print(f"    최소/최대: {min_cost:.4f} / {max_cost:.4f}")
                print(f"    평균 시간: {avg_time:.4f}초")
                print(f"    유효 해 비율: {valid_count}/{num_instances}")
        
        print("\n" + "=" * 80)
        print("벤치마크 완료")
        print("=" * 80)
        
        self.results = results
        df = pd.DataFrame(results)
        
        # 결과 저장
        self.save_results(df)
        
        return df
    
    def save_results(self, df: pd.DataFrame):
        """결과 저장"""
        # CSV로 저장
        csv_path = self.output_dir / "benchmark_results.csv"
        df.to_csv(csv_path, index=False)
        print(f"\n결과 저장: {csv_path}")
        
        # JSON으로도 저장
        json_path = self.output_dir / "benchmark_results.json"
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(self.results, f, indent=2, ensure_ascii=False)
    
    def plot_results(self, df: pd.DataFrame, metric: str = 'avg_cost'):
        """
        결과 시각화
        
        Args:
            df: 결과 DataFrame
            metric: 시각화할 메트릭
        """
        problems = df['problem'].unique()
        
        fig, axes = plt.subplots(1, len(problems), figsize=(6 * len(problems), 5))
        
        if len(problems) == 1:
            axes = [axes]
        
        for idx, problem in enumerate(problems):
            ax = axes[idx]
            problem_df = df[df['problem'] == problem]
            
            solvers = problem_df['solver'].values
            values = problem_df[metric].values
            
            ax.bar(range(len(solvers)), values)
            ax.set_xticks(range(len(solvers)))
            ax.set_xticklabels(solvers, rotation=45, ha='right')
            ax.set_ylabel(metric)
            ax.set_title(f'{problem} - {metric}')
            ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        plot_path = self.output_dir / f"benchmark_{metric}.png"
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        print(f"그래프 저장: {plot_path}")
        plt.show()
    
    def plot_comparison(self, df: pd.DataFrame):
        """솔버 간 비교 그래프"""
        problems = df['problem'].unique()
        solvers = df['solver'].unique()
        
        # 비용 비교
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
        
        # 평균 비용
        for solver in solvers:
            solver_df = df[df['solver'] == solver]
            ax1.plot(range(len(problems)), solver_df['avg_cost'].values, 
                    marker='o', label=solver, linewidth=2)
        
        ax1.set_xticks(range(len(problems)))
        ax1.set_xticklabels(problems, rotation=45, ha='right')
        ax1.set_ylabel('Average Cost')
        ax1.set_title('Solver Performance Comparison')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # 평균 시간
        for solver in solvers:
            solver_df = df[df['solver'] == solver]
            ax2.plot(range(len(problems)), solver_df['avg_time'].values,
                    marker='s', label=solver, linewidth=2)
        
        ax2.set_xticks(range(len(problems)))
        ax2.set_xticklabels(problems, rotation=45, ha='right')
        ax2.set_ylabel('Average Time (seconds)')
        ax2.set_title('Solver Time Comparison')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        plot_path = self.output_dir / "solver_comparison.png"
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        print(f"비교 그래프 저장: {plot_path}")
        plt.show()
    
    def generate_report(self, df: pd.DataFrame) -> str:
        """
        텍스트 리포트 생성
        
        Args:
            df: 결과 DataFrame
            
        Returns:
            리포트 텍스트
        """
        report = []
        report.append("=" * 80)
        report.append("NP-Complete 문제 해결 벤치마크 리포트")
        report.append("=" * 80)
        report.append("")
        
        problems = df['problem'].unique()
        
        for problem in problems:
            problem_df = df[df['problem'] == problem]
            report.append(f"\n문제: {problem}")
            report.append("-" * 80)
            
            # 최고 성능 솔버
            best_solver = problem_df.loc[problem_df['avg_cost'].idxmin()]
            fastest_solver = problem_df.loc[problem_df['avg_time'].idxmin()]
            
            report.append(f"\n최고 품질 솔버: {best_solver['solver']}")
            report.append(f"  - 평균 비용: {best_solver['avg_cost']:.4f}")
            report.append(f"  - 평균 시간: {best_solver['avg_time']:.4f}초")
            
            report.append(f"\n최고 속도 솔버: {fastest_solver['solver']}")
            report.append(f"  - 평균 시간: {fastest_solver['avg_time']:.4f}초")
            report.append(f"  - 평균 비용: {fastest_solver['avg_cost']:.4f}")
            
            report.append("\n모든 솔버 결과:")
            report.append(problem_df.to_string(index=False))
        
        report.append("\n" + "=" * 80)
        
        report_text = "\n".join(report)
        
        # 파일로 저장
        report_path = self.output_dir / "benchmark_report.txt"
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write(report_text)
        
        print(f"\n리포트 저장: {report_path}")
        
        return report_text


class MetricCalculator:
    """성능 메트릭 계산기"""
    
    @staticmethod
    def optimality_gap(solution_cost: float, optimal_cost: float) -> float:
        """최적해 대비 갭"""
        if optimal_cost == 0:
            return float('inf') if solution_cost > 0 else 0.0
        return (solution_cost - optimal_cost) / optimal_cost * 100
    
    @staticmethod
    def success_rate(solutions: List[Solution]) -> float:
        """성공률 (유효한 해 비율)"""
        valid = sum(1 for s in solutions if s.is_valid)
        return valid / len(solutions) if solutions else 0.0
    
    @staticmethod
    def average_quality(solutions: List[Solution]) -> float:
        """평균 품질"""
        costs = [s.cost for s in solutions if s.cost != float('inf')]
        return np.mean(costs) if costs else float('inf')
    
    @staticmethod
    def consistency(solutions: List[Solution]) -> float:
        """일관성 (낮은 분산이 좋음)"""
        costs = [s.cost for s in solutions if s.cost != float('inf')]
        return np.std(costs) if costs else float('inf')

"""
Visualization utilities
"""

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from typing import List, Dict, Any
from pathlib import Path


# 스타일 설정
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 8)
plt.rcParams['font.size'] = 10


def plot_convergence(history: List[float], 
                     title: str = "Convergence",
                     xlabel: str = "Iteration",
                     ylabel: str = "Cost",
                     save_path: str = None):
    """
    알고리즘 수렴 과정 시각화
    
    Args:
        history: 비용 히스토리
        title: 그래프 제목
        xlabel: x축 레이블
        ylabel: y축 레이블
        save_path: 저장 경로 (None이면 저장 안 함)
    """
    plt.figure(figsize=(10, 6))
    
    plt.plot(history, linewidth=2, color='blue', alpha=0.7)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.title(title)
    plt.grid(True, alpha=0.3)
    
    # 최종 값 표시
    final_cost = history[-1]
    plt.axhline(y=final_cost, color='r', linestyle='--', alpha=0.5,
                label=f'Final: {final_cost:.4f}')
    plt.legend()
    
    plt.tight_layout()
    
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    plt.show()


def plot_solution_quality(solutions: Dict[str, List[float]],
                          title: str = "Solution Quality Comparison",
                          save_path: str = None):
    """
    여러 솔버의 해 품질 비교
    
    Args:
        solutions: {solver_name: [costs]} 딕셔너리
        title: 그래프 제목
        save_path: 저장 경로
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    
    # 박스 플롯
    data = [costs for costs in solutions.values()]
    labels = list(solutions.keys())
    
    bp = ax1.boxplot(data, labels=labels, patch_artist=True)
    
    # 색상
    colors = plt.cm.Set3(np.linspace(0, 1, len(data)))
    for patch, color in zip(bp['boxes'], colors):
        patch.set_facecolor(color)
    
    ax1.set_ylabel('Cost')
    ax1.set_title('Distribution of Solution Quality')
    ax1.grid(True, alpha=0.3, axis='y')
    
    # 평균 바 차트
    means = [np.mean(costs) for costs in data]
    stds = [np.std(costs) for costs in data]
    
    x = np.arange(len(labels))
    ax2.bar(x, means, yerr=stds, capsize=5, 
            color=colors, alpha=0.7, edgecolor='black')
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, rotation=45, ha='right')
    ax2.set_ylabel('Average Cost')
    ax2.set_title('Average Solution Quality')
    ax2.grid(True, alpha=0.3, axis='y')
    
    plt.suptitle(title, fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    plt.show()


def plot_time_vs_quality(results: List[Dict[str, Any]],
                        save_path: str = None):
    """
    실행 시간 vs 품질 scatter plot
    
    Args:
        results: [{solver, cost, time}] 리스트
        save_path: 저장 경로
    """
    plt.figure(figsize=(10, 8))
    
    solvers = list(set(r['solver'] for r in results))
    colors = plt.cm.tab10(np.linspace(0, 1, len(solvers)))
    
    for solver, color in zip(solvers, colors):
        solver_results = [r for r in results if r['solver'] == solver]
        times = [r['time'] for r in solver_results]
        costs = [r['cost'] for r in solver_results]
        
        plt.scatter(times, costs, label=solver, 
                   alpha=0.6, s=100, color=color, edgecolors='black')
    
    plt.xlabel('Time (seconds)')
    plt.ylabel('Solution Cost')
    plt.title('Time vs Quality Trade-off')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    plt.show()


def plot_scaling(problem_sizes: List[int],
                avg_costs: Dict[str, List[float]],
                title: str = "Scalability Analysis",
                save_path: str = None):
    """
    문제 크기에 따른 성능 분석
    
    Args:
        problem_sizes: 문제 크기 리스트
        avg_costs: {solver: [costs]} 딕셔너리
        title: 그래프 제목
        save_path: 저장 경로
    """
    plt.figure(figsize=(10, 6))
    
    for solver, costs in avg_costs.items():
        plt.plot(problem_sizes, costs, marker='o', 
                linewidth=2, markersize=8, label=solver)
    
    plt.xlabel('Problem Size')
    plt.ylabel('Average Cost')
    plt.title(title)
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    plt.show()

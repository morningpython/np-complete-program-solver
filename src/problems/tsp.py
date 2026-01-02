"""
Traveling Salesman Problem (TSP) - 외판원 문제
"""

from typing import List, Optional, Tuple
import numpy as np
from src.problems.base import Problem, Solution


class TSPProblem(Problem):
    """외판원 문제 (Traveling Salesman Problem)"""
    
    def __init__(self, num_cities: int):
        """
        Args:
            num_cities: 도시 개수
        """
        super().__init__("TSP", num_cities)
        self.num_cities = num_cities
        self.cities: Optional[np.ndarray] = None  # (num_cities, 2) - x, y 좌표
        self.distance_matrix: Optional[np.ndarray] = None  # (num_cities, num_cities)
    
    def generate_instance(self, seed: Optional[int] = None) -> None:
        """무작위 TSP 인스턴스 생성"""
        if seed is not None:
            np.random.seed(seed)
        
        # 2D 평면에 도시들을 무작위 배치
        self.cities = np.random.rand(self.num_cities, 2)
        
        # 거리 행렬 계산 (유클리드 거리)
        self.distance_matrix = np.zeros((self.num_cities, self.num_cities))
        for i in range(self.num_cities):
            for j in range(i + 1, self.num_cities):
                dist = np.linalg.norm(self.cities[i] - self.cities[j])
                self.distance_matrix[i, j] = dist
                self.distance_matrix[j, i] = dist
        
        self.data = {
            'cities': self.cities,
            'distance_matrix': self.distance_matrix
        }
    
    def evaluate(self, solution: List[int]) -> float:
        """
        경로의 총 거리 계산
        
        Args:
            solution: 도시 방문 순서 (0부터 시작하는 인덱스 리스트)
            
        Returns:
            총 이동 거리
        """
        if not self.is_valid_solution(solution):
            return float('inf')
        
        total_distance = 0.0
        for i in range(len(solution)):
            from_city = solution[i]
            to_city = solution[(i + 1) % len(solution)]  # 마지막은 시작점으로
            total_distance += self.distance_matrix[from_city, to_city]
        
        return total_distance
    
    def is_valid_solution(self, solution: List[int]) -> bool:
        """
        해가 유효한 TSP 투어인지 확인
        
        Args:
            solution: 검증할 경로
            
        Returns:
            유효하면 True
        """
        if not isinstance(solution, (list, np.ndarray)):
            return False
        
        if len(solution) != self.num_cities:
            return False
        
        # 모든 도시가 정확히 한 번씩 방문되는지 확인
        return set(solution) == set(range(self.num_cities))
    
    def get_state_representation(self) -> np.ndarray:
        """
        ML 모델용 상태 표현
        
        Returns:
            정규화된 거리 행렬 (평탄화)
        """
        if self.distance_matrix is None:
            raise ValueError("문제 인스턴스가 생성되지 않았습니다.")
        
        # 거리 행렬을 정규화하고 평탄화
        normalized = self.distance_matrix / np.max(self.distance_matrix)
        return normalized.flatten()
    
    def to_text(self) -> str:
        """
        LLM용 텍스트 표현
        
        Returns:
            문제 설명 텍스트
        """
        if self.cities is None:
            return f"TSP 문제: {self.num_cities}개 도시 (미생성)"
        
        text = f"외판원 문제 (TSP)\n"
        text += f"도시 개수: {self.num_cities}\n\n"
        text += "도시 좌표:\n"
        for i, (x, y) in enumerate(self.cities):
            text += f"  도시 {i}: ({x:.4f}, {y:.4f})\n"
        
        text += "\n거리 행렬 (일부):\n"
        show_cities = min(5, self.num_cities)
        text += "    " + "  ".join(f"{i:6d}" for i in range(show_cities)) + "\n"
        for i in range(show_cities):
            text += f"{i:2d}: " + "  ".join(f"{self.distance_matrix[i, j]:6.3f}" 
                                            for j in range(show_cities)) + "\n"
        
        if self.num_cities > show_cities:
            text += f"... ({self.num_cities - show_cities}개 도시 더)\n"
        
        return text
    
    def get_greedy_solution(self) -> Solution:
        """
        탐욕 알고리즘으로 근사해 구하기
        
        Returns:
            탐욕 알고리즘 해
        """
        if self.distance_matrix is None:
            raise ValueError("문제 인스턴스가 생성되지 않았습니다.")
        
        # 가장 가까운 이웃 방문 (Nearest Neighbor Heuristic)
        path = [0]  # 도시 0에서 시작
        unvisited = set(range(1, self.num_cities))
        
        while unvisited:
            current = path[-1]
            # 가장 가까운 미방문 도시 찾기
            nearest = min(unvisited, 
                         key=lambda city: self.distance_matrix[current, city])
            path.append(nearest)
            unvisited.remove(nearest)
        
        cost = self.evaluate(path)
        return Solution(value=path, cost=cost, is_valid=True,
                       metadata={'method': 'greedy_nearest_neighbor'})
    
    def visualize_solution(self, solution: List[int]) -> None:
        """
        해를 시각화 (matplotlib 필요)
        
        Args:
            solution: 시각화할 경로
        """
        try:
            import matplotlib.pyplot as plt
        except ImportError:
            print("matplotlib가 설치되지 않았습니다.")
            return
        
        if self.cities is None:
            print("문제 인스턴스가 생성되지 않았습니다.")
            return
        
        plt.figure(figsize=(10, 8))
        
        # 도시 표시
        plt.scatter(self.cities[:, 0], self.cities[:, 1], 
                   c='red', s=100, zorder=2)
        
        # 도시 번호 표시
        for i, (x, y) in enumerate(self.cities):
            plt.annotate(str(i), (x, y), 
                        xytext=(5, 5), textcoords='offset points')
        
        # 경로 표시
        if solution:
            path_cities = self.cities[solution + [solution[0]]]
            plt.plot(path_cities[:, 0], path_cities[:, 1], 
                    'b-', linewidth=2, alpha=0.7, zorder=1)
        
        cost = self.evaluate(solution)
        plt.title(f'TSP Solution (Distance: {cost:.4f})')
        plt.xlabel('X')
        plt.ylabel('Y')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()

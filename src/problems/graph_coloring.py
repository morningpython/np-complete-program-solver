"""
Graph Coloring Problem
"""

from typing import Dict, List, Optional, Set, Tuple
import numpy as np
import networkx as nx
from src.problems.base import Problem, Solution


class GraphColoringProblem(Problem):
    """그래프 색칠 문제 (Graph Coloring Problem)"""
    
    def __init__(self, num_vertices: int, num_colors: int):
        """
        Args:
            num_vertices: 정점 개수
            num_colors: 사용 가능한 색상 개수
        """
        super().__init__("GraphColoring", num_vertices)
        self.num_vertices = num_vertices
        self.num_colors = num_colors
        self.graph: Optional[nx.Graph] = None
        self.adjacency_matrix: Optional[np.ndarray] = None
    
    def generate_instance(self, seed: Optional[int] = None,
                         edge_probability: float = 0.3) -> None:
        """
        무작위 그래프 생성 (Erdős–Rényi 모델)
        
        Args:
            seed: 난수 시드
            edge_probability: 간선 생성 확률
        """
        if seed is not None:
            np.random.seed(seed)
        
        # 무작위 그래프 생성
        self.graph = nx.erdos_renyi_graph(self.num_vertices, edge_probability, seed=seed)
        
        # 인접 행렬
        self.adjacency_matrix = nx.to_numpy_array(self.graph)
        
        self.data = {
            'graph': self.graph,
            'adjacency_matrix': self.adjacency_matrix,
            'num_edges': self.graph.number_of_edges()
        }
    
    def evaluate(self, solution: List[int]) -> float:
        """
        색칠의 품질 평가 (충돌하는 간선 개수)
        
        Args:
            solution: 각 정점의 색상 (0부터 num_colors-1)
            
        Returns:
            색상이 같은 인접 정점 쌍의 개수
        """
        if not self.is_valid_solution(solution):
            return float('inf')
        
        conflicts = 0
        for u, v in self.graph.edges():
            if solution[u] == solution[v]:
                conflicts += 1
        
        return float(conflicts)
    
    def is_valid_solution(self, solution: List[int]) -> bool:
        """
        해가 유효한지 확인
        
        Args:
            solution: 검증할 색칠
            
        Returns:
            유효하면 True
        """
        if not isinstance(solution, (list, np.ndarray)):
            return False
        
        if len(solution) != self.num_vertices:
            return False
        
        # 모든 색상이 범위 내인지 확인
        return all(0 <= color < self.num_colors for color in solution)
    
    def is_proper_coloring(self, solution: List[int]) -> bool:
        """
        적절한 색칠인지 확인 (인접한 정점은 다른 색)
        
        Args:
            solution: 색칠
            
        Returns:
            적절하면 True
        """
        return self.evaluate(solution) == 0
    
    def get_state_representation(self) -> np.ndarray:
        """
        ML 모델용 상태 표현
        
        Returns:
            인접 행렬과 차수 정보
        """
        if self.graph is None:
            raise ValueError("문제 인스턴스가 생성되지 않았습니다.")
        
        # 인접 행렬
        adj = self.adjacency_matrix.flatten()
        
        # 정점 차수
        degrees = np.array([self.graph.degree(v) for v in self.graph.nodes()])
        degrees = degrees / np.max(degrees) if np.max(degrees) > 0 else degrees
        
        return np.concatenate([adj, degrees])
    
    def to_text(self) -> str:
        """
        LLM용 텍스트 표현
        
        Returns:
            문제 설명 텍스트
        """
        if self.graph is None:
            return f"그래프 색칠 문제: {self.num_vertices}개 정점, {self.num_colors}색 (미생성)"
        
        text = f"그래프 색칠 문제 (Graph Coloring)\n"
        text += f"정점 개수: {self.num_vertices}\n"
        text += f"간선 개수: {self.graph.number_of_edges()}\n"
        text += f"사용 가능한 색상: {self.num_colors}\n\n"
        
        text += "간선 목록:\n"
        edges = list(self.graph.edges())
        show_edges = min(20, len(edges))
        for u, v in edges[:show_edges]:
            text += f"  {u} -- {v}\n"
        
        if len(edges) > show_edges:
            text += f"... ({len(edges) - show_edges}개 간선 더)\n"
        
        return text
    
    def get_greedy_solution(self) -> Solution:
        """
        탐욕 알고리즘으로 색칠
        
        Returns:
            탐욕 알고리즘 해
        """
        if self.graph is None:
            raise ValueError("문제 인스턴스가 생성되지 않았습니다.")
        
        coloring = [-1] * self.num_vertices
        
        # 차수가 높은 정점부터 처리
        vertices = sorted(self.graph.nodes(), 
                         key=lambda v: self.graph.degree(v), 
                         reverse=True)
        
        for v in vertices:
            # 이웃들이 사용하는 색상 찾기
            neighbor_colors = {
                coloring[u] for u in self.graph.neighbors(v)
                if coloring[u] != -1
            }
            
            # 사용 가능한 가장 작은 색상 선택
            for color in range(self.num_colors):
                if color not in neighbor_colors:
                    coloring[v] = color
                    break
            else:
                # 사용 가능한 색상이 없으면 첫 번째 색상 사용 (충돌 발생)
                coloring[v] = 0
        
        cost = self.evaluate(coloring)
        return Solution(
            value=coloring,
            cost=cost,
            is_valid=True,
            metadata={
                'method': 'greedy',
                'proper_coloring': cost == 0
            }
        )
    
    def visualize_solution(self, solution: List[int]) -> None:
        """
        해를 시각화
        
        Args:
            solution: 시각화할 색칠
        """
        try:
            import matplotlib.pyplot as plt
        except ImportError:
            print("matplotlib가 설치되지 않았습니다.")
            return
        
        if self.graph is None:
            print("문제 인스턴스가 생성되지 않았습니다.")
            return
        
        plt.figure(figsize=(12, 10))
        
        # 레이아웃
        pos = nx.spring_layout(self.graph, seed=42)
        
        # 색상 맵
        colors = ['red', 'blue', 'green', 'yellow', 'purple', 
                 'orange', 'pink', 'brown', 'gray', 'cyan']
        node_colors = [colors[solution[v] % len(colors)] for v in self.graph.nodes()]
        
        # 그래프 그리기
        nx.draw(self.graph, pos, 
                node_color=node_colors,
                node_size=500,
                with_labels=True,
                font_size=10,
                font_weight='bold',
                edge_color='gray',
                width=2,
                alpha=0.7)
        
        cost = self.evaluate(solution)
        plt.title(f'Graph Coloring (Conflicts: {int(cost)})')
        plt.tight_layout()
        plt.show()

"""
Graph Neural Network (GNN) based solver
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
from typing import Tuple, List, Optional
from src.problems.base import Problem, Solution
from src.solvers.base import Solver

try:
    import torch_geometric
    from torch_geometric.nn import GCNConv, GATConv, global_mean_pool
    from torch_geometric.data import Data, Batch
    GNN_AVAILABLE = True
except ImportError:
    GNN_AVAILABLE = False


if GNN_AVAILABLE:
    class GNNModel(nn.Module):
        """Graph Neural Network 모델"""
        
        def __init__(self, node_features: int, hidden_dim: int = 64, output_dim: int = 1):
            """
            Args:
                node_features: 노드 특징 차원
                hidden_dim: 은닉층 차원
                output_dim: 출력 차원
            """
            super(GNNModel, self).__init__()
            
            # Graph Attention Network layers
            self.conv1 = GATConv(node_features, hidden_dim, heads=4, concat=True)
            self.conv2 = GATConv(hidden_dim * 4, hidden_dim, heads=4, concat=True)
            self.conv3 = GATConv(hidden_dim * 4, hidden_dim, heads=1, concat=False)
            
            # Output layers
            self.fc1 = nn.Linear(hidden_dim, hidden_dim // 2)
            self.fc2 = nn.Linear(hidden_dim // 2, output_dim)
        
        def forward(self, data):
            x, edge_index, batch = data.x, data.edge_index, data.batch
            
            # GNN layers
            x = F.elu(self.conv1(x, edge_index))
            x = F.dropout(x, p=0.2, training=self.training)
            
            x = F.elu(self.conv2(x, edge_index))
            x = F.dropout(x, p=0.2, training=self.training)
            
            x = F.elu(self.conv3(x, edge_index))
            
            # Node-level output
            x = F.relu(self.fc1(x))
            x = self.fc2(x)
            
            return x


class GNNSolver(Solver):
    """GNN 기반 솔버 (그래프 문제용)"""
    
    def __init__(self, 
                 hidden_dim: int = 64,
                 lr: float = 0.001,
                 epochs: int = 100):
        """
        Args:
            hidden_dim: 은닉층 차원
            lr: 학습률
            epochs: 학습 에포크
        """
        super().__init__("GNN")
        
        if not GNN_AVAILABLE:
            raise ImportError(
                "PyTorch Geometric가 설치되지 않았습니다. "
                "pip install torch-geometric 으로 설치하세요."
            )
        
        self.hidden_dim = hidden_dim
        self.lr = lr
        self.epochs = epochs
        
        self.model = None
        self.optimizer = None
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    def train(self, problem: Problem, num_instances: int = 1000):
        """
        GNN 학습
        
        Args:
            problem: 학습할 문제
            num_instances: 학습 인스턴스 개수
        """
        # 모델 초기화
        node_features = self._get_node_features_dim(problem)
        self.model = GNNModel(node_features, self.hidden_dim).to(self.device)
        self.optimizer = optim.Adam(self.model.parameters(), lr=self.lr)
        
        train_data = []
        
        # 학습 데이터 생성
        print(f"학습 데이터 생성 중... ({num_instances}개 인스턴스)")
        for i in range(num_instances):
            problem.generate_instance(seed=i)
            graph_data = self._problem_to_graph(problem)
            
            # 레이블: 탐욕 알고리즘 또는 최적해
            if hasattr(problem, 'get_greedy_solution'):
                solution = problem.get_greedy_solution()
                labels = self._solution_to_labels(solution.value, problem)
            else:
                labels = torch.zeros(problem.size)
            
            graph_data.y = labels
            train_data.append(graph_data)
        
        # 학습
        print("GNN 학습 시작...")
        for epoch in range(self.epochs):
            self.model.train()
            total_loss = 0
            
            for data in train_data:
                data = data.to(self.device)
                
                self.optimizer.zero_grad()
                out = self.model(data).squeeze()
                
                # 문제 타입에 따라 다른 손실 함수
                if problem.name == "GraphColoring":
                    loss = F.cross_entropy(out.unsqueeze(0), 
                                          data.y.long().unsqueeze(0))
                else:
                    loss = F.mse_loss(out, data.y)
                
                loss.backward()
                self.optimizer.step()
                
                total_loss += loss.item()
            
            if (epoch + 1) % 10 == 0:
                avg_loss = total_loss / len(train_data)
                print(f"Epoch {epoch + 1}/{self.epochs}, Loss: {avg_loss:.4f}")
        
        print("학습 완료!")
        self.stats['training_loss'] = total_loss / len(train_data)
    
    def solve(self, problem: Problem, **kwargs) -> Solution:
        """
        학습된 GNN으로 문제 해결
        
        Args:
            problem: 해결할 문제
            
        Returns:
            해
        """
        if self.model is None:
            raise ValueError("모델이 학습되지 않았습니다. train() 먼저 호출하세요.")
        
        self.model.eval()
        
        graph_data = self._problem_to_graph(problem).to(self.device)
        
        with torch.no_grad():
            predictions = self.model(graph_data).squeeze()
        
        # 예측을 해로 변환
        solution = self._predictions_to_solution(predictions, problem)
        cost = problem.evaluate(solution)
        
        return Solution(
            value=solution,
            cost=cost,
            is_valid=problem.is_valid_solution(solution),
            metadata={'method': 'gnn'}
        )
    
    def _problem_to_graph(self, problem: Problem) -> Data:
        """문제를 그래프 데이터로 변환"""
        if problem.name == "TSP":
            # TSP: 완전 그래프
            num_nodes = problem.size
            
            # 노드 특징: 좌표
            x = torch.FloatTensor(problem.cities)
            
            # 간선: 완전 그래프
            edge_index = []
            edge_attr = []
            for i in range(num_nodes):
                for j in range(num_nodes):
                    if i != j:
                        edge_index.append([i, j])
                        edge_attr.append([problem.distance_matrix[i, j]])
            
            edge_index = torch.LongTensor(edge_index).t()
            edge_attr = torch.FloatTensor(edge_attr)
            
            return Data(x=x, edge_index=edge_index, edge_attr=edge_attr)
        
        elif problem.name == "GraphColoring":
            # 그래프 색칠: 주어진 그래프 사용
            import networkx as nx
            
            num_nodes = problem.size
            
            # 노드 특징: 차수
            degrees = [problem.graph.degree(v) for v in range(num_nodes)]
            x = torch.FloatTensor([[d] for d in degrees])
            
            # 간선
            edges = list(problem.graph.edges())
            edge_index = torch.LongTensor(edges).t()
            
            # 양방향으로
            edge_index = torch.cat([edge_index, edge_index.flip(0)], dim=1)
            
            return Data(x=x, edge_index=edge_index)
        
        else:
            raise NotImplementedError(f"{problem.name}에 대한 그래프 변환이 구현되지 않았습니다.")
    
    def _get_node_features_dim(self, problem: Problem) -> int:
        """노드 특징 차원 반환"""
        if problem.name == "TSP":
            return 2  # x, y 좌표
        elif problem.name == "GraphColoring":
            return 1  # 차수
        else:
            return 1
    
    def _solution_to_labels(self, solution: List, problem: Problem) -> torch.Tensor:
        """해를 레이블로 변환"""
        if problem.name == "TSP":
            # TSP: 방문 순서를 순서 인코딩
            labels = torch.zeros(problem.size)
            for order, city in enumerate(solution):
                labels[city] = order / problem.size
            return labels
        elif problem.name == "GraphColoring":
            # 그래프 색칠: 색상
            return torch.LongTensor(solution)
        else:
            return torch.FloatTensor(solution)
    
    def _predictions_to_solution(self, predictions: torch.Tensor, problem: Problem) -> List:
        """예측을 해로 변환"""
        if problem.name == "TSP":
            # 예측값을 방문 순서로 변환
            order = predictions.argsort().cpu().numpy()
            return order.tolist()
        elif problem.name == "GraphColoring":
            # 예측값을 색상으로 변환
            colors = predictions.argmax(dim=-1).cpu().numpy() if len(predictions.shape) > 1 else \
                    (predictions % problem.num_colors).long().cpu().numpy()
            return colors.tolist()
        else:
            return predictions.cpu().numpy().tolist()

else:
    # torch_geometric가 없을 때의 더미 클래스
    class GNNSolver(Solver):
        def __init__(self, *args, **kwargs):
            super().__init__("GNN")
            raise ImportError(
                "PyTorch Geometric가 설치되지 않았습니다. "
                "pip install torch-geometric 으로 설치하세요."
            )
        
        def solve(self, problem: Problem, **kwargs) -> Solution:
            raise NotImplementedError()

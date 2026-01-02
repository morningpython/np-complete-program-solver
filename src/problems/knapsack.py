"""
Knapsack Problem (0/1 Knapsack)
"""

from typing import List, Optional, Tuple
import numpy as np
from src.problems.base import Problem, Solution


class KnapsackProblem(Problem):
    """배낭 문제 (0/1 Knapsack Problem)"""
    
    def __init__(self, num_items: int, capacity: float):
        """
        Args:
            num_items: 아이템 개수
            capacity: 배낭 용량
        """
        super().__init__("Knapsack", num_items)
        self.num_items = num_items
        self.capacity = capacity
        self.weights: Optional[np.ndarray] = None
        self.values: Optional[np.ndarray] = None
    
    def generate_instance(self, seed: Optional[int] = None) -> None:
        """
        무작위 배낭 문제 인스턴스 생성
        
        Args:
            seed: 난수 시드
        """
        if seed is not None:
            np.random.seed(seed)
        
        # 무게: 1에서 capacity/2 사이의 무작위 값
        self.weights = np.random.uniform(1, self.capacity / 2, self.num_items)
        
        # 가치: 무게와 상관관계가 있지만 노이즈 포함
        self.values = self.weights * np.random.uniform(0.8, 1.2, self.num_items)
        
        self.data = {
            'weights': self.weights,
            'values': self.values,
            'capacity': self.capacity
        }
    
    def evaluate(self, solution: List[bool]) -> float:
        """
        해의 품질 평가 (음수 가치, 최소화 문제로 변환)
        
        Args:
            solution: 아이템 선택 (True/False 리스트)
            
        Returns:
            음수 가치 (용량 초과 시 패널티)
        """
        if not self.is_valid_solution(solution):
            return float('inf')
        
        total_weight = np.sum(self.weights[solution])
        total_value = np.sum(self.values[solution])
        
        # 용량 초과 시 큰 패널티
        if total_weight > self.capacity:
            penalty = (total_weight - self.capacity) * np.max(self.values) * 10
            return penalty
        
        # 가치는 최대화하므로 음수로 반환 (최소화 문제로)
        return -total_value
    
    def is_valid_solution(self, solution: List[bool]) -> bool:
        """
        해가 유효한지 확인
        
        Args:
            solution: 검증할 선택
            
        Returns:
            유효하면 True
        """
        if not isinstance(solution, (list, np.ndarray)):
            return False
        
        if len(solution) != self.num_items:
            return False
        
        return all(isinstance(x, (bool, np.bool_)) for x in solution)
    
    def is_feasible(self, solution: List[bool]) -> bool:
        """
        해가 용량 제약을 만족하는지 확인
        
        Args:
            solution: 아이템 선택
            
        Returns:
            용량 제약을 만족하면 True
        """
        if not self.is_valid_solution(solution):
            return False
        
        total_weight = np.sum(self.weights[solution])
        return total_weight <= self.capacity
    
    def get_state_representation(self) -> np.ndarray:
        """
        ML 모델용 상태 표현
        
        Returns:
            정규화된 무게와 가치
        """
        if self.weights is None or self.values is None:
            raise ValueError("문제 인스턴스가 생성되지 않았습니다.")
        
        # 무게와 가치를 정규화
        norm_weights = self.weights / self.capacity
        norm_values = self.values / np.max(self.values)
        
        return np.column_stack([norm_weights, norm_values]).flatten()
    
    def to_text(self) -> str:
        """
        LLM용 텍스트 표현
        
        Returns:
            문제 설명 텍스트
        """
        if self.weights is None or self.values is None:
            return f"배낭 문제: {self.num_items}개 아이템, 용량 {self.capacity} (미생성)"
        
        text = f"배낭 문제 (0/1 Knapsack)\n"
        text += f"아이템 개수: {self.num_items}\n"
        text += f"배낭 용량: {self.capacity:.2f}\n\n"
        text += "아이템 목록:\n"
        text += f"{'ID':>3} {'무게':>8} {'가치':>8} {'가치/무게':>10}\n"
        text += "-" * 35 + "\n"
        
        show_items = min(10, self.num_items)
        for i in range(show_items):
            ratio = self.values[i] / self.weights[i]
            text += f"{i:3d} {self.weights[i]:8.2f} {self.values[i]:8.2f} {ratio:10.4f}\n"
        
        if self.num_items > show_items:
            text += f"... ({self.num_items - show_items}개 아이템 더)\n"
        
        return text
    
    def get_greedy_solution(self) -> Solution:
        """
        탐욕 알고리즘 (가치/무게 비율 기반)
        
        Returns:
            탐욕 알고리즘 해
        """
        if self.weights is None or self.values is None:
            raise ValueError("문제 인스턴스가 생성되지 않았습니다.")
        
        # 가치/무게 비율로 정렬
        ratios = self.values / self.weights
        sorted_indices = np.argsort(ratios)[::-1]  # 내림차순
        
        selection = [False] * self.num_items
        current_weight = 0.0
        
        for idx in sorted_indices:
            if current_weight + self.weights[idx] <= self.capacity:
                selection[idx] = True
                current_weight += self.weights[idx]
        
        cost = self.evaluate(selection)
        total_weight = np.sum(self.weights[selection])
        total_value = -cost if cost != float('inf') else 0
        
        return Solution(
            value=selection,
            cost=cost,
            is_valid=True,
            metadata={
                'method': 'greedy_ratio',
                'total_weight': total_weight,
                'total_value': total_value,
                'num_selected': sum(selection)
            }
        )
    
    def get_dp_solution(self) -> Solution:
        """
        동적 프로그래밍으로 최적해 구하기
        (작은 문제에만 사용 가능)
        
        Returns:
            최적해
        """
        if self.weights is None or self.values is None:
            raise ValueError("문제 인스턴스가 생성되지 않았습니다.")
        
        # 무게를 정수로 스케일링
        scale = 100
        scaled_weights = (self.weights * scale).astype(int)
        scaled_capacity = int(self.capacity * scale)
        
        # DP 테이블
        n = self.num_items
        dp = np.zeros((n + 1, scaled_capacity + 1))
        
        # DP 계산
        for i in range(1, n + 1):
            for w in range(scaled_capacity + 1):
                # 아이템 i-1을 넣지 않는 경우
                dp[i][w] = dp[i-1][w]
                
                # 아이템 i-1을 넣는 경우
                if scaled_weights[i-1] <= w:
                    dp[i][w] = max(dp[i][w], 
                                  dp[i-1][w - scaled_weights[i-1]] + self.values[i-1])
        
        # 역추적
        selection = [False] * n
        w = scaled_capacity
        for i in range(n, 0, -1):
            if dp[i][w] != dp[i-1][w]:
                selection[i-1] = True
                w -= scaled_weights[i-1]
        
        cost = self.evaluate(selection)
        return Solution(
            value=selection,
            cost=cost,
            is_valid=True,
            metadata={'method': 'dynamic_programming', 'optimal': True}
        )

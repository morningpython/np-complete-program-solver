"""
Base class for all solvers
"""

from abc import ABC, abstractmethod
from typing import Any, Dict, Optional
from src.problems.base import Problem, Solution


class Solver(ABC):
    """문제 해결 알고리즘의 기본 클래스"""
    
    def __init__(self, name: str):
        """
        Args:
            name: 솔버 이름
        """
        self.name = name
        self.stats: Dict[str, Any] = {}
    
    @abstractmethod
    def solve(self, problem: Problem, **kwargs) -> Solution:
        """
        문제를 해결
        
        Args:
            problem: 해결할 문제
            **kwargs: 추가 파라미터
            
        Returns:
            해
        """
        pass
    
    def get_stats(self) -> Dict[str, Any]:
        """
        솔버 통계 반환
        
        Returns:
            통계 정보
        """
        return self.stats.copy()
    
    def reset_stats(self) -> None:
        """통계 초기화"""
        self.stats = {}
    
    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(name='{self.name}')"

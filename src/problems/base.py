"""
Base classes for NP-complete problems
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Dict, List, Optional
import numpy as np


@dataclass
class Solution:
    """문제의 해를 표현하는 클래스"""
    
    value: Any  # 해의 값 (경로, 할당 등)
    cost: float  # 해의 비용/품질
    is_valid: bool = True  # 해가 유효한지 여부
    metadata: Dict[str, Any] = None  # 추가 정보
    
    def __post_init__(self):
        if self.metadata is None:
            self.metadata = {}


class Problem(ABC):
    """NP-complete 문제의 기본 클래스"""
    
    def __init__(self, name: str, size: int):
        """
        Args:
            name: 문제 이름
            size: 문제 크기 (노드 수, 변수 수 등)
        """
        self.name = name
        self.size = size
        self.data = None
    
    @abstractmethod
    def generate_instance(self, seed: Optional[int] = None) -> None:
        """
        문제 인스턴스 생성
        
        Args:
            seed: 난수 시드
        """
        pass
    
    @abstractmethod
    def evaluate(self, solution: Any) -> float:
        """
        해의 품질 평가
        
        Args:
            solution: 평가할 해
            
        Returns:
            해의 비용 (작을수록 좋음)
        """
        pass
    
    @abstractmethod
    def is_valid_solution(self, solution: Any) -> bool:
        """
        해가 유효한지 검증
        
        Args:
            solution: 검증할 해
            
        Returns:
            유효하면 True
        """
        pass
    
    @abstractmethod
    def get_state_representation(self) -> np.ndarray:
        """
        문제를 ML 모델용 상태 표현으로 변환
        
        Returns:
            상태 벡터
        """
        pass
    
    @abstractmethod
    def to_text(self) -> str:
        """
        문제를 LLM용 텍스트로 변환
        
        Returns:
            문제 설명 텍스트
        """
        pass
    
    def get_metadata(self) -> Dict[str, Any]:
        """문제 메타데이터 반환"""
        return {
            "name": self.name,
            "size": self.size,
            "type": self.__class__.__name__
        }
    
    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(size={self.size})"

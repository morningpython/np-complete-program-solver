"""
Helper utilities
"""

import time
import pickle
import json
from functools import wraps
from pathlib import Path
from typing import Any, Callable
from src.problems.base import Solution


def timer(func: Callable) -> Callable:
    """함수 실행 시간 측정 데코레이터"""
    @wraps(func)
    def wrapper(*args, **kwargs):
        start = time.time()
        result = func(*args, **kwargs)
        end = time.time()
        print(f"{func.__name__} 실행 시간: {end - start:.4f}초")
        return result
    return wrapper


def save_solution(solution: Solution, filepath: str, format: str = 'pickle'):
    """
    해를 파일로 저장
    
    Args:
        solution: 저장할 해
        filepath: 파일 경로
        format: 형식 ('pickle' 또는 'json')
    """
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)
    
    if format == 'pickle':
        with open(filepath, 'wb') as f:
            pickle.dump(solution, f)
    elif format == 'json':
        data = {
            'value': solution.value,
            'cost': float(solution.cost),
            'is_valid': solution.is_valid,
            'metadata': solution.metadata
        }
        with open(filepath, 'w') as f:
            json.dump(data, f, indent=2)
    else:
        raise ValueError(f"Unknown format: {format}")


def load_solution(filepath: str, format: str = 'pickle') -> Solution:
    """
    파일에서 해 로드
    
    Args:
        filepath: 파일 경로
        format: 형식 ('pickle' 또는 'json')
        
    Returns:
        로드된 해
    """
    if format == 'pickle':
        with open(filepath, 'rb') as f:
            return pickle.load(f)
    elif format == 'json':
        with open(filepath, 'r') as f:
            data = json.load(f)
        return Solution(
            value=data['value'],
            cost=data['cost'],
            is_valid=data['is_valid'],
            metadata=data.get('metadata', {})
        )
    else:
        raise ValueError(f"Unknown format: {format}")


def format_time(seconds: float) -> str:
    """시간을 읽기 쉬운 형식으로 변환"""
    if seconds < 1:
        return f"{seconds*1000:.2f}ms"
    elif seconds < 60:
        return f"{seconds:.2f}s"
    elif seconds < 3600:
        minutes = seconds / 60
        return f"{minutes:.2f}m"
    else:
        hours = seconds / 3600
        return f"{hours:.2f}h"


def format_number(num: float) -> str:
    """큰 숫자를 읽기 쉬운 형식으로 변환"""
    if abs(num) < 1000:
        return f"{num:.2f}"
    elif abs(num) < 1_000_000:
        return f"{num/1000:.2f}K"
    elif abs(num) < 1_000_000_000:
        return f"{num/1_000_000:.2f}M"
    else:
        return f"{num/1_000_000_000:.2f}B"

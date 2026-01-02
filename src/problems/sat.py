"""
Boolean Satisfiability Problem (SAT)
"""

from typing import List, Optional, Set, Tuple
import numpy as np
from src.problems.base import Problem, Solution


class Clause:
    """CNF 절 (Conjunctive Normal Form clause)"""
    
    def __init__(self, literals: List[int]):
        """
        Args:
            literals: 리터럴 리스트 (양수는 변수, 음수는 NOT 변수)
                      예: [1, -2, 3]은 (x1 OR NOT x2 OR x3)
        """
        self.literals = literals
    
    def evaluate(self, assignment: List[bool]) -> bool:
        """
        주어진 할당에 대해 절이 참인지 평가
        
        Args:
            assignment: 변수 할당 (인덱스 0부터 시작)
            
        Returns:
            절이 참이면 True
        """
        for lit in self.literals:
            var_idx = abs(lit) - 1  # 1-based를 0-based로
            var_value = assignment[var_idx]
            
            # 양수 리터럴이면 변수 값 그대로, 음수면 NOT
            if (lit > 0 and var_value) or (lit < 0 and not var_value):
                return True
        
        return False
    
    def __repr__(self) -> str:
        terms = []
        for lit in self.literals:
            var = abs(lit)
            if lit > 0:
                terms.append(f"x{var}")
            else:
                terms.append(f"¬x{var}")
        return f"({' ∨ '.join(terms)})"


class SATProblem(Problem):
    """Boolean Satisfiability Problem (SAT)"""
    
    def __init__(self, num_variables: int, num_clauses: int):
        """
        Args:
            num_variables: 변수 개수
            num_clauses: 절 개수
        """
        super().__init__("SAT", num_variables)
        self.num_variables = num_variables
        self.num_clauses = num_clauses
        self.clauses: List[Clause] = []
    
    def generate_instance(self, seed: Optional[int] = None, 
                         literals_per_clause: int = 3) -> None:
        """
        무작위 k-SAT 인스턴스 생성
        
        Args:
            seed: 난수 시드
            literals_per_clause: 절당 리터럴 개수 (기본 3-SAT)
        """
        if seed is not None:
            np.random.seed(seed)
        
        self.clauses = []
        for _ in range(self.num_clauses):
            # 무작위로 변수 선택
            variables = np.random.choice(
                range(1, self.num_variables + 1),
                size=literals_per_clause,
                replace=False
            )
            
            # 각 변수에 대해 무작위로 NOT 적용
            literals = [
                var if np.random.rand() > 0.5 else -var
                for var in variables
            ]
            
            self.clauses.append(Clause(literals))
        
        self.data = {
            'num_variables': self.num_variables,
            'num_clauses': self.num_clauses,
            'clauses': self.clauses
        }
    
    def evaluate(self, solution: List[bool]) -> float:
        """
        할당이 만족하는 절의 개수 계산
        
        Args:
            solution: 변수 할당 (True/False 리스트)
            
        Returns:
            만족하지 않는 절의 개수 (0이 최적)
        """
        if not self.is_valid_solution(solution):
            return float('inf')
        
        unsatisfied = sum(
            1 for clause in self.clauses
            if not clause.evaluate(solution)
        )
        
        return float(unsatisfied)
    
    def is_valid_solution(self, solution: List[bool]) -> bool:
        """
        해가 유효한지 확인
        
        Args:
            solution: 검증할 할당
            
        Returns:
            유효하면 True
        """
        if not isinstance(solution, (list, np.ndarray)):
            return False
        
        if len(solution) != self.num_variables:
            return False
        
        # 모든 원소가 bool인지 확인
        return all(isinstance(x, (bool, np.bool_)) for x in solution)
    
    def is_satisfiable(self, solution: List[bool]) -> bool:
        """
        주어진 할당이 모든 절을 만족하는지 확인
        
        Args:
            solution: 변수 할당
            
        Returns:
            모든 절을 만족하면 True
        """
        return self.evaluate(solution) == 0
    
    def get_state_representation(self) -> np.ndarray:
        """
        ML 모델용 상태 표현
        
        Returns:
            절들의 one-hot 인코딩
        """
        # 각 절을 벡터로 표현
        state = np.zeros((self.num_clauses, 2 * self.num_variables))
        
        for i, clause in enumerate(self.clauses):
            for lit in clause.literals:
                var_idx = abs(lit) - 1
                if lit > 0:
                    state[i, var_idx] = 1
                else:
                    state[i, self.num_variables + var_idx] = 1
        
        return state.flatten()
    
    def to_text(self) -> str:
        """
        LLM용 텍스트 표현
        
        Returns:
            CNF 형식의 문제 설명
        """
        text = f"Boolean Satisfiability Problem (SAT)\n"
        text += f"변수 개수: {self.num_variables}\n"
        text += f"절 개수: {self.num_clauses}\n\n"
        text += "CNF 형식:\n"
        
        show_clauses = min(10, len(self.clauses))
        for i, clause in enumerate(self.clauses[:show_clauses]):
            text += f"  C{i+1}: {clause}\n"
        
        if len(self.clauses) > show_clauses:
            text += f"... ({len(self.clauses) - show_clauses}개 절 더)\n"
        
        text += f"\n전체 식: {' ∧ '.join(str(c) for c in self.clauses[:3])}"
        if len(self.clauses) > 3:
            text += " ∧ ..."
        
        return text
    
    def get_random_solution(self) -> Solution:
        """
        무작위 할당 생성
        
        Returns:
            무작위 해
        """
        assignment = [bool(np.random.randint(0, 2)) 
                     for _ in range(self.num_variables)]
        cost = self.evaluate(assignment)
        
        return Solution(
            value=assignment,
            cost=cost,
            is_valid=True,
            metadata={'method': 'random', 'satisfiable': cost == 0}
        )
    
    def to_dimacs(self) -> str:
        """
        DIMACS CNF 형식으로 변환
        
        Returns:
            DIMACS 형식 문자열
        """
        lines = []
        lines.append(f"p cnf {self.num_variables} {self.num_clauses}")
        
        for clause in self.clauses:
            line = " ".join(str(lit) for lit in clause.literals) + " 0"
            lines.append(line)
        
        return "\n".join(lines)

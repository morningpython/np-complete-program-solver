"""
LLM-based solver using GPT and other language models
"""

import os
import time
import json
from typing import List, Optional, Dict, Any
from src.problems.base import Problem, Solution
from src.solvers.base import Solver

try:
    import openai
    OPENAI_AVAILABLE = True
except ImportError:
    OPENAI_AVAILABLE = False


class LLMSolver(Solver):
    """LLM 기반 솔버 (GPT, Claude 등)"""
    
    def __init__(self, 
                 model: str = "gpt-4",
                 api_key: Optional[str] = None,
                 temperature: float = 0.7,
                 max_tokens: int = 2000):
        """
        Args:
            model: 사용할 LLM 모델
            api_key: API 키 (없으면 환경변수에서 가져옴)
            temperature: 샘플링 온도
            max_tokens: 최대 토큰 수
        """
        super().__init__(f"LLM-{model}")
        
        if not OPENAI_AVAILABLE:
            raise ImportError(
                "OpenAI 패키지가 설치되지 않았습니다. "
                "pip install openai 으로 설치하세요."
            )
        
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        
        # API 키 설정
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        if not self.api_key:
            raise ValueError(
                "API 키가 설정되지 않았습니다. "
                "api_key 파라미터나 OPENAI_API_KEY 환경변수를 설정하세요."
            )
        
        openai.api_key = self.api_key
    
    def solve(self, problem: Problem, method: str = "direct", **kwargs) -> Solution:
        """
        LLM으로 문제 해결
        
        Args:
            problem: 해결할 문제
            method: 해결 방법 ("direct", "cot", "few-shot")
            
        Returns:
            해
        """
        start_time = time.time()
        
        # 방법에 따라 프롬프트 생성
        if method == "direct":
            prompt = self._create_direct_prompt(problem)
        elif method == "cot":
            prompt = self._create_cot_prompt(problem)
        elif method == "few-shot":
            prompt = self._create_few_shot_prompt(problem)
        else:
            raise ValueError(f"알 수 없는 방법: {method}")
        
        # LLM 호출
        try:
            response = self._call_llm(prompt)
            solution_value = self._parse_response(response, problem)
            
            # 해 평가
            cost = problem.evaluate(solution_value)
            is_valid = problem.is_valid_solution(solution_value)
            
            self.stats = {
                'time': time.time() - start_time,
                'method': method,
                'prompt_length': len(prompt),
                'response_length': len(response),
                'model': self.model
            }
            
            return Solution(
                value=solution_value,
                cost=cost,
                is_valid=is_valid,
                metadata={
                    'method': f'llm_{method}',
                    'response': response,
                    'stats': self.stats
                }
            )
        
        except Exception as e:
            print(f"LLM 호출 중 오류: {e}")
            # 실패 시 무작위 해 반환
            if hasattr(problem, 'get_random_solution'):
                return problem.get_random_solution()
            else:
                raise
    
    def _call_llm(self, prompt: str) -> str:
        """LLM API 호출"""
        try:
            # OpenAI API v1.0+ 방식
            from openai import OpenAI
            client = OpenAI(api_key=self.api_key)
            
            response = client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": "You are an expert in solving combinatorial optimization problems."},
                    {"role": "user", "content": prompt}
                ],
                temperature=self.temperature,
                max_tokens=self.max_tokens
            )
            
            return response.choices[0].message.content
        
        except Exception as e:
            # 구버전 API 시도
            try:
                response = openai.ChatCompletion.create(
                    model=self.model,
                    messages=[
                        {"role": "system", "content": "You are an expert in solving combinatorial optimization problems."},
                        {"role": "user", "content": prompt}
                    ],
                    temperature=self.temperature,
                    max_tokens=self.max_tokens
                )
                return response.choices[0].message.content
            except:
                raise e
    
    def _create_direct_prompt(self, problem: Problem) -> str:
        """직접 질문 프롬프트"""
        prompt = f"""다음 {problem.name} 문제를 해결해주세요.

{problem.to_text()}

요구사항:
- 최적 또는 좋은 품질의 해를 제시해주세요.
- 해는 JSON 형식으로 제공해주세요.
"""
        
        if problem.name == "TSP":
            prompt += """
- 응답 형식: {"solution": [0, 1, 2, ..., n-1]} (도시 방문 순서)
"""
        elif problem.name == "SAT":
            prompt += """
- 응답 형식: {"solution": [true, false, true, ...]} (변수 할당)
"""
        elif problem.name == "GraphColoring":
            prompt += """
- 응답 형식: {"solution": [0, 1, 2, ...]} (각 정점의 색상)
"""
        elif problem.name == "Knapsack":
            prompt += """
- 응답 형식: {"solution": [true, false, true, ...]} (아이템 선택)
"""
        
        return prompt
    
    def _create_cot_prompt(self, problem: Problem) -> str:
        """Chain-of-Thought 프롬프트"""
        prompt = f"""다음 {problem.name} 문제를 단계별로 해결해주세요.

{problem.to_text()}

해결 과정:
1. 문제를 분석하고 핵심 특징을 파악하세요.
2. 적절한 전략을 선택하세요.
3. 단계별로 해를 구성하세요.
4. 각 결정의 이유를 설명하세요.
5. 최종 해를 JSON 형식으로 제시하세요.

응답 형식:
{{
  "reasoning": "단계별 추론 과정",
  "solution": [...],
  "expected_quality": "예상 품질"
}}
"""
        return prompt
    
    def _create_few_shot_prompt(self, problem: Problem) -> str:
        """Few-shot 프롬프트 (예제 포함)"""
        prompt = f"""다음은 {problem.name} 문제를 해결하는 예제입니다.

예제 1:
[간단한 예제 문제]
해: [예제 해]
설명: [해결 전략]

이제 다음 문제를 같은 방식으로 해결해주세요:

{problem.to_text()}

JSON 형식으로 해를 제시해주세요.
"""
        return prompt
    
    def _parse_response(self, response: str, problem: Problem) -> Any:
        """LLM 응답 파싱"""
        try:
            # JSON 파싱 시도
            if "{" in response and "}" in response:
                json_start = response.find("{")
                json_end = response.rfind("}") + 1
                json_str = response[json_start:json_end]
                data = json.loads(json_str)
                
                if "solution" in data:
                    return data["solution"]
            
            # JSON 파싱 실패 시 직접 파싱 시도
            # 대괄호 안의 내용 추출
            if "[" in response and "]" in response:
                list_start = response.find("[")
                list_end = response.rfind("]") + 1
                list_str = response[list_start:list_end]
                return eval(list_str)  # 주의: 프로덕션에서는 안전한 파싱 필요
            
            # 파싱 실패 시 기본 해 반환
            print(f"응답 파싱 실패: {response[:200]}")
            return self._get_default_solution(problem)
        
        except Exception as e:
            print(f"파싱 오류: {e}")
            return self._get_default_solution(problem)
    
    def _get_default_solution(self, problem: Problem) -> Any:
        """파싱 실패 시 기본 해 생성"""
        if problem.name == "TSP":
            return list(range(problem.size))
        elif problem.name in ["SAT", "Knapsack"]:
            return [False] * problem.size
        elif problem.name == "GraphColoring":
            return [0] * problem.size
        else:
            return []


class PromptOptimizer:
    """프롬프트 최적화 도구"""
    
    def __init__(self, llm_solver: LLMSolver):
        self.solver = llm_solver
        self.prompt_templates = []
        self.performance_history = []
    
    def optimize_prompt(self, problem: Problem, num_iterations: int = 5) -> str:
        """
        프롬프트 자동 최적화
        
        Args:
            problem: 문제
            num_iterations: 반복 횟수
            
        Returns:
            최적 프롬프트
        """
        # 다양한 프롬프트 템플릿 시도
        templates = [
            "direct",
            "cot",
            "few-shot"
        ]
        
        best_prompt = None
        best_cost = float('inf')
        
        for template in templates:
            total_cost = 0
            for i in range(num_iterations):
                solution = self.solver.solve(problem, method=template)
                total_cost += solution.cost
            
            avg_cost = total_cost / num_iterations
            print(f"Template '{template}': Avg Cost = {avg_cost:.4f}")
            
            if avg_cost < best_cost:
                best_cost = avg_cost
                best_prompt = template
        
        return best_prompt

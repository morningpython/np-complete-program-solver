"""
Traditional heuristic algorithms
"""

import time
import random
import numpy as np
from typing import Any, List, Callable, Optional
from src.problems.base import Problem, Solution
from src.solvers.base import Solver


class GreedySolver(Solver):
    """탐욕 알고리즘 솔버"""
    
    def __init__(self):
        super().__init__("Greedy")
    
    def solve(self, problem: Problem, **kwargs) -> Solution:
        """
        문제별 탐욕 알고리즘 실행
        
        Args:
            problem: 해결할 문제
            
        Returns:
            탐욕 알고리즘 해
        """
        start_time = time.time()
        
        # 문제 타입별로 탐욕 알고리즘 적용
        if hasattr(problem, 'get_greedy_solution'):
            solution = problem.get_greedy_solution()
        else:
            raise NotImplementedError(
                f"{problem.__class__.__name__}에 대한 탐욕 알고리즘이 구현되지 않았습니다."
            )
        
        self.stats = {
            'time': time.time() - start_time,
            'algorithm': 'greedy'
        }
        
        return solution


class GeneticAlgorithmSolver(Solver):
    """유전 알고리즘 솔버"""
    
    def __init__(self, population_size: int = 100, 
                 generations: int = 100,
                 mutation_rate: float = 0.1,
                 crossover_rate: float = 0.7):
        """
        Args:
            population_size: 개체군 크기
            generations: 세대 수
            mutation_rate: 돌연변이 확률
            crossover_rate: 교차 확률
        """
        super().__init__("GeneticAlgorithm")
        self.population_size = population_size
        self.generations = generations
        self.mutation_rate = mutation_rate
        self.crossover_rate = crossover_rate
    
    def solve(self, problem: Problem, **kwargs) -> Solution:
        """
        유전 알고리즘으로 문제 해결
        
        Args:
            problem: 해결할 문제
            
        Returns:
            최적해
        """
        start_time = time.time()
        
        # 초기 개체군 생성
        population = self._initialize_population(problem)
        
        best_solution = None
        best_cost = float('inf')
        
        history = []
        
        for gen in range(self.generations):
            # 적합도 평가
            fitness = np.array([problem.evaluate(ind) for ind in population])
            
            # 최고 개체 추적
            gen_best_idx = np.argmin(fitness)
            if fitness[gen_best_idx] < best_cost:
                best_cost = fitness[gen_best_idx]
                best_solution = population[gen_best_idx].copy()
            
            history.append(best_cost)
            
            # 선택
            selected = self._selection(population, fitness)
            
            # 교차 및 돌연변이
            next_population = []
            for i in range(0, len(selected), 2):
                parent1 = selected[i]
                parent2 = selected[i + 1] if i + 1 < len(selected) else selected[0]
                
                # 교차
                if random.random() < self.crossover_rate:
                    child1, child2 = self._crossover(parent1, parent2, problem)
                else:
                    child1, child2 = parent1.copy(), parent2.copy()
                
                # 돌연변이
                if random.random() < self.mutation_rate:
                    child1 = self._mutate(child1, problem)
                if random.random() < self.mutation_rate:
                    child2 = self._mutate(child2, problem)
                
                next_population.extend([child1, child2])
            
            population = next_population[:self.population_size]
        
        self.stats = {
            'time': time.time() - start_time,
            'generations': self.generations,
            'best_cost_history': history,
            'final_cost': best_cost
        }
        
        return Solution(
            value=best_solution,
            cost=best_cost,
            is_valid=problem.is_valid_solution(best_solution),
            metadata={'method': 'genetic_algorithm', 'stats': self.stats}
        )
    
    def _initialize_population(self, problem: Problem) -> List[Any]:
        """초기 개체군 생성"""
        population = []
        
        for _ in range(self.population_size):
            if problem.name == "TSP":
                # TSP: 무작위 순열
                individual = list(np.random.permutation(problem.size))
            elif problem.name in ["SAT", "Knapsack"]:
                # SAT/Knapsack: 무작위 이진 벡터
                individual = [random.choice([True, False]) for _ in range(problem.size)]
            elif problem.name == "GraphColoring":
                # 그래프 색칠: 무작위 색상
                individual = [random.randint(0, problem.num_colors - 1) 
                            for _ in range(problem.size)]
            else:
                raise NotImplementedError(f"{problem.name}에 대한 초기화가 구현되지 않았습니다.")
            
            population.append(individual)
        
        return population
    
    def _selection(self, population: List[Any], fitness: np.ndarray) -> List[Any]:
        """토너먼트 선택"""
        selected = []
        tournament_size = 3
        
        for _ in range(len(population)):
            tournament_idx = np.random.choice(len(population), tournament_size, replace=False)
            tournament_fitness = fitness[tournament_idx]
            winner_idx = tournament_idx[np.argmin(tournament_fitness)]
            selected.append(population[winner_idx].copy())
        
        return selected
    
    def _crossover(self, parent1: Any, parent2: Any, problem: Problem) -> tuple:
        """교차 연산"""
        if problem.name == "TSP":
            # TSP: 순서 교차 (Order Crossover)
            return self._order_crossover(parent1, parent2)
        else:
            # 이진 벡터: 단일점 교차
            return self._single_point_crossover(parent1, parent2)
    
    def _order_crossover(self, parent1: List[int], parent2: List[int]) -> tuple:
        """순서 교차 (TSP용)"""
        size = len(parent1)
        start, end = sorted(random.sample(range(size), 2))
        
        child1 = [-1] * size
        child2 = [-1] * size
        
        # 중간 부분 복사
        child1[start:end] = parent1[start:end]
        child2[start:end] = parent2[start:end]
        
        # 나머지 채우기
        def fill_child(child, parent):
            pos = end
            for city in parent[end:] + parent[:end]:
                if city not in child:
                    child[pos % size] = city
                    pos += 1
        
        fill_child(child1, parent2)
        fill_child(child2, parent1)
        
        return child1, child2
    
    def _single_point_crossover(self, parent1: List, parent2: List) -> tuple:
        """단일점 교차"""
        point = random.randint(1, len(parent1) - 1)
        child1 = parent1[:point] + parent2[point:]
        child2 = parent2[:point] + parent1[point:]
        return child1, child2
    
    def _mutate(self, individual: Any, problem: Problem) -> Any:
        """돌연변이 연산"""
        mutated = individual.copy()
        
        if problem.name == "TSP":
            # TSP: 두 위치 교환
            i, j = random.sample(range(len(mutated)), 2)
            mutated[i], mutated[j] = mutated[j], mutated[i]
        elif problem.name in ["SAT", "Knapsack"]:
            # 이진 벡터: 비트 플립
            i = random.randint(0, len(mutated) - 1)
            mutated[i] = not mutated[i]
        elif problem.name == "GraphColoring":
            # 색상 변경
            i = random.randint(0, len(mutated) - 1)
            mutated[i] = random.randint(0, problem.num_colors - 1)
        
        return mutated


class SimulatedAnnealingSolver(Solver):
    """담금질 기법 (Simulated Annealing) 솔버"""
    
    def __init__(self, initial_temp: float = 1000.0,
                 cooling_rate: float = 0.995,
                 min_temp: float = 1.0):
        """
        Args:
            initial_temp: 초기 온도
            cooling_rate: 냉각 비율
            min_temp: 최소 온도
        """
        super().__init__("SimulatedAnnealing")
        self.initial_temp = initial_temp
        self.cooling_rate = cooling_rate
        self.min_temp = min_temp
    
    def solve(self, problem: Problem, **kwargs) -> Solution:
        """
        담금질 기법으로 문제 해결
        
        Args:
            problem: 해결할 문제
            
        Returns:
            최적해
        """
        start_time = time.time()
        
        # 초기 해
        current = self._get_random_solution(problem)
        current_cost = problem.evaluate(current)
        
        best = current.copy()
        best_cost = current_cost
        
        temp = self.initial_temp
        history = []
        iterations = 0
        
        while temp > self.min_temp:
            # 이웃 해 생성
            neighbor = self._get_neighbor(current, problem)
            neighbor_cost = problem.evaluate(neighbor)
            
            # 수락 여부 결정
            delta = neighbor_cost - current_cost
            if delta < 0 or random.random() < np.exp(-delta / temp):
                current = neighbor
                current_cost = neighbor_cost
                
                if current_cost < best_cost:
                    best = current.copy()
                    best_cost = current_cost
            
            history.append(best_cost)
            temp *= self.cooling_rate
            iterations += 1
        
        self.stats = {
            'time': time.time() - start_time,
            'iterations': iterations,
            'best_cost_history': history[::max(1, len(history)//100)],  # 샘플링
            'final_cost': best_cost
        }
        
        return Solution(
            value=best,
            cost=best_cost,
            is_valid=problem.is_valid_solution(best),
            metadata={'method': 'simulated_annealing', 'stats': self.stats}
        )
    
    def _get_random_solution(self, problem: Problem) -> Any:
        """무작위 초기 해 생성"""
        if problem.name == "TSP":
            return list(np.random.permutation(problem.size))
        elif problem.name in ["SAT", "Knapsack"]:
            return [random.choice([True, False]) for _ in range(problem.size)]
        elif problem.name == "GraphColoring":
            return [random.randint(0, problem.num_colors - 1) for _ in range(problem.size)]
        else:
            raise NotImplementedError()
    
    def _get_neighbor(self, solution: Any, problem: Problem) -> Any:
        """이웃 해 생성"""
        neighbor = solution.copy()
        
        if problem.name == "TSP":
            # 2-opt 이동
            i, j = sorted(random.sample(range(len(neighbor)), 2))
            neighbor[i:j+1] = reversed(neighbor[i:j+1])
        elif problem.name in ["SAT", "Knapsack"]:
            # 비트 플립
            i = random.randint(0, len(neighbor) - 1)
            neighbor[i] = not neighbor[i]
        elif problem.name == "GraphColoring":
            # 색상 변경
            i = random.randint(0, len(neighbor) - 1)
            neighbor[i] = random.randint(0, problem.num_colors - 1)
        
        return neighbor

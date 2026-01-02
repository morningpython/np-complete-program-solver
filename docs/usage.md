# 사용 가이드

## 설치

### 1. 저장소 클론

```bash
git clone https://github.com/yourusername/np-complete-program-solver.git
cd np-complete-program-solver
```

### 2. 가상환경 설정

```bash
# 가상환경 생성
python -m venv venv

# 활성화 (Windows)
venv\Scripts\activate

# 활성화 (Linux/Mac)
source venv/bin/activate
```

### 3. 의존성 설치

```bash
# 기본 설치
pip install -r requirements.txt

# 개발 도구 포함
pip install -e ".[dev]"
```

## 기본 사용법

### Python API

#### 1. TSP 문제 해결

```python
from src.problems.tsp import TSPProblem
from src.solvers.traditional.heuristics import GreedySolver

# 문제 생성
problem = TSPProblem(num_cities=20)
problem.generate_instance(seed=42)

# 탐욕 알고리즘으로 해결
solver = GreedySolver()
solution = solver.solve(problem)

print(f"경로: {solution.value}")
print(f"총 거리: {solution.cost:.4f}")

# 시각화
problem.visualize_solution(solution.value)
```

#### 2. 유전 알고리즘 사용

```python
from src.solvers.traditional.heuristics import GeneticAlgorithmSolver

solver = GeneticAlgorithmSolver(
    population_size=100,
    generations=200,
    mutation_rate=0.1,
    crossover_rate=0.7
)

solution = solver.solve(problem)
print(f"GA 해: {solution.cost:.4f}")

# 학습 곡선 확인
import matplotlib.pyplot as plt
plt.plot(solver.stats['best_cost_history'])
plt.xlabel('Generation')
plt.ylabel('Best Cost')
plt.title('GA Convergence')
plt.show()
```

#### 3. 다양한 문제 비교

```python
from src.problems import TSPProblem, SATProblem, GraphColoringProblem
from src.solvers.traditional.heuristics import GreedySolver, SimulatedAnnealingSolver
from src.evaluation.benchmark import Benchmark

# 문제들 생성
problems = [
    TSPProblem(num_cities=20),
    TSPProblem(num_cities=30),
    SATProblem(num_variables=20, num_clauses=60)
]

# 솔버들
solvers = [
    GreedySolver(),
    SimulatedAnnealingSolver(initial_temp=100, cooling_rate=0.95)
]

# 벤치마크 실행
benchmark = Benchmark(output_dir="my_results")
df = benchmark.run_benchmark(problems, solvers, num_instances=10)

# 결과 확인
print(df)

# 시각화
benchmark.plot_comparison(df)
```

### CLI 사용

#### 1. 단일 문제 해결

```bash
# TSP 문제를 탐욕 알고리즘으로
python -m src.cli solve --problem tsp --size 20 --solver greedy

# SAT 문제를 유전 알고리즘으로
python -m src.cli solve --problem sat --size 30 --solver genetic

# 시각화 포함
python -m src.cli solve --problem tsp --size 15 --solver greedy --visualize
```

#### 2. 벤치마크 실행

```bash
# TSP 문제, 다양한 크기
python -m src.cli benchmark \
    --problem tsp \
    --sizes 10,20,30,40 \
    --instances 20 \
    --output results/tsp_benchmark

# 결과는 results/tsp_benchmark/ 에 저장됨
```

#### 3. 문제 인스턴스 생성

```bash
# TSP 인스턴스 저장
python -m src.cli generate \
    --problem tsp \
    --size 50 \
    --seed 42 \
    --output instances/tsp_50.json
```

#### 4. 프로젝트 정보

```bash
python -m src.cli info
```

## 고급 사용법

### 1. ML 모델 학습 및 사용

#### DQN 학습

```python
from src.problems.tsp import TSPProblem
from src.solvers.ml.dqn_solver import DQNSolver

# 문제 정의
problem = TSPProblem(num_cities=10)

# DQN 솔버
solver = DQNSolver(
    hidden_dim=256,
    lr=0.001,
    epsilon_decay=0.995
)

# 학습
print("DQN 학습 시작...")
solver.train(problem, episodes=1000, max_steps=100)

# 저장
import torch
torch.save(solver.q_network.state_dict(), 'models/dqn_tsp.pth')

# 사용
problem.generate_instance(seed=123)
solution = solver.solve(problem)
print(f"DQN 해: {solution.cost:.4f}")
```

#### GNN 학습

```python
from src.problems.graph_coloring import GraphColoringProblem
from src.solvers.ml.gnn_solver import GNNSolver

problem = GraphColoringProblem(num_vertices=20, num_colors=3)

solver = GNNSolver(hidden_dim=64, lr=0.001, epochs=100)

# 학습
solver.train(problem, num_instances=500)

# 사용
problem.generate_instance(seed=456)
solution = solver.solve(problem)
print(f"GNN 해: {solution.cost:.4f}")
```

### 2. LLM 사용

```python
import os
from src.problems.tsp import TSPProblem
from src.solvers.llm.llm_solver import LLMSolver

# API 키 설정
os.environ['OPENAI_API_KEY'] = 'your-api-key-here'

# 작은 문제 생성 (LLM에 적합)
problem = TSPProblem(num_cities=10)
problem.generate_instance(seed=42)

# LLM 솔버
solver = LLMSolver(model="gpt-4", temperature=0.7)

# 다양한 방법 시도
methods = ['direct', 'cot', 'few-shot']
for method in methods:
    solution = solver.solve(problem, method=method)
    print(f"{method}: {solution.cost:.4f}")
```

### 3. 커스텀 문제 정의

```python
from src.problems.base import Problem, Solution
import numpy as np

class MyProblem(Problem):
    def __init__(self, size):
        super().__init__("MyProblem", size)
        self.data = None
    
    def generate_instance(self, seed=None):
        if seed is not None:
            np.random.seed(seed)
        # 문제 데이터 생성
        self.data = np.random.rand(self.size, self.size)
    
    def evaluate(self, solution):
        # 해 평가 로직
        return np.sum(solution)
    
    def is_valid_solution(self, solution):
        # 유효성 검사
        return len(solution) == self.size
    
    def get_state_representation(self):
        # ML용
        return self.data.flatten()
    
    def to_text(self):
        # LLM용
        return f"My custom problem with size {self.size}"

# 사용
problem = MyProblem(size=10)
problem.generate_instance(seed=42)
```

### 4. 커스텀 솔버 정의

```python
from src.solvers.base import Solver
from src.problems.base import Solution

class MySolver(Solver):
    def __init__(self, param1=10):
        super().__init__("MySolver")
        self.param1 = param1
    
    def solve(self, problem, **kwargs):
        # 해 탐색 로직
        solution_value = list(range(problem.size))
        cost = problem.evaluate(solution_value)
        
        self.stats = {
            'param1': self.param1,
            'problem_size': problem.size
        }
        
        return Solution(
            value=solution_value,
            cost=cost,
            is_valid=problem.is_valid_solution(solution_value),
            metadata={'method': 'my_method'}
        )

# 사용
solver = MySolver(param1=20)
solution = solver.solve(problem)
```

## Jupyter 노트북 사용

### 노트북 시작

```bash
jupyter lab
# 또는
jupyter notebook
```

### 노트북 목록

- `notebooks/01_tsp_tutorial.ipynb`: TSP 튜토리얼
- `notebooks/02_rl_training.ipynb`: RL 학습 과정
- `notebooks/03_llm_prompting.ipynb`: LLM 프롬프팅
- `notebooks/04_visualization.ipynb`: 결과 시각화

## 문제 해결

### 일반적인 오류

#### ImportError: No module named 'torch_geometric'

```bash
pip install torch-geometric
```

#### OpenAI API 오류

```bash
# API 키 설정 확인
export OPENAI_API_KEY='your-key'  # Linux/Mac
set OPENAI_API_KEY=your-key       # Windows
```

#### 메모리 부족

- 문제 크기 줄이기
- 배치 크기 줄이기
- GPU 사용 (CUDA)

### 성능 최적화

```python
# GPU 사용
import torch
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# 병렬 처리
from joblib import Parallel, delayed
results = Parallel(n_jobs=-1)(
    delayed(solver.solve)(problem) for _ in range(10)
)
```

## 베스트 프랙티스

### 1. 문제 크기 선택

- 테스트: n < 20
- 개발: 20 ≤ n < 50
- 실전: n ≥ 50

### 2. 솔버 선택

- 빠른 결과: Greedy
- 좋은 품질: Genetic Algorithm, Simulated Annealing
- ML: 학습 후 재사용
- LLM: 작은 문제

### 3. 벤치마크

```python
# 충분한 인스턴스로 평가
benchmark.run_benchmark(
    problems=problems,
    solvers=solvers,
    num_instances=50  # 최소 30 권장
)
```

### 4. 결과 저장

```python
# 결과 저장
import pickle

with open('solution.pkl', 'wb') as f:
    pickle.dump(solution, f)

# 로드
with open('solution.pkl', 'rb') as f:
    loaded_solution = pickle.load(f)
```

# 빠른 시작 가이드

## 5분 안에 시작하기

### 1단계: 설치

```bash
# 저장소 클론
git clone https://github.com/yourusername/np-complete-program-solver.git
cd np-complete-program-solver

# 가상환경 및 의존성 설치
python -m venv venv
venv\Scripts\activate  # Windows
pip install -r requirements.txt
```

### 2단계: 첫 번째 문제 해결

Python 파일 생성 (`quick_start.py`):

```python
from src.problems.tsp import TSPProblem
from src.solvers.traditional.heuristics import GreedySolver

# 문제 생성
problem = TSPProblem(num_cities=10)
problem.generate_instance(seed=42)

# 해결
solver = GreedySolver()
solution = solver.solve(problem)

print(f"총 거리: {solution.cost:.4f}")
print(f"경로: {solution.value}")

# 시각화
problem.visualize_solution(solution.value)
```

실행:
```bash
python quick_start.py
```

### 3단계: CLI로 실험

```bash
# TSP 문제 해결
python -m src.cli solve --problem tsp --size 20 --solver greedy

# 벤치마크 실행
python -m src.cli benchmark --problem tsp --sizes 10,20,30

# 도움말
python -m src.cli --help
```

## 다음 단계

- [전체 문서](docs/usage.md) 읽기
- [예제](examples/) 실행하기
- [Jupyter 노트북](notebooks/) 탐색하기

## 문제 해결

**ImportError 발생 시**:
```bash
pip install -r requirements.txt
```

**GPU 사용하고 싶다면**:
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

**질문이 있다면**:
- [이슈 등록](https://github.com/yourusername/np-complete-program-solver/issues)

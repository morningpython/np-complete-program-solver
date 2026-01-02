# 간단 설치 가이드

## Windows에서 빠른 설치

```powershell
# 1. 기본 패키지 설치
pip install numpy scipy matplotlib seaborn pandas networkx click

# 2. 전체 패키지 설치 (선택사항)
pip install -r requirements.txt
```

## 최소 설치 (전통적 알고리즘만)

```bash
pip install numpy scipy matplotlib networkx click
```

이것만으로도 다음을 사용할 수 있습니다:
- TSP, SAT, Graph Coloring, Knapsack 문제
- Greedy, Genetic Algorithm, Simulated Annealing
- 기본 벤치마크 및 시각화

## 추가 기능을 위한 설치

### 머신러닝 기능
```bash
pip install torch torchvision
pip install torch-geometric
pip install stable-baselines3
```

### LLM 기능
```bash
pip install openai anthropic transformers langchain
```

## 빠른 테스트

```python
# test_install.py
try:
    from src.problems.tsp import TSPProblem
    from src.solvers.traditional.heuristics import GreedySolver
    
    problem = TSPProblem(10)
    problem.generate_instance()
    solver = GreedySolver()
    solution = solver.solve(problem)
    
    print(f"✓ 설치 성공! TSP 해: {solution.cost:.4f}")
except Exception as e:
    print(f"✗ 오류: {e}")
```

실행:
```bash
$env:PYTHONPATH="$PWD"
python test_install.py
```

## 환경변수 설정 (Windows)

매번 PYTHONPATH를 설정하지 않으려면:

```powershell
# 현재 세션용
$env:PYTHONPATH="c:\workspace\np-complete-program-solver"

# 또는 .env 파일 사용
echo "PYTHONPATH=c:\workspace\np-complete-program-solver" > .env
```

## 가상환경 사용 (권장)

```bash
# 가상환경 생성
python -m venv venv

# 활성화
.\venv\Scripts\activate

# 패키지 설치
pip install numpy scipy matplotlib networkx click pandas

# 사용
$env:PYTHONPATH="$PWD"
python examples/simple_tsp.py
```

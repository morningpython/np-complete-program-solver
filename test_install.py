"""
빠른 설치 테스트 스크립트
"""

import sys

def test_basic_imports():
    """기본 import 테스트"""
    print("=" * 70)
    print("NP-Complete Solver 설치 테스트")
    print("=" * 70)
    
    tests = []
    
    # 1. 기본 라이브러리
    print("\n1. 기본 라이브러리 확인...")
    try:
        import numpy
        import scipy
        import matplotlib
        import networkx
        import pandas
        print("   ✓ NumPy, SciPy, Matplotlib, NetworkX, Pandas")
        tests.append(True)
    except ImportError as e:
        print(f"   ✗ 오류: {e}")
        print("   → pip install numpy scipy matplotlib networkx pandas")
        tests.append(False)
    
    # 2. 프로젝트 모듈
    print("\n2. 프로젝트 모듈 확인...")
    try:
        from src.problems.tsp import TSPProblem
        from src.problems.sat import SATProblem
        from src.solvers.traditional.heuristics import GreedySolver
        print("   ✓ 문제 및 솔버 모듈")
        tests.append(True)
    except ImportError as e:
        print(f"   ✗ 오류: {e}")
        print("   → PYTHONPATH를 설정하세요:")
        print("      $env:PYTHONPATH=\"$PWD\"  (Windows PowerShell)")
        tests.append(False)
        return False
    
    # 3. TSP 해결 테스트
    print("\n3. TSP 문제 해결 테스트...")
    try:
        problem = TSPProblem(num_cities=10)
        problem.generate_instance(seed=42)
        
        solver = GreedySolver()
        solution = solver.solve(problem)
        
        print(f"   ✓ TSP 해결 성공!")
        print(f"     - 도시 수: {problem.num_cities}")
        print(f"     - 총 거리: {solution.cost:.4f}")
        print(f"     - 유효한 해: {solution.is_valid}")
        tests.append(True)
    except Exception as e:
        print(f"   ✗ 오류: {e}")
        tests.append(False)
    
    # 4. SAT 문제 테스트
    print("\n4. SAT 문제 테스트...")
    try:
        from src.problems.sat import SATProblem
        from src.solvers.traditional.heuristics import GeneticAlgorithmSolver
        
        problem = SATProblem(num_variables=10, num_clauses=30)
        problem.generate_instance(seed=42)
        
        solver = GeneticAlgorithmSolver(population_size=20, generations=20)
        solution = solver.solve(problem)
        
        print(f"   ✓ SAT 해결 성공!")
        print(f"     - 변수 수: {problem.num_variables}")
        print(f"     - 절 수: {problem.num_clauses}")
        print(f"     - 만족하지 않는 절: {int(solution.cost)}")
        tests.append(True)
    except Exception as e:
        print(f"   ✗ 오류: {e}")
        tests.append(False)
    
    # 5. 선택적 패키지
    print("\n5. 선택적 패키지 확인...")
    
    # PyTorch
    try:
        import torch
        print(f"   ✓ PyTorch {torch.__version__}")
        if torch.cuda.is_available():
            print(f"     - CUDA 사용 가능: {torch.cuda.get_device_name(0)}")
    except ImportError:
        print("   ○ PyTorch 미설치 (ML 기능 제한)")
        print("     → pip install torch")
    
    # OpenAI
    try:
        import openai
        print("   ✓ OpenAI API")
    except ImportError:
        print("   ○ OpenAI 미설치 (LLM 기능 제한)")
        print("     → pip install openai")
    
    # 결과
    print("\n" + "=" * 70)
    if all(tests):
        print("✓ 모든 필수 테스트 통과!")
        print("\n다음 단계:")
        print("  - python examples/simple_tsp.py")
        print("  - python -m src.cli info")
    else:
        print("✗ 일부 테스트 실패")
        print("\nINSTALL.md를 참고하여 패키지를 설치하세요.")
    print("=" * 70)
    
    return all(tests)


if __name__ == '__main__':
    success = test_basic_imports()
    sys.exit(0 if success else 1)

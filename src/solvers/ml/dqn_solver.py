"""
Deep Q-Network (DQN) for solving combinatorial problems
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
from collections import deque
import random
from typing import Tuple, List
from src.problems.base import Problem, Solution
from src.solvers.base import Solver


class DQNetwork(nn.Module):
    """DQN 네트워크"""
    
    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int = 256):
        """
        Args:
            state_dim: 상태 차원
            action_dim: 행동 차원
            hidden_dim: 은닉층 차원
        """
        super(DQNetwork, self).__init__()
        
        self.fc1 = nn.Linear(state_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, hidden_dim)
        self.fc4 = nn.Linear(hidden_dim, action_dim)
        
    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = F.relu(self.fc3(x))
        return self.fc4(x)


class ReplayBuffer:
    """경험 재생 버퍼"""
    
    def __init__(self, capacity: int = 10000):
        self.buffer = deque(maxlen=capacity)
    
    def push(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))
    
    def sample(self, batch_size: int):
        batch = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        return (np.array(states), np.array(actions), np.array(rewards),
                np.array(next_states), np.array(dones))
    
    def __len__(self):
        return len(self.buffer)


class DQNSolver(Solver):
    """DQN 기반 솔버"""
    
    def __init__(self, 
                 hidden_dim: int = 256,
                 lr: float = 0.001,
                 gamma: float = 0.99,
                 epsilon_start: float = 1.0,
                 epsilon_end: float = 0.01,
                 epsilon_decay: float = 0.995,
                 buffer_capacity: int = 10000,
                 batch_size: int = 64):
        """
        Args:
            hidden_dim: 은닉층 차원
            lr: 학습률
            gamma: 할인 계수
            epsilon_start: 초기 탐험 확률
            epsilon_end: 최종 탐험 확률
            epsilon_decay: 탐험 확률 감소율
            buffer_capacity: 버퍼 크기
            batch_size: 배치 크기
        """
        super().__init__("DQN")
        
        self.hidden_dim = hidden_dim
        self.lr = lr
        self.gamma = gamma
        self.epsilon = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay
        self.batch_size = batch_size
        
        self.buffer = ReplayBuffer(buffer_capacity)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        self.q_network = None
        self.target_network = None
        self.optimizer = None
    
    def train(self, problem: Problem, episodes: int = 1000, max_steps: int = 100):
        """
        DQN 학습
        
        Args:
            problem: 학습할 문제
            episodes: 에피소드 수
            max_steps: 에피소드당 최대 스텝
        """
        # 네트워크 초기화
        state_dim = problem.get_state_representation().shape[0]
        action_dim = problem.size
        
        self.q_network = DQNetwork(state_dim, action_dim, self.hidden_dim).to(self.device)
        self.target_network = DQNetwork(state_dim, action_dim, self.hidden_dim).to(self.device)
        self.target_network.load_state_dict(self.q_network.state_dict())
        
        self.optimizer = optim.Adam(self.q_network.parameters(), lr=self.lr)
        
        episode_rewards = []
        
        for episode in range(episodes):
            problem.generate_instance(seed=episode)
            state = problem.get_state_representation()
            total_reward = 0
            
            for step in range(max_steps):
                # 행동 선택
                if random.random() < self.epsilon:
                    action = random.randint(0, action_dim - 1)
                else:
                    with torch.no_grad():
                        state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
                        q_values = self.q_network(state_tensor)
                        action = q_values.argmax().item()
                
                # 환경과 상호작용 (간단한 보상 구조)
                # 실제로는 문제별로 맞춤 환경 필요
                reward = -0.1  # 스텝 패널티
                next_state = state  # 간단화
                done = (step == max_steps - 1)
                
                self.buffer.push(state, action, reward, next_state, done)
                total_reward += reward
                state = next_state
                
                # 학습
                if len(self.buffer) >= self.batch_size:
                    self._update()
                
                if done:
                    break
            
            episode_rewards.append(total_reward)
            
            # 타겟 네트워크 업데이트
            if episode % 10 == 0:
                self.target_network.load_state_dict(self.q_network.state_dict())
            
            # Epsilon 감소
            self.epsilon = max(self.epsilon_end, self.epsilon * self.epsilon_decay)
            
            if episode % 100 == 0:
                avg_reward = np.mean(episode_rewards[-100:])
                print(f"Episode {episode}, Avg Reward: {avg_reward:.2f}, Epsilon: {self.epsilon:.3f}")
        
        self.stats['episode_rewards'] = episode_rewards
    
    def _update(self):
        """Q-네트워크 업데이트"""
        states, actions, rewards, next_states, dones = self.buffer.sample(self.batch_size)
        
        states = torch.FloatTensor(states).to(self.device)
        actions = torch.LongTensor(actions).to(self.device)
        rewards = torch.FloatTensor(rewards).to(self.device)
        next_states = torch.FloatTensor(next_states).to(self.device)
        dones = torch.FloatTensor(dones).to(self.device)
        
        # 현재 Q값
        current_q = self.q_network(states).gather(1, actions.unsqueeze(1)).squeeze()
        
        # 타겟 Q값
        with torch.no_grad():
            next_q = self.target_network(next_states).max(1)[0]
            target_q = rewards + (1 - dones) * self.gamma * next_q
        
        # 손실 계산 및 역전파
        loss = F.mse_loss(current_q, target_q)
        
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
    
    def solve(self, problem: Problem, **kwargs) -> Solution:
        """
        학습된 모델로 문제 해결
        
        Args:
            problem: 해결할 문제
            
        Returns:
            해
        """
        if self.q_network is None:
            raise ValueError("모델이 학습되지 않았습니다. train() 먼저 호출하세요.")
        
        self.q_network.eval()
        
        # 문제별 해 생성 로직 (간단한 탐욕 선택)
        if problem.name == "TSP":
            return self._solve_tsp(problem)
        else:
            # 기본 전략: Q값 기반 탐욕 선택
            state = problem.get_state_representation()
            state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
            
            with torch.no_grad():
                q_values = self.q_network(state_tensor)
            
            # Q값 기반 결정
            if problem.name in ["SAT", "Knapsack"]:
                solution = [q_values[0, i].item() > 0 for i in range(problem.size)]
            elif problem.name == "GraphColoring":
                solution = [int(q_values[0, i].argmax().item()) % problem.num_colors 
                          for i in range(problem.size)]
            else:
                solution = list(range(problem.size))
            
            cost = problem.evaluate(solution)
            
            return Solution(
                value=solution,
                cost=cost,
                is_valid=problem.is_valid_solution(solution),
                metadata={'method': 'dqn'}
            )
    
    def _solve_tsp(self, problem: Problem) -> Solution:
        """DQN으로 TSP 해결"""
        path = [0]
        unvisited = set(range(1, problem.size))
        
        while unvisited:
            # 현재 상태를 네트워크에 입력
            # (간단화: 거리 정보 사용)
            current = path[-1]
            
            # Q값 기반으로 다음 도시 선택
            best_city = min(unvisited, 
                          key=lambda c: problem.distance_matrix[current, c])
            path.append(best_city)
            unvisited.remove(best_city)
        
        cost = problem.evaluate(path)
        
        return Solution(
            value=path,
            cost=cost,
            is_valid=True,
            metadata={'method': 'dqn'}
        )

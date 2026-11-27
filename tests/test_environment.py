from environment import GridWorld
from config import START, GOAL
from theoretical_solution import theoretical_tables

def test_grid_and_obstacle_count():
    env=GridWorld()
    assert env.start==START and env.goal==GOAL
    assert len(env.obstacles)==25
    assert env.start not in env.obstacles and env.goal not in env.obstacles

def test_boundary_penalty_and_stay():
    env=GridWorld()
    state,reward,done,info=env.step("up")
    assert state==START and reward==-5 and not done and info["invalid"]

def test_obstacle_penalty_and_stay():
    env=GridWorld()
    env.state=(1,1)
    state,reward,done,_=env.step("right") # (1,2) is an obstacle
    assert state==(1,1) and reward==-5 and not done

def test_goal_reward_and_terminal():
    env=GridWorld(); env.state=(9,10)
    state,reward,done,_=env.step("right")
    assert state==GOAL and reward==10 and done

def test_theoretical_goal_and_reachability():
    env=GridWorld()
    distances,v,q=theoretical_tables(env,0.9)
    assert env.start in distances
    assert v[GOAL]==0
    assert len(q)==len(env.states)*len(env.actions)

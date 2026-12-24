import unittest
from pathfinding import (
    ALGORITHMS, fixed_scenarios, random_scenarios, neighbors, path_cost, search,
)


class SearchTests(unittest.TestCase):
    @staticmethod
    def scenario(name):
        return next(s for s in fixed_scenarios() if s["name"] == name)

    def run_scenario(self, scenario, algorithm):
        return search(scenario["grid"],scenario["start"],scenario["goal"],algorithm)

    def test_open_floor_shortest_path(self):
        s=self.scenario("open_floor")
        for a in ALGORITHMS:
            with self.subTest(algorithm=a):
                r=self.run_scenario(s,a)
                self.assertTrue(r.found)
                self.assertEqual(r.steps,18)
                self.assertEqual(r.cost,18)

    def test_weighted_cost_vs_shortest_steps(self):
        s=self.scenario("expensive_shortcut")
        bfs=self.run_scenario(s,"bfs")
        dij=self.run_scenario(s,"dijkstra")
        astar=self.run_scenario(s,"astar")
        self.assertEqual((bfs.steps,bfs.cost),(8,57))
        self.assertEqual((dij.steps,dij.cost),(10,10))
        self.assertEqual(astar.cost,dij.cost)

    def test_unreachable_routes(self):
        s=self.scenario("unreachable")
        for a in ALGORITHMS:
            r=self.run_scenario(s,a)
            self.assertFalse(r.found)
            self.assertIsNone(r.cost)
            self.assertIsNone(r.steps)
            self.assertEqual(r.path,[])

    def test_start_equals_goal(self):
        for a in ALGORITHMS:
            r=search([[3]],(0,0),(0,0),a)
            self.assertEqual(r.path,[(0,0)])
            self.assertEqual((r.cost,r.steps),(0,0))

    def test_input_validation(self):
        invalid=[
            ([],(0,0),(0,0)),
            ([[1,1],[1]],(0,0),(0,1)),
            ([[1,0]],(0,0),(0,1)),
            ([[1,-2]],(0,0),(0,0)),
            ([[1]],(0,0),(1,0)),
            ([[1.5]],(0,0),(0,0)),
        ]
        for grid,start,goal in invalid:
            with self.subTest(grid=grid):
                with self.assertRaises(ValueError):
                    search(grid,start,goal,"astar")
        with self.assertRaises(ValueError):
            search([[1]],(0,0),(0,0),"unknown")

    def test_path_validity_and_metrics_on_generated_layouts(self):
        for s in fixed_scenarios()+random_scenarios(count=12):
            for a in ALGORITHMS:
                with self.subTest(scenario=s["name"], algorithm=a):
                    result=self.run_scenario(s,a)
                    if result.found:
                        self.assertEqual(result.path[0],s["start"])
                        self.assertEqual(result.path[-1],s["goal"])
                        self.assertTrue(all(b in neighbors(s["grid"],a)
                                            for a,b in zip(result.path,result.path[1:])))
                        self.assertEqual(result.cost,path_cost(s["grid"],result.path))
                        self.assertEqual(result.steps,len(result.path)-1)

    def test_astar_dijkstra_agree_on_cost_and_reachability(self):
        for s in fixed_scenarios()+random_scenarios(seed=91,count=33):
            astar=self.run_scenario(s,"astar")
            dij=self.run_scenario(s,"dijkstra")
            self.assertEqual(astar.found,dij.found)
            self.assertEqual(astar.cost,dij.cost)

    def test_bfs_min_cost_on_uniform_grids(self):
        for s in random_scenarios(seed=77,count=15):
            if s["kind"]=="uniform":
                bfs=self.run_scenario(s,"bfs")
                dij=self.run_scenario(s,"dijkstra")
                self.assertEqual(bfs.cost,dij.cost)


if __name__=="__main__":
    unittest.main()

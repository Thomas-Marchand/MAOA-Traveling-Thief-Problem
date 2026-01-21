from ttp_instance import *

inst = TTPInstance("data/a280_n1395_uncorr-similar-weights_05.ttp")
tour, items = inst.load_solution("solutions/a280-n1395-TTP_solution_ff_2opt_bf.ttp.sol")
print(inst)
inst.plot_solution(tour, items, "Solution", objective='ttp', base_height=12)